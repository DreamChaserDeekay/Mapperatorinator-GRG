"""CPU regression tests. Run from the repository root with python -m unittest grg.test_decode."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import WhisperConfig

from osuT5.osuT5.event import EventType as E
from osuT5.osuT5.inference import compiled_decode as decode
from osuT5.osuT5.inference.logit_processors import (
    ConditionalTemperatureLogitsWarper, LookbackBiasLogitsWarper, MonotonicTimeShiftLogitsProcessor,
)
from osuT5.osuT5.model.configuration_mapperatorinator import MapperatorinatorConfig, _backbone_defaults
from osuT5.osuT5.model.custom_transformers.modeling_varwhisper import sdpa_attention_forward
from osuT5.osuT5.model.modeling_mapperatorinator import Mapperatorinator


def tokenizer():
    starts = {E.TIME_SHIFT: 3, E.CIRCLE: 15, E.BEAT: 16, E.MEASURE: 17,
              E.HOLD_NOTE: 18, E.HOLD_NOTE_END: 19}
    return SimpleNamespace(event_start=starts, event_end={k: (13 if k == E.TIME_SHIFT else v + 1)
                           for k, v in starts.items()}, encode=lambda e: 3 + e.value,
                           context_sos={"map": 14}, context_eos={}, sos_id=1, eos_id=2,
                           pad_id=0, vocab_size_out=24)


class DecodeTest(unittest.TestCase):
    def test_mask_matches_batched_path(self):
        mask = MonotonicTimeShiftLogitsProcessor(tokenizer())
        for prompt in [[1, 3], [1, 11, 4], [1, 11, 14, 20], [9] + [15]*120,
                       [9, 1] + [19]*32, [14, 8, 19, 1, 12], [20]*83]:
            ids = torch.tensor([prompt])
            scores = torch.arange(24).float()[None]
            expected = mask(ids.repeat(2, 1), scores.repeat(2, 1))[:1]
            self.assertTrue(torch.equal(mask(ids, scores.clone()), expected))

    def test_lookback_matches_batch_for_timed_and_ordinary_tokens(self):
        tok = tokenizer()
        single = LookbackBiasLogitsWarper(20, tok, True, "cpu")
        multi = LookbackBiasLogitsWarper(20, tok, True, "cpu")
        rng = torch.Generator().manual_seed(57)
        for token in [1, 15, 6, 17, 18, 21, 14, 8, 19]:
            ids, logits = torch.tensor([[token]]), torch.randn(1, 24, generator=rng)
            one = single(ids, logits.clone())
            two = multi(ids.repeat(2, 1), logits.repeat(2, 1))
            torch.testing.assert_close(one, two[:1], rtol=0, atol=0)

    def test_temperature_at_three_token_offset(self):
        adjust = ConditionalTemperatureLogitsWarper(.9, .1, .8, .7, True, (16,), (15, 18), (21,))
        scores = torch.ones(1, 24)
        for prompt, temp in [([1], .9), ([15, 5], .9), ([15, 5, 22], .8),
                             ([18, 8, 16], .1), ([1, 21], .7)]:
            torch.testing.assert_close(adjust(torch.tensor([prompt]), scores), scores / temp)

    def test_cfg_order_includes_attention_mask(self):
        model = SimpleNamespace(transformer=SimpleNamespace(prepare_inputs_for_generation=lambda **kw: kw))
        ids = torch.tensor([[1, 4, 5], [1, 6, 7]])
        result = Mapperatorinator.prepare_inputs_for_generation(
            model, ids, decoder_attention_mask=torch.ones_like(ids),
            negative_prompt=torch.tensor([[0, 9], [0, 8]]),
            negative_prompt_attention_mask=torch.tensor([[0, 1], [0, 1]]))
        self.assertEqual(result["decoder_input_ids"].tolist(), [[1, 4, 5], [1, 6, 7], [0, 9, 5], [0, 8, 7]])
        self.assertEqual(result["decoder_attention_mask"].tolist(), [[1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1]])

    def test_config_reuse_is_isolated(self):
        _backbone_defaults.cache_clear()
        self.addCleanup(_backbone_defaults.cache_clear)
        with patch.object(WhisperConfig, "from_pretrained", return_value=WhisperConfig()) as load:
            one = MapperatorinatorConfig(tgt_seq_len=128)
            two = MapperatorinatorConfig(tgt_seq_len=512)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(one.backbone_config.max_target_positions, 128)
            self.assertEqual(two.backbone_config.max_target_positions, 512)

    def test_backbone_config_prefers_local_but_can_fill_a_miss(self):
        _backbone_defaults.cache_clear()
        self.addCleanup(_backbone_defaults.cache_clear)
        with patch.object(WhisperConfig, "from_pretrained", side_effect=[OSError(), WhisperConfig()]) as load:
            _backbone_defaults(WhisperConfig, "openai/whisper-small")
            self.assertEqual(load.call_count, 2)
            self.assertTrue(load.call_args_list[0].kwargs["local_files_only"])
            self.assertNotIn("local_files_only", load.call_args_list[1].kwargs)

    def test_local_mania_mode_is_already_in_the_model_path(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from osuT5.osuT5.utils import model_utils
        with TemporaryDirectory() as d:
            root = Path(d)
            mode = root / "gamemode=3"
            mode.mkdir()
            WhisperConfig(d_model=64).save_pretrained(mode)
            path, subfolder = model_utils.resolve_model_checkpoint_path(str(root), gamemode=3)
            self.assertEqual((path, subfolder), (mode, ""))
            config = WhisperConfig.from_pretrained(path, subfolder=subfolder, local_files_only=True)
            self.assertEqual(config.d_model, 64)
            self.assertEqual(model_utils.get_model_checkpoint_subfolder(path, subfolder), "gamemode=3")
            self.assertEqual(model_utils.resolve_model_checkpoint_path(root, 3, False), (root, ""))

    def test_pretrained_tokenizer_is_loaded_only_when_requested(self):
        from osuT5.osuT5.utils import model_utils
        with patch.object(model_utils.Tokenizer, "from_pretrained") as load:
            _, get_tokenizer = model_utils.load_model_loaders("fixture/mania", None, "cpu")
            load.assert_not_called()
            get_tokenizer()
            self.assertEqual(load.call_count, 1)

    def test_sdpa_masked_tail_only(self):
        rng = torch.Generator().manual_seed(41)
        mod = SimpleNamespace(is_causal=True, training=False)
        q = torch.randn(1, 2, 1, 16, generator=rng)
        k, v = torch.randn(2, 1, 2, 640, 16, generator=rng)
        for used in (1, 11, 127, 128, 511, 512, 513, 640):
            mask = torch.zeros(1, 1, 1, 640)
            mask[..., used:] = torch.finfo(q.dtype).min
            for custom in (False, True):
                if custom:
                    mask[..., -1] = 0.0
                kwargs = dict(module=mod, query=q, key=k, value=v, bs=1, dim=32, attention_mask=mask)
                full = sdpa_attention_forward(**kwargs)[0]
                crop = sdpa_attention_forward(**kwargs, cache_position=torch.tensor([used-1]))[0]
                torch.testing.assert_close(crop, full, rtol=1e-5, atol=1e-6)

    def test_graph_release_is_model_specific(self):
        one, two = object(), object()
        with patch.object(decode, "_decoder_cache", {(id(one), 1): 1, (id(one), 2): 2, (id(two), 1): 3}):
            decode.clear_decoder_cache(one)
            self.assertEqual(decode._decoder_cache, {(id(two), 1): 3})

    def test_host_loop_matches_incremental_masks_without_cuda(self):
        # Run the real sampling loop, replacing only CUDA graph replay and the network.
        class FakeModel(torch.nn.Module):
            device, dtype = torch.device("cpu"), torch.float32
            config = SimpleNamespace(max_target_positions=128)

            def prepare_inputs_for_generation(self, ids, **kw):
                return {}

            def forward(self):
                return SimpleNamespace(logits=torch.zeros(1, 1, 24))

        def run(flag, stop):
            logits, positions = [], []
            stream = iter([15, 7, 18, 10, stop])
            def sample(scores, *args):
                logits.append(scores.clone())
                return torch.tensor([[next(stream)]])
            def replay(token, pos):
                positions.append(pos.item())
                return torch.linspace(-2, 2, 24)[None]
            decoder = SimpleNamespace(set_encoder_hidden=lambda enc: None, replay=replay)
            with patch.dict(os.environ, GRG_HOST_HISTORY=flag), \
                 patch.object(decode, "_get_decoder", return_value=(decoder, SimpleNamespace(reset=lambda: None))), \
                 patch.object(decode, "_sample", side_effect=sample):
                result, _ = decode.model_generate_compiled(
                    FakeModel(), tokenizer(),
                    dict(decoder_input_ids=torch.tensor([[1, 15, 6]]), encoder_outputs=torch.zeros(1, 2, 2)),
                    dict(types_first=True, lookback_time=20, lookahead_time=10, temperature=.9,
                         mania_column_temperature=.8, timing_temperature=.1))
            self.assertEqual(positions, [3, 4, 5, 6])
            self.assertEqual(result.tolist(), [[1, 15, 6, 15, 7, 18, 10, stop]])
            return torch.cat(logits)
        for stop in (2, 3, 12):
            torch.testing.assert_close(run("1", stop), run("0", stop), rtol=0, atol=0)
