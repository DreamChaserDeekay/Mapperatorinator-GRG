"""Offline regression checks for AMP guards, host sampling and lockstep CUDA decode."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from grg.test_decode import tokenizer
from osuT5.osuT5.dataset.data_utils import SequenceDatasetMixin
from osuT5.osuT5.event import Event, EventType as E
from osuT5.osuT5.inference import compiled_decode as cd, encoder_cache
from osuT5.osuT5.inference.logit_processors import MonotonicTimeShiftLogitsProcessor
from osuT5.osuT5.inference.macro_decode import join_segments, split_windows
from osuT5.osuT5.model.spectrogram import MelSpectrogram
from osuT5.osuT5.utils.model_utils import collate_trimmed
from osuT5.osuT5.utils.muon_utils import zeropower_via_newtonschulz5


class TrainTest(unittest.TestCase):
    def test_mel_disables_autocast_before_log(self):
        layer = MelSpectrogram.__new__(MelSpectrogram)
        torch.nn.Module.__init__(layer)
        layer.transform = torch.nn.Linear(2, 3)
        layer.log_scale = True
        with torch.no_grad():
            layer.transform.weight.fill_(2.)
            layer.transform.bias.fill_(1.)
        x = torch.full((1, 16, 2), 30000.)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = layer(x.half())
        self.assertEqual(y.dtype, torch.float32)
        torch.testing.assert_close(y, layer(x), rtol=0, atol=0)

    def test_trim_only_shared_unused_suffix(self):
        sample = dict(decoder_input_ids=torch.arange(512), decoder_attention_mask=torch.zeros(512).bool(),
                      labels=torch.full((512,), -100), frames=torch.ones(1024))
        other = {k: v.clone() for k, v in sample.items()}
        sample["decoder_attention_mask"][128] = True
        other["labels"][270] = 8
        batch = collate_trimmed([sample, other])
        self.assertEqual(batch["decoder_input_ids"].shape, (2, 384))
        self.assertEqual(batch["decoder_attention_mask"].sum(), 1)
        self.assertEqual(batch["labels"][1, 270], 8)
        self.assertEqual(batch["frames"].shape, (2, 1024))

    def test_validation_keeps_unmodified_timestamps_and_snaps(self):
        dataset = SimpleNamespace(
            args=SimpleNamespace(max_pre_token_len=0, center_pad_decoder=False, tgt_seq_len=8,
                                 timing_random_offset=2, timing_random_offset_2=1, snapping_random_prob=1.),
            tokenizer=tokenizer(), min_pre_token_len=0, test=True,
        )
        seq = dict(special_tokens=[], special={}, in_context=[], out_context=[
            dict(add_type=False, special_tokens=[], labels_offset=0, tokens=torch.tensor([7, 16, 8, 17]))
        ])
        with patch("random.random", side_effect=AssertionError("augmentation during eval")):
            data = SequenceDatasetMixin._pad_and_split_token_sequence(dataset, seq)
        self.assertEqual(data["decoder_input_ids"].tolist(), [1, 7, 16, 8, 17, 0, 0, 0])

    def test_muon_normalizes_without_changing_gradient(self):
        for scale in (0., 1e-8, 1e5):
            grad = torch.randn(7, 3) * scale
            original = grad.clone()
            self.assertTrue(zeropower_via_newtonschulz5(grad).isfinite().all())
            self.assertTrue(grad.equal(original))


class GuardTest(unittest.TestCase):
    def test_guard_retries_only_bad_chunk_with_matching_conditions(self):
        calls = []

        def encode(model, audio, cond, pos, batch_size):
            calls.append((audio[:, 0].tolist(), cond["a"].tolist(), pos[:, 0].tolist()))
            self.assertEqual(cond["b"].item(), 2)
            return audio * (float("nan") if len(calls) == 2 else 1.)

        x = torch.arange(5.).view(5, 1)
        stats = {}
        with patch.object(encoder_cache.server, "precompute_encoder_outputs", side_effect=encode), \
                patch.object(torch, "autocast") as autocast:
            out = encoder_cache._guarded_encode(None, x, {"a": x[:, 0], "b": torch.tensor(2)}, x, 2, stats)
        self.assertEqual(calls[1], calls[2])
        self.assertEqual([c.kwargs["enabled"] for c in autocast.call_args_list], [True, True, False, True])
        self.assertTrue(out.equal(x.half()))
        self.assertEqual(stats, {"encoder_fp32_retries": 1, "encoder_guarded_chunks": 3})
        with patch.object(encoder_cache.server, "precompute_encoder_outputs", return_value=x * float("inf")), \
                patch.object(torch, "autocast"), self.assertRaises(cd.NonFiniteLogits):
            encoder_cache._guarded_encode(None, x, {}, None, 5, None)


class DecodeTest(unittest.TestCase):
    def test_nucleus_keeps_crossing_token_and_restores_vocabulary_ids(self):
        logits = torch.tensor([[0., 2., 3., 1.], [1., 3., 0., 2.]])
        with patch.object(torch, "multinomial", return_value=torch.ones(2, 1).long()) as draw:
            ids = cd._sample(logits, True, .75, 0, 1.)
        self.assertEqual(ids.tolist(), [[1], [3]])
        self.assertEqual(draw.call_args.args[0].gt(0).sum(1).tolist(), [2, 2])
        self.assertEqual(cd._sample(logits, True, .001, 0, 1.).tolist(), [[2], [1]])

    def test_incremental_host_mask_independent_rows_and_sos(self):
        tok = tokenizer()
        ids = torch.tensor([[1, 11, 16], [12, 14, 15], [0, 1, 5]])
        mask = cd._HostMonotonicMask(tok)
        mask.init_from_prompt(ids)
        stock = MonotonicTimeShiftLogitsProcessor(tok)
        for tokens in ([1, 10, 15], [15, 5, 14], [3, 15, 11], [12, 14, 3]):
            expected = stock(ids, torch.zeros(3, 24))
            self.assertTrue(mask.apply(torch.zeros_like(expected)).equal(expected))
            mask.update(tokens)
            ids = torch.cat([ids, torch.tensor(tokens)[:, None]], 1)

    def test_row_eos_masks_survive_bucket_growth(self):
        class Model(torch.nn.Module):
            config = SimpleNamespace(max_target_positions=20)
            device, dtype = torch.device("cpu"), torch.float32

            def prepare_inputs_for_generation(self, ids, **kw):
                return {}

            def forward(self):
                return SimpleNamespace(logits=torch.zeros(2, 1, 24))

        decoder = SimpleNamespace(set_prompt_mask=lambda mask: None, set_encoder_hidden=lambda x: None,
                                  replay=lambda t, p: torch.zeros(2, 24))
        tokens = iter([[[12], [12]], [[9], [16]], [[8], [2]]])
        seen = []

        def prior(ids, scores):
            seen.append(ids[0, -1].item())
            return scores

        with patch.object(cd, "_get_decoder", return_value=(decoder, Mock())), \
                patch.object(cd, "_sample", side_effect=lambda *a: torch.tensor(next(tokens))), \
                patch.object(cd, "_carry_cache") as carry, patch.object(cd, "_GEN_HEADROOM", 1), \
                patch.object(cd, "_CACHE_BUCKETS", (4, 8)), patch.dict(os.environ, GRG_BUCKET_RESTART="0"):
            result, stats = cd.model_generate_compiled(
                Model(), tokenizer(), dict(decoder_input_ids=torch.tensor([[0, 1, 7], [1, 4, 5]]),
                                           encoder_outputs=torch.zeros(2, 2, 2)),
                dict(row_guides=[prior, None], row_lookahead=[10, 0]))
        self.assertEqual(result.tolist(), [[0, 1, 7, 12, 0, 0], [1, 4, 5, 12, 16, 2]])
        self.assertEqual(stats["row_lengths"], [1, 3])
        self.assertEqual(seen, [7])
        carry.assert_called_once()

    def test_prompt_mask_replaced_when_reusing_a_bucket(self):
        dec = SimpleNamespace(row_mask=torch.ones(3, 16, dtype=torch.bool), padding=torch.zeros(3, 1).long())
        set_mask = cd.CUDAGraphDecoder.set_prompt_mask
        set_mask(dec, torch.tensor([[0, 1, 1], [0, 0, 1], [1, 1, 1]]))
        self.assertEqual(dec.padding[:, 0].tolist(), [1, 2, 0])
        self.assertTrue(dec.row_mask[:, 3:].all())
        set_mask(dec, torch.ones(3, 1))
        self.assertTrue(dec.row_mask.all())
        self.assertFalse(dec.padding.any())

    def test_quiet_split_and_no_hold_across_cut(self):
        frames = torch.ones((40, 1000))
        frames[19] = 0
        self.assertEqual(split_windows(frames, list(range(40)), 2, 500, 1000), [0, 19, 40])

        def stream(rows):
            return dict(events=[e for t, kind in rows for e in
                                (Event(E.TIME_SHIFT, t), Event(E.MANIA_COLUMN, 2), Event(kind))],
                        event_times=[t for t, _ in rows for _ in range(3)])

        events, repairs = join_segments([stream([(200, E.HOLD_NOTE), (500, E.CIRCLE)]),
                                         stream([(300, E.HOLD_NOTE), (500, E.HOLD_NOTE_END), (550, E.CIRCLE)])],
                                        [500])
        self.assertEqual(repairs, 2)
        self.assertEqual([e.value for e in events if e.type == E.TIME_SHIFT], [200, 550])
        self.assertEqual(sum(e.type == E.CIRCLE for e in events), 2)
