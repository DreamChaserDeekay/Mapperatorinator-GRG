"""Offline tests of the CPU verifier, audio cache and bounded mania guides."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from grg.repeats import melody_points, verified_repeats
from osuT5.osuT5.event import Event, EventType as E
from osuT5.osuT5.inference import cpu_block as block
from osuT5.osuT5.inference import encoder_cache as cache
from osuT5.osuT5.inference.repeat_guide import repeat_guide
from osuT5.osuT5.model.custom_transformers.configuration_varwhisper import VarWhisperConfig
from osuT5.osuT5.model.custom_transformers.modeling_varwhisper import VarWhisperDecoder


def tiny_model():
    cfg = VarWhisperConfig(vocab_size=48, d_model=16, decoder_layers=2, decoder_attention_heads=2,
                           encoder_attention_heads=2, decoder_ffn_dim=32, pad_token_id=0, bos_token_id=1,
                           eos_token_id=2, decoder_start_token_id=1, max_target_positions=48)
    cfg._attn_implementation = "sdpa"
    decoder = VarWhisperDecoder(cfg).eval()
    base = SimpleNamespace(model=SimpleNamespace(decoder=decoder), proj_out=torch.nn.Linear(16, 48))
    return SimpleNamespace(transformer=base, decoder_embedder=torch.nn.Embedding(48, 16), training=False,
                           dtype=torch.float32, device=torch.device("cpu"), embed_decoder_input=True)


def inputs():
    ids = torch.tensor([[1, 4, 25, 30, 41, 7, 26, 31, 41]])
    return dict(encoder_outputs=torch.randn(1, 11, 16), decoder_input_ids=ids, decoder_attention_mask=ids.ne(0))


def tokenizer():
    starts = {E.TIME_SHIFT: 4, E.CIRCLE: 41, E.HOLD_NOTE: 42, E.MANIA_COLUMN: 30}
    return SimpleNamespace(sos_id=1, pad_id=0, eos_id=2, context_sos={}, context_eos={}, event_start=starts,
                           encode=lambda e: e.value + 4, event_end={E.TIME_SHIFT: 24, E.MANIA_COLUMN: 34})


def options(**kw):
    return dict(dict(num_beams=1, cfg_scale=1, max_length=36, timeshift_bias=0., types_first=False,
                     do_sample=True, top_p=.9, top_k=12, temperature=.9, timing_temperature=1.,
                     mania_column_temperature=1., taiko_hit_temperature=1.), **kw)


class EncoderChunksTest(unittest.TestCase):
    def test_row_order_and_conditioning_across_short_tail(self):
        calls = []

        def encoder(feat):
            calls.append(len(feat))
            return SimpleNamespace(last_hidden_state=feat.transpose(1, 2).double())

        model = SimpleNamespace(
            device="cpu", eval=lambda: None,
            transformer=SimpleNamespace(dtype=torch.float32, model=SimpleNamespace(encoder=encoder)),
            spectrogram=lambda x: x.unsqueeze(-1),
            do_difficulty_embed=True, difficulty_embedder=lambda x: x[:, None],
            do_mapper_embed=True, mapper_embedder=lambda x: x[:, None],
            do_style_embed=False, do_song_position_embed=True, song_pos_embedder=lambda x: x,
            project_encoder_input=False,
        )
        frames = torch.arange(15).view(5, 3).float()
        positions = torch.arange(10).view(5, 2).float()
        cond = dict(difficulty=torch.arange(5), mapper_idx=torch.tensor([7]))
        encode = cache.server.precompute_encoder_outputs
        whole = encode(model, frames, cond, positions, batch_size=5)
        chunks = encode(model, frames, cond, positions, batch_size=2)
        self.assertEqual(calls, [5, 2, 2, 1])
        self.assertTrue(chunks.is_contiguous())
        self.assertEqual(chunks.dtype, torch.float64)
        torch.testing.assert_close(chunks, whole)
        torch.testing.assert_close(chunks[:, 0, 1], torch.arange(5).double())
        torch.testing.assert_close(chunks[:, 1, 2], torch.full((5,), 7.).double())
        torch.testing.assert_close(chunks[:, 2, 3:], positions.double())
        with self.assertRaises(ValueError):
            encode(model, frames[:0], cond, positions, batch_size=5)


class DecodeTest(unittest.TestCase):
    @torch.inference_mode()
    def test_causal_and_rejected_draft_is_overwritten(self):
        torch.manual_seed(92)
        model = tiny_model()
        kwargs = inputs()
        self.assertTrue(block.supports(model, kwargs, options()))
        enc, prompt = kwargs["encoder_outputs"], kwargs["decoder_input_ids"]
        forward = block.CPUBlock(model, enc, 48)
        draft = torch.tensor([[9, 25, 32, 41, 10]])
        accepted = torch.tensor([[11, 26, 31, 41]])
        prefix = forward.forward(prompt, 0, last=True)
        first = forward.forward(draft, prompt.shape[1])
        second = forward.forward(accepted, prompt.shape[1] + 1)
        ids = torch.cat((prompt, draft[:, :1], accepted), dim=1)
        base = model.transformer
        reference = base.model.decoder(inputs_embeds=model.decoder_embedder(ids),
                                       encoder_hidden_states=enc, use_cache=False, return_dict=True)
        logits = base.proj_out(reference.last_hidden_state)[0, prompt.shape[1] - 1:]
        torch.testing.assert_close(torch.cat((prefix, first[:1], second)), logits, atol=1e-5, rtol=1e-5)

    def test_prefix_rejection_keeps_rng_order_and_length(self):
        torch.manual_seed(9)
        model, tok, kwargs = tiny_model(), tokenizer(), inputs()
        for seed in range(5):
            torch.manual_seed(seed)
            baseline, _ = block.generate_cpu(model, tok, kwargs, options(), width=0)
            torch.manual_seed(seed)
            trial, _ = block.generate_cpu(model, tok, kwargs, options(), width=5)
            self.assertTrue(torch.equal(trial, baseline))
            self.assertTrue(trial.shape[1] == 36 or trial[0, -1].item() == tok.eos_id)

    def test_window_workspace_is_causal_and_never_replays_stale_keys(self):
        torch.manual_seed(17)
        model, tok, work = tiny_model(), tokenizer(), {}
        previous = None
        for index, length in enumerate((9, 4, 8, 3)):
            kw = inputs()
            kw["decoder_input_ids"] = kw["decoder_input_ids"][:, :length]
            kw["decoder_attention_mask"] = kw["decoder_attention_mask"][:, :length]
            torch.manual_seed(index)
            fresh, _ = block.generate_cpu(model, tok, kw, options())
            torch.manual_seed(index)
            reused, _ = block.generate_cpu(model, tok, kw, options(), scratch=work)
            self.assertTrue(torch.equal(fresh, reused))
            if previous is not None:
                self.assertIs(work["work"], previous)
            previous = work["work"]
            with torch.inference_mode():
                previous.kv.fill_(torch.nan)
                previous.ids.fill_(47)
            self.assertTrue(torch.equal(fresh, reused))
        for n in range(2, 7):
            for pos in (1, 8, 36 - n):
                causal = previous.causal(pos, n)
                expected = torch.full((n, pos + n), -torch.inf).triu(pos + 1)
                self.assertTrue(torch.equal(causal, expected))

    def test_accepted_draft_saves_calls_and_stops_at_eos(self):
        model, tok, kwargs = tiny_model(), tokenizer(), inputs()
        def next_type(ids, logits):
            logits.fill_(-torch.inf)
            logits[:, tok.eos_id if ids.size(1) >= 18 else 41] = 0.
            return logits
        out, stats = block.generate_cpu(model, tok, kwargs, options(do_sample=False, repeat_guide=next_type))
        self.assertEqual(out[0, -10:].tolist(), [41] * 9 + [tok.eos_id])
        self.assertLess(stats["block_calls"], 10)

    def test_unsupported_configuration(self):
        model, kwargs = tiny_model(), inputs()
        for kw in (dict(num_beams=2), dict(cfg_scale=2), dict(max_length=9), dict(max_length=80),
                   dict(precision="amp")):
            self.assertFalse(block.supports(model, kwargs, options(**kw)))
        for kw in (dict(negative_prompt=torch.ones(1, 1)), dict(decoder_attention_mask=torch.zeros(1, 9)),
                   dict(encoder_outputs=torch.rand(2, 4, 16))):
            self.assertFalse(block.supports(model, {**kwargs, **kw}, options()))
        model.training = True
        self.assertFalse(block.supports(model, kwargs, options()))

    def test_history_stops_at_context_boundary(self):
        d = block.HistoryDraft(tokenizer(), [1, 5, 25, 30, 41, 9, 25, 30])
        self.assertEqual(d.guess(3), [41, 13, 25])
        d.add(1)
        self.assertEqual(d.guess(3), [])

    def test_repeat_uses_only_the_aligned_tap_rank_and_never_commits_a_guess(self):
        tok = tokenizer()
        rows = {(9, 0): [26, 31, 41, 9, 26], (9, 1): [26, 33, 41]}
        draft = block.HistoryDraft(tok, [1, 4, 25, 30, 41, 9, 26], rows)
        self.assertEqual(draft.guess(3), [31, 41, 9])
        for token in (32, 41, 9, 26):
            draft.add(token)
        self.assertEqual(draft.guess(3), [33, 41])
        self.assertEqual(draft.guess(1), [33])
        self.assertEqual(rows[(9, 1)], [26, 33, 41])
        self.assertEqual(draft.history[-4:], [32, 41, 9, 26])
        self.assertEqual(draft.guess(0), [])

        torch.manual_seed(41)
        model, kw = tiny_model(), inputs()
        def reject(ids, logits):
            logits.fill_(-torch.inf)
            logits[:, tok.eos_id if ids.size(1) >= 27 else (9, 26, 32, 41)[(ids.size(1) - 9) % 4]] = 0.
            return logits
        reject.drafts = rows
        proposed, stats = block.generate_cpu(model, tok, kw, options(do_sample=False, repeat_guide=reject))
        normal, _ = block.generate_cpu(model, tok, kw, options(do_sample=False, repeat_guide=reject), width=0)
        self.assertGreater(stats["repeat_drafts"], 0)
        self.assertTrue(torch.equal(proposed, normal))

    def test_timing_context_only_changes_the_draft(self):
        tok = tokenizer()
        tok.event_start.update({E.SNAPPING: 30, E.BEAT: 82})
        tok.event_end.update({E.TIME_SHIFT: 28, E.SNAPPING: 47})
        tok.encode = lambda event: 30 + event.value
        d = block.HistoryDraft(tok, [1, 4, 82, 24, 82, 1, 4, 31, 70])
        d.add(14)
        self.assertEqual(d.guess(1), [32])
        self.assertEqual(d.history, [4, 31, 70, 14])
        self.assertEqual(d.guess(0), [])


    def test_timing_guesses_follow_the_accepted_meter_and_stop_at_window_end(self):
        tok = tokenizer()
        tok.event_start.update({E.BEAT: 582, E.MEASURE: 583, E.TIMING_POINT: 584})
        tok.event_end[E.TIME_SHIFT] = 159
        draft = block.TimingDraft(tok, [1, 5, 583, 25, 582, 45, 582, 65, 583, 85, 582])
        self.assertEqual(draft.guess(5), [105, 582, 125, 583, 145])
        self.assertEqual(draft.guess(0), [])
        draft.add(105)
        self.assertEqual(draft.guess(6), [582, 125, 583, 145, 582])
        draft.add(584)  # New timing point, never extrapolate across it.
        self.assertEqual(draft.guess(5), [])
        draft.add(119)
        draft.add(582)
        self.assertEqual(draft.guess(5), [133, 582, 147, 582])
        draft.add(1)
        self.assertEqual(draft.guess(5), [])

    def test_irregular_timing_keeps_the_suffix_matcher(self):
        tok = tokenizer()
        tok.event_start.update({E.BEAT: 582, E.MEASURE: 583})
        tok.event_end[E.TIME_SHIFT] = 500
        draft = block.TimingDraft(tok, [1, 7, 583, 44, 582, 128, 582])
        self.assertEqual(draft.guess(5), draft._local(5))


    def test_grid_rounding_resets_between_contexts(self):
        tok = tokenizer()
        tok.event_start.update({E.SNAPPING: 30, E.BEAT: 82})
        tok.event_end.update({E.TIME_SHIFT: 28, E.SNAPPING: 47})
        tok.encode = lambda event: 30 + event.value
        d = block.HistoryDraft(tok, [1, 4, 82, 25, 82, 1, 4, 31, 70, 9, 34, 70])
        self.assertTrue(d.residual)
        d.add(1)
        self.assertFalse(d.residual)
        self.assertEqual(d.guess(5), [])


class BucketCarryTest(unittest.TestCase):
    """A CUDA window that fills its static-cache bucket goes on in a larger one
    (compiled_decode._carry_cache) instead of starting over: the positions it
    filled are copied, and the cross-attention keys and values unless the two
    buckets share one cross-attention cache (as compiled_decode's do)."""

    @staticmethod
    def _cache(length, cross=None):
        def layer(n):
            return SimpleNamespace(keys=torch.zeros(1, 2, n, 3), values=torch.zeros(1, 2, n, 3))
        return SimpleNamespace(self_attention_cache=SimpleNamespace(layers=[layer(length), layer(length)]),
                               cross_attention_cache=cross or SimpleNamespace(layers=[layer(5), layer(5)]),
                               is_updated={0: False, 1: False})

    def test_filled_positions_and_cross_attention_move_to_the_larger_bucket(self):
        from osuT5.osuT5.inference import compiled_decode as cd
        src = self._cache(4)
        for layer in src.self_attention_cache.layers + src.cross_attention_cache.layers:
            layer.keys.normal_()
            layer.values.normal_()
        dst = self._cache(8)
        cd._carry_cache(src, dst, 3)
        for s, d in zip(src.self_attention_cache.layers, dst.self_attention_cache.layers):
            self.assertTrue(torch.equal(d.keys[:, :, :3], s.keys[:, :, :3]))
            self.assertTrue(torch.equal(d.values[:, :, :3], s.values[:, :, :3]))
            self.assertFalse(d.keys[:, :, 3:].any() or d.values[:, :, 3:].any())
        for s, d in zip(src.cross_attention_cache.layers, dst.cross_attention_cache.layers):
            self.assertTrue(torch.equal(d.keys, s.keys) and torch.equal(d.values, s.values))
        self.assertEqual(dst.is_updated, {0: True, 1: True})
        shared = self._cache(8, cross=src.cross_attention_cache)
        before = [layer.keys.clone() for layer in src.cross_attention_cache.layers]
        cd._carry_cache(src, shared, 4)
        self.assertTrue(all(torch.equal(b, layer.keys) for b, layer in zip(before, src.cross_attention_cache.layers)))
        self.assertTrue(torch.equal(shared.self_attention_cache.layers[1].values[:, :, :4],
                                    src.self_attention_cache.layers[1].values))

    def test_a_bucket_grows_to_the_next_one_with_headroom(self):
        from osuT5.osuT5.inference import compiled_decode as cd
        # a window stopped at 768 with the model's 2560 cap: 768 + 384 headroom fits 1280
        self.assertEqual(cd._bucket_ceil(min(768 + cd._GEN_HEADROOM, 2560), 2560), 1280)
        self.assertEqual(cd._bucket_ceil(min(2300 + cd._GEN_HEADROOM, 2560), 2560), 2560)
        self.assertEqual(cd._bucket_ceil(min(400 + cd._GEN_HEADROOM, 900), 2560), 1024)


class EncoderCacheTest(unittest.TestCase):
    def _cpu_model(self):
        class Model(torch.nn.Linear):
            do_style_embed = do_difficulty_embed = do_mapper_embed = do_song_position_embed = False
            device, dtype = torch.device("cpu"), torch.float32
        model = Model(2, 2).eval()
        self.addCleanup(cache.clear_encoder_cache, model)
        return model

    def test_lru_eviction_and_shared_byte_ceiling(self):
        model = self._cpu_model()
        def run(i):
            return cache.cached_encode(model, torch.full((2, 4), float(i)), {}, None, batch_size=2)
        with patch.object(cache.server, "precompute_encoder_outputs",
                          side_effect=lambda *_a, **_k: torch.zeros(10)[:1]) as encode:
            with patch.object(cache, "_MAX_SONGS", 2):
                a = run(1)
                run(2)
                self.assertIs(run(1), a)
                run(3)
                self.assertIs(run(1), a)
                run(2)
                self.assertEqual(encode.call_count, 4)
            cache.clear_encoder_cache(model)
            # Two 4-byte views retain 80 bytes. With room for only one storage, A is evicted.
            with patch.object(cache, "_LIMIT", 64):
                run(1)
                run(2)
                run(1)
                self.assertEqual(encode.call_count, 7)

    def test_swapping_only_the_output_head_does_not_reencode_the_song(self):
        model = self._cpu_model()
        model.spectrogram = torch.nn.Linear(2, 2)
        model.transformer = torch.nn.Module()
        model.transformer.model = torch.nn.Module()
        model.transformer.model.encoder = torch.nn.Linear(2, 2)
        model.project_encoder_input = True
        model.encoder_embedder = torch.nn.Linear(2, 2)
        frames = torch.randn(2, 4)
        def run():
            cache.cached_encode(model, frames, {}, None, batch_size=2)
        with patch.object(cache.server, "precompute_encoder_outputs", return_value=torch.zeros(1)) as encode:
            run()
            model.transformer.proj_out = torch.nn.Linear(2, 3)
            run()
            self.assertEqual(encode.call_count, 1)
            for part in (model.encoder_embedder, model.transformer.model.encoder, model.spectrogram):
                with torch.no_grad():
                    part.weight.mul_(.5)
                run()
            self.assertEqual(encode.call_count, 4)

    def test_cuda_model_reuses_cpu_held_outputs_keyed_by_its_fp32_encoder(self):
        """A CUDA worker model (its tensors are irrelevant here) keeps its results in
        CPU memory. The fp32 encoder that runs (_grg_encoder32, outside the module
        tree) is what the key reads, and having one keys apart from not having one."""
        model = self._cpu_model()
        model.device = torch.device("cuda")
        model.spectrogram = torch.nn.Linear(2, 2)
        model.transformer = torch.nn.Module()
        model.transformer.model = torch.nn.Module()
        model.transformer.model.encoder = torch.nn.Identity()
        model.project_encoder_input = False
        encoder32 = torch.nn.Linear(2, 2)
        frames = torch.randn(3, 4)
        def run():
            return cache.cached_encode(model, frames, {}, None, batch_size=2)
        with patch.object(cache.server, "precompute_encoder_outputs", return_value=torch.zeros(3, 2)) as encode:
            run()
            self.assertIs(run(), run())
            self.assertEqual(encode.call_count, 1)
            object.__setattr__(model, "_grg_encoder32", encoder32)
            run()
            run()
            self.assertEqual(encode.call_count, 2)
            with torch.no_grad():
                encoder32.weight.mul_(.5)
            run()
            self.assertEqual(encode.call_count, 3)
            # threads do not key a GPU's results
            model._grg_encoder_threads = 3
            run()
            self.assertEqual(encode.call_count, 3)

    def test_a_small_gpu_caps_the_encoder_batch_the_same_way_every_time(self):
        """A 6 GB card runs four windows at a time (more spilled into system memory),
        8-11 GB eight; a larger card, a CPU model or GRG_ENCODER_BATCH as asked. The
        batch is part of the key, so a song encoded twice is found again."""
        model = self._cpu_model()
        self.assertEqual(cache.encoder_batch(model, 16), 16)
        model.device = torch.device("cuda")
        for gib, batch in ((6, 4), (8, 8), (11, 8), (24, 16)):
            with patch.object(cache.torch.cuda, "get_device_properties",
                              return_value=SimpleNamespace(total_memory=gib * 1024**3 - 1)):
                self.assertEqual(cache.encoder_batch(model, 16), batch)
                self.assertEqual(cache.encoder_batch(model, 2), 2)
                with patch.dict(cache.os.environ, {"GRG_ENCODER_BATCH": "3"}):
                    self.assertEqual(cache.encoder_batch(model, 16), 3)
        model.spectrogram = torch.nn.Linear(2, 2)
        model.transformer = torch.nn.Module()
        model.transformer.model = torch.nn.Module()
        model.transformer.model.encoder = torch.nn.Identity()
        model.project_encoder_input = False
        frames = torch.randn(9, 4)
        stats = {}
        with patch.object(cache.torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=6 * 1024**3)), \
                patch.object(cache.torch.cuda, "empty_cache") as release, \
                patch.object(cache.server, "precompute_encoder_outputs", return_value=torch.zeros(9, 2)) as encode:
            cache.cached_encode(model, frames, {}, None, batch_size=16, stats=stats)
            cache.cached_encode(model, frames, {}, None, batch_size=16, stats=stats)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(encode.call_args.kwargs["batch_size"], 4)
        self.assertEqual(stats["encoder_batch"], 4)
        self.assertTrue(stats["encoder_hit"])
        release.assert_called_once()

    def test_thread_limit_restored_on_hit_miss_failure_and_changed_budget(self):
        model = self._cpu_model()
        frames = torch.zeros(2, 4)
        threads = [4]
        def set_threads(n):
            threads.append(n)
        seen = []
        def encode(*args, **kwargs):
            seen.append(threads[-1])
            return torch.zeros(1)
        def run():
            cache.cached_encode(model, frames, {}, None, batch_size=2)
        with patch.object(torch, "set_num_threads", set_threads), patch.object(
                torch, "get_num_threads", lambda: threads[-1]), patch.object(
                cache.server, "precompute_encoder_outputs", side_effect=encode) as mock:
            model._grg_encoder_threads = 8
            run()
            run()
            self.assertEqual(threads, [4, 8, 4])
            model._grg_encoder_threads = 6
            run()
            self.assertEqual(seen, [8, 6])
            frames.add_(1)
            mock.side_effect = ValueError("bad window")
            with self.assertRaisesRegex(ValueError, "bad window"):
                run()
            self.assertEqual(threads, [4, 8, 4, 6, 4, 6, 4])

    def test_identity_audio_parameter_conditions_and_clear(self):
        model = self._cpu_model()
        frames = torch.arange(36.).unfold(0, 8, 4)
        with patch.object(cache.server, "precompute_encoder_outputs", return_value=torch.zeros(8, 2)) as encode:
            def run(f=frames, batch=4):
                cache.cached_encode(model, f, {}, None, batch_size=batch)
            run()
            run(frames.clone())
            self.assertEqual(encode.call_count, 1)
            frames[0, 0] += .1
            run()
            run(batch=2)
            with torch.no_grad():
                model.weight.add_(.5)
            run(batch=2)
            cache.clear_encoder_cache(model)
            run(batch=2)
            self.assertEqual(encode.call_count, 5)
            model.do_difficulty_embed = True
            run(batch=2)
            run(batch=2)
            self.assertEqual(encode.call_count, 7)
            model.do_difficulty_embed = False
            with patch.object(cache, "_LIMIT", 10):
                run()
                run()
            self.assertEqual(encode.call_count, 9)


class CueTest(unittest.TestCase):
    def test_partial_match_needs_melody_and_real_time_alignment(self):
        sections = [dict(t=t, endT=t + ms, startBeat=0, endBeat=ms // 500, confidence=.66, group="r", energy=.9)
                    for t, ms in [(0, 16000), (20000, 8000)]]
        onsets = [dict(t=s["t"] + 240 * i, melody=.85, harmonic=.8, pitch=56 + i % 8)
                  for s in sections for i in range(30)]
        data = dict(onsets=onsets, sections=sections)
        self.assertFalse(verified_repeats(data))
        self.assertEqual(len(verified_repeats(data, fragments=True)), 1)
        self.assertGreater(len(melody_points(data)), 20)
        for o in onsets:
            o["pitch"] = 60
        self.assertFalse(verified_repeats(data, fragments=True))
        self.assertFalse(melody_points(data))

    def test_melody_uses_the_previous_emitted_column_not_an_unplayed_onset(self):
        tok = tokenizer()
        tok.event_end[E.TIME_SHIFT] = 255
        tok.event_start.update({E.MANIA_COLUMN: 260, E.CIRCLE: 270, E.HOLD_NOTE: 271})
        def apply(notes, here=63, before=60, weight=1.):
            points = [(200, .5, 1., before), (300, .9, 1., 70), (400, .5, weight, here)]
            g = repeat_guide(tok, [], [], [], 0, 0, 1200, 2, 10, keys=4, melody=points)
            scores = torch.zeros(1, 280)
            scores[0, 263] = -torch.inf
            out = g(torch.tensor([[1, 2] + notes]), scores.clone())
            device = g._gpu(torch.tensor(notes), scores.clone())
            torch.testing.assert_close(out, device)
            self.assertEqual(out[0, 263], -torch.inf)
            return out[0, 260:263]
        history = [24, 261, 270, 44]
        self.assertGreater(apply(history)[2], apply(history)[0])
        self.assertLess(apply(history, here=57)[2], apply(history, here=57)[0])
        self.assertGreater(apply(history)[2], apply(history, weight=.5)[2])
        # No steering from a hold/release, chord, octave error, repeated
        # pitch, missing lead or key at the edge of the keyboard.
        plain = apply([44])
        for prefix in ([24, 261, 271], [24, 262, 270, 24, 261, 270],
                       [10, 261, 270], [24, 263, 270]):
            torch.testing.assert_close(apply(prefix + [44]), plain)
        torch.testing.assert_close(apply(history, here=60), plain)
        torch.testing.assert_close(apply(history, here=80), plain)
        torch.testing.assert_close(apply([24, 257, 261, 270, 44, 257]), apply(history))
        self.assertEqual(apply([24, 261, 270, 44, 260, 270, 44]).abs().sum(), 0)

    def test_only_past_verified_phrases_offer_tap_drafts_and_logits_stay_the_same(self):
        tok = tokenizer()
        tok.event_end[E.TIME_SHIFT] = 255
        tok.event_start.update({E.MANIA_COLUMN: 260, E.CIRCLE: 270, E.HOLD_NOTE: 271, E.SNAPPING: 256})
        tok.encode = lambda e: tok.event_start[e.type] + (e.value or 0)
        events, times = [], []
        for i in range(12):
            t = 105 + i * 100
            events.extend([Event(E.TIME_SHIFT, t), Event(E.SNAPPING, 1), Event(E.MANIA_COLUMN, i % 4), Event(E.CIRCLE)])
            times.extend([t] * 4)
        def prior(start=0, confidence=.85, enabled=True):
            spans = [dict(sourceMs=start, targetMs=4000, durationMs=2000, confidence=confidence)]
            return repeat_guide(tok, spans, events, times, 4000, 0, 2000, 2, 10,
                                keys=4, density=8., draft_taps=enabled)
        origin = prior(enabled=False)
        current = prior()
        self.assertIsNone(prior(start=3000))
        self.assertIsNone(prior(confidence=.69))
        self.assertEqual(origin.drafts, {})
        self.assertEqual(current.drafts[(14, 0)][:5], [257, 260, 270, 24, 257])
        ids = torch.tensor([[1, 2, 14, 257, 260, 270]])
        self.assertTrue(torch.equal(origin(ids, torch.zeros(1, 280)), current(ids, torch.zeros(1, 280))))

    def test_pulse_prediction_is_reserved_for_fast_wide_tap_runs(self):
        tok = tokenizer()
        tok.event_end[E.TIME_SHIFT] = 255
        tok.event_start.update({E.MANIA_COLUMN: 260, E.CIRCLE: 270, E.HOLD_NOTE: 271})
        spans = [dict(sourceMs=0, targetMs=4000, durationMs=2000, confidence=.85)]

        def prior(interval, has_hold=False):
            times = [i * interval for i in range(16)]
            events = [Event(E.CIRCLE) for _ in times]
            if has_hold:
                events[10] = Event(E.HOLD_NOTE)
            return repeat_guide(tok, spans, events, times, 4000, 0, 2000, 2, 10, keys=6, density=10.)

        self.assertFalse(prior(125).upcoming)
        self.assertFalse(prior(60, True).upcoming)
        g = prior(60)
        history = [4 + 24, 260, 270]
        scores = torch.zeros(1, 280)
        host = g(torch.tensor([[1, 2] + history]), scores.clone())
        torch.testing.assert_close(host, g._gpu(torch.tensor(history), scores.clone()))
        self.assertGreater(host[0, 4 + 30], host[0, 4 + 36])

    def test_likelihoods_chords_masks_and_gpu_formula(self):
        tok = tokenizer()
        tok.event_end[E.TIME_SHIFT] = 255
        tok.event_start.update({E.MANIA_COLUMN: 260, E.CIRCLE: 270, E.HOLD_NOTE: 271})
        spans = [dict(sourceMs=0, targetMs=4000, durationMs=2000, confidence=.85)]
        times = [i * 200 for i in range(10)] + [400]
        events = [Event(E.CIRCLE) for _ in times]
        def prior(density):
            return repeat_guide(tok, spans, events, times, 4000, 0, 2000, 2, 10, keys=4,
                                melody=[(4400, 1., .9)], density=density)
        guide = prior(8.)
        one = [44, 261, 270]
        def apply(history, g=guide):
            scores = torch.zeros(1, 280)
            scores[0, 261] = -torch.inf
            host = g(torch.tensor([[1, 2] + history]), scores.clone())
            device = g._gpu(torch.tensor(history), scores.clone())
            torch.testing.assert_close(device, host)
            self.assertEqual(host[0, 261], -torch.inf)
            return host[0]
        self.assertGreater(apply([44])[263], apply([44])[260])
        self.assertGreater(apply(one)[44], 0)
        self.assertGreater(apply(one)[44], apply(one, prior(1.))[44])
        self.assertLess(apply(one + one)[44], 0)
        self.assertLess(apply([24, 260, 270])[24], 0)
        self.assertEqual(apply([90])[263], 0)
        # A completed 400 ms group can favor the 600 ms group over a
        # later (also valid) 800 ms group. No contribution at a gap.
        self.assertGreater(apply(one)[64], apply(one)[84])
        self.assertEqual(apply(one)[74], 0.)
        self.assertEqual(apply([44])[64], 0.)
        self.assertTrue(torch.isfinite(apply([254, 260, 270])[254]))
        self.assertGreaterEqual(apply([254, 260, 270])[255], 0.)
