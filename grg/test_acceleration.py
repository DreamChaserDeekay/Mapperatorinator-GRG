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


class EncoderCacheTest(unittest.TestCase):
    def test_identity_audio_parameter_conditions_and_clear(self):
        class Model(torch.nn.Linear):
            do_style_embed = do_difficulty_embed = do_mapper_embed = do_song_position_embed = False
            device, dtype = torch.device("cpu"), torch.float32
        model = Model(2, 2).eval()
        self.addCleanup(cache.clear_encoder_cache, model)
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
