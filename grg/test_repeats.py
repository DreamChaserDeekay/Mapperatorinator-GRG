import unittest
from types import SimpleNamespace

import torch

from grg.compare_repeats import counts
from grg.repeats import verified_repeats
from osuT5.osuT5.event import Event, EventType as E
from osuT5.osuT5.inference.repeat_guide import repeat_guide, without_tail_starts


def fixture():
    sections = [dict(t=t, endT=t + 2000, energy=1., group="C", confidence=.8)
                for t in (0, 4000, 8000)]
    onsets = [dict(t=s["t"] + i * 200, pitch=60 + i, melody=.8, harmonic=.7)
              for s in sections for i in range(10)]
    return dict(sections=sections, onsets=onsets)


class MatchingTest(unittest.TestCase):
    def test_report_separates_chords_and_clips_extra_tail(self):
        text = ("[HitObjects]\n0,0,0,1,0\n1,0,0,128,0,200:0\n"
                "0,0,3990,1,0\n0,0,6000,1,0\n")
        pair = counts(text, verified_repeats(fixture()))[0]
        self.assertEqual(pair["sourceMs"], dict(notes=2, holds=1, instants=1))
        self.assertEqual(pair["targetMs"], dict(notes=1, holds=0, instants=1))

    def test_only_mark_verified_silent_tail(self):
        analysis = fixture()
        analysis.update(durationMs=12000, waveform=dict(frameMs=20, peaks=[.4] * 500 + [.1, .03] + [0.] * 98))
        spans = verified_repeats(analysis)
        self.assertNotIn("silentTail", spans[0])
        self.assertEqual(spans[1]["silentTail"], 1)
        analysis["waveform"]["peaks"][507] = .06
        self.assertNotIn("silentTail", verified_repeats(analysis)[1])
        analysis["waveform"]["peaks"][507] = 0.
        analysis["onsets"].append(dict(t=10000))
        self.assertNotIn("silentTail", verified_repeats(analysis)[1])

    def test_match_first_phrase_and_clip_tail(self):
        analysis = fixture()
        analysis["sections"][-1]["endT"] += 250
        spans = verified_repeats(analysis)
        self.assertEqual([s["targetMs"] for s in spans], [4000, 8000])
        self.assertEqual([s["sourceMs"] for s in spans], [0, 0])
        self.assertEqual(spans[-1]["durationMs"], 2000)

    def test_reject_different_pitch_or_rhythm(self):
        analysis = fixture()
        for o in analysis["onsets"][10:20]:
            o["pitch"] += 4
        for o in analysis["onsets"][20:]:
            o["t"] += 60
        self.assertFalse(verified_repeats(analysis))
        self.assertFalse(verified_repeats({}))

    def test_reject_unreliable_or_changed_sections(self):
        for key, value in (("energy", .4), ("confidence", .69), ("group", None), ("endT", 3000)):
            with self.subTest(key=key):
                analysis = fixture()
                analysis["sections"][0][key] = value
                self.assertFalse(any(s["sourceMs"] == 0 for s in verified_repeats(analysis)))


class GuidanceTest(unittest.TestCase):
    def test_cut_whole_groups_while_preserving_releases(self):
        def group(t, kind, col):
            return [Event(E.TIME_SHIFT, t), Event(E.MANIA_COLUMN, col), Event(kind)]

        start = group(9000, E.HOLD_NOTE, 2)
        tap = group(9950, E.CIRCLE, 0)
        junk = group(9989, E.CIRCLE, 0) + group(10050, E.HOLD_NOTE, 1)
        release = group(10100, E.HOLD_NOTE_END, 2)
        self.assertEqual(without_tail_starts(start + tap + junk + release, 10000), start + tap + release)

    def guide(self, *, holds=0, count=10, frame=3900, lo=0, hi=2300, confidence=.8):
        # Negative time tokens shift the zero point within the vocabulary.
        tok = SimpleNamespace(event_start={E.TIME_SHIFT: 4, E.HOLD_NOTE: 300},
                              event_end={E.TIME_SHIFT: 290}, encode=lambda e: 14 + e.value)
        spans = [dict(sourceMs=0, targetMs=4000, durationMs=2000, confidence=confidence)]
        events = [Event(E.HOLD_NOTE if i < holds else E.CIRCLE) for i in range(count)]
        return repeat_guide(tok, spans, events, [i * 200 for i in range(count)], frame, lo, hi, 2, 10)

    def test_local_penalty_only_changes_hold_start(self):
        prior = self.guide()
        scores = torch.zeros(1, 320)
        ids = torch.tensor([[1, 2, 24, 295, 296, 297]])
        out = prior(ids, scores)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(out[0, 300], 0)
        self.assertEqual(out.count_nonzero(), 1)

    def test_ignore_prompt_older_timestamps_and_other_beat_positions(self):
        prior = self.guide()
        for ids in ([1, 24], [1, 24, 295], [1, 2, 24, 295, 34, 297],
                    [1, 2, 23, 297], [1, 2, 27, 297], [1, 2, 224, 297]):
            with self.subTest(ids=ids):
                scores = prior(torch.tensor([ids]), torch.zeros(1, 320))
                self.assertEqual(scores.count_nonzero(), 0)

    def test_skip_sparse_incomplete_and_hold_heavy_phrases(self):
        for kwargs in (dict(count=7), dict(holds=2), dict(confidence=.69),
                       dict(frame=1000, hi=5000), dict(frame=6200), dict(lo=2150)):
            with self.subTest(kwargs=kwargs):
                self.assertIsNone(self.guide(**kwargs))

    def test_ignore_trimmed_region_and_preserve_mask(self):
        prior = self.guide(lo=150)
        self.assertEqual(prior(torch.tensor([[1, 2, 24]]), torch.zeros(1, 320)).count_nonzero(), 0)
        scores = torch.zeros(1, 320)
        scores[0, 300] = -torch.inf
        self.assertEqual(prior(torch.tensor([[1, 2, 44]]), scores)[0, 300], -torch.inf)
