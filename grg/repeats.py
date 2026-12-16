"""Build optional mania repeat spans from the game's offline audio analysis."""

from bisect import bisect_left
from math import ceil, isfinite


def _ends_in_silence(analysis, times, end):
    """A final matched phrase followed only by decay and >=1 s of silence."""
    wave = analysis.get("waveform") or {}
    frame = wave.get("frameMs") or 0
    peaks = wave.get("peaks") or []
    duration = analysis.get("durationMs") or 0
    if not (0 < frame <= 25 and duration >= end + 1200 and times and times[-1] < end - 60
            and len(peaks) * frame >= duration - frame):
        return False
    # Keep any final crash, pickup, fade-in or other activity. Analyzed
    # onsets alone may miss percussion, so also require a decaying waveform.
    tail = peaks[int(end / frame) - 1:]
    return (end >= frame and len(tail) * frame >= 1200
            and all(b <= a + 0.002 for a, b in zip(tail, tail[1:]))
            and max(tail[ceil(200 / frame) + 2:]) <= 0.002)


def _matches(left, right):
    """One-to-one rhythm AND pitched-lead agreement, in relative ms."""
    i = j = aligned = pitched = same = 0
    while i < len(left) and j < len(right):
        t, pitch = left[i]
        u, other = right[j]
        if abs(t - u) <= 35:
            aligned += 1
            if pitch is not None and other is not None:
                pitched += 1
                same += abs(pitch - other) <= 1
            i += 1
            j += 1
        elif t < u:
            i += 1
        else:
            j += 1
    return (aligned >= 8 and aligned >= 0.80 * max(len(left), len(right))
            and pitched >= 6 and same >= 0.70 * pitched)


def verified_repeats(analysis):
    """Conservatively match repeated section groups. No chart or labels required."""
    onsets = sorted(analysis.get("onsets", ()), key=lambda o: o["t"])
    times = [o["t"] for o in onsets]

    def phrase(start, duration):
        # Allow small early timing residuals at the first downbeat.
        left = bisect_left(times, start - 25)
        right = bisect_left(times, start + duration - 25)
        return [(o["t"] - start, o.get("pitch") if (o.get("melody") or 0) >= 0.5
                 and (o.get("harmonic") or 0) >= 0.5 else None) for o in onsets[left:right]]

    first = {}
    spans = []
    for section in sorted(analysis.get("sections", ()), key=lambda s: s["t"]):
        group = section.get("group")
        start = section["t"]
        length = section["endT"] - start
        energy = section.get("energy") or 0
        confidence = section.get("confidence") or 0
        if not (group and isfinite(start) and start >= 0 and isfinite(length) and length > 0
                and isfinite(energy) and energy > 0 and 0.7 <= confidence <= 1):
            continue
        if group not in first:
            first[group] = start, length, energy, confidence
            continue
        src, ref_len, ref_energy, ref_conf = first[group]
        common = min(ref_len, length)
        if (src + ref_len > start or common < 0.8 * max(ref_len, length)
                or min(ref_energy, energy) < 0.8 * max(ref_energy, energy)):
            continue
        if _matches(phrase(src, common), phrase(start, common)):
            span = dict(sourceMs=src, targetMs=start, durationMs=common, confidence=min(confidence, ref_conf))
            if _ends_in_silence(analysis, times, start + common):
                span["silentTail"] = 1.0
            spans.append(span)
    return spans
