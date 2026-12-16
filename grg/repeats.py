"""Build optional mania repeat spans from the game's offline audio analysis."""

from bisect import bisect_left
from math import ceil, isfinite
from statistics import median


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


def _matches(left, right, *, fragment=False):
    """One-to-one rhythm AND pitched-lead agreement, in relative ms."""
    i = j = aligned = pitched = same = 0
    notes = set()
    while i < len(left) and j < len(right):
        t, pitch = left[i]
        u, other = right[j]
        if abs(t - u) <= 35:
            aligned += 1
            if pitch is not None and other is not None:
                pitched += 1
                if abs(pitch - other) <= 1:
                    same += 1
                    notes.add(round(pitch))
            i += 1
            j += 1
        elif t < u:
            i += 1
        else:
            j += 1
    if fragment:
        # A shared drum loop alone does not identify a melody. Require a
        # varied lead with stricter agreement for a partial match.
        return (aligned >= 12 and aligned >= .78 * max(len(left), len(right))
                and same >= 7 and same >= .75 * pitched and len(notes) >= 3)
    return (aligned >= 8 and aligned >= 0.80 * max(len(left), len(right))
            and pitched >= 6 and same >= 0.70 * pitched)


def verified_repeats(analysis, *, fragments=False):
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
                and isfinite(energy) and energy > 0 and (.55 if fragments else .7) <= confidence <= 1):
            continue
        if group not in first:
            first[group] = start, length, energy, confidence, section
            continue
        src, ref_len, ref_energy, ref_conf, ref = first[group]
        common = min(ref_len, length)
        if src + ref_len > start or min(ref_energy, energy) < .78 * max(ref_energy, energy):
            continue
        if (min(confidence, ref_conf) >= .7 and common >= .8 * max(ref_len, length)
                and min(ref_energy, energy) >= .8 * max(ref_energy, energy)
                and _matches(phrase(src, common), phrase(start, common))):
            span = dict(sourceMs=src, targetMs=start, durationMs=common, confidence=min(confidence, ref_conf))
            if _ends_in_silence(analysis, times, start + common):
                span["silentTail"] = 1.0
            spans.append(span)
        elif fragments:
            # Reprises can have a different ending or number of bars. Only
            # transfer complete 16-beat fragments that agree in real time.
            beats = section.get("endBeat", 0) - section.get("startBeat", 0)
            ref_beats = ref.get("endBeat", 0) - ref.get("startBeat", 0)
            if not (16 <= min(beats, ref_beats) <= 4096 and max(confidence, ref_conf) >= .6):
                continue
            a, b = ref_len * 16 / ref_beats, length * 16 / beats
            if min(a, b) < 2000 or abs(a - b) > 35:
                continue
            for i in range(int(min(beats, ref_beats) // 16)):
                left, right = src + i * a, start + i * b
                width = min(a, b)
                if _matches(phrase(left, width), phrase(right, width), fragment=True):
                    spans.append(dict(sourceMs=left, targetMs=right, durationMs=width,
                                      confidence=.75, fragment=True))
    return spans


def melody_points(analysis):
    """Reliable lead onsets -> (ms, register 0..1, confidence, pitch).

    Normalize within the song so a flute does not live on the rightmost key.
    A flat pitch or a single sound repeated without melodic motion abstains.
    """
    lead = []
    for o in sorted(analysis.get("onsets", ()), key=lambda x: x["t"]):
        t, pitch = o["t"], o.get("pitch")
        tone, melody = o.get("harmonic") or 0, o.get("melody") or 0
        if (pitch is None or not 20 <= pitch <= 110 or not isfinite(t) or t < 0
                or not .5 <= tone <= 1 or not .55 <= melody <= 1 or o.get("source") == "drums"):
            continue
        weight = tone * melody
        if lead and t - lead[-1][0] < 60:
            if weight <= lead[-1][2]:
                continue
            lead.pop()
        lead.append((t, pitch, weight))
    if len(lead) < 6:
        return []
    pitches = sorted(p for _, p, _ in lead)
    if pitches[-1 - len(lead) // 10] - pitches[len(lead) // 10] < 3:
        return []
    center = median(pitches)
    half = max(5., 2 * median(abs(p - center) for p in pitches))
    # Do not assume the previous audio onset was mapped. The decoder
    # looks up the pitch of the last *played* note in its accepted prefix.
    return [(t, min(1., max(0., .5 + .33 * (p - center) / half)), w, p)
            for t, p, w in lead]
