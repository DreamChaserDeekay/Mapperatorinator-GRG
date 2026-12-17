"""Bounded mania priors derived from the current performance and its audio."""

from collections import Counter
from math import isfinite

import torch

from ..event import Event, EventType


def _motion(keys):
    """Directional bias for a single melodic step, indexed by sign and starting lane."""
    def bonus(lane, sign, other):
        if not 0 <= lane + sign < keys:  # allow a fold at the edge
            return 0.
        delta = (other - lane) * sign
        if delta < 0:
            return -.6
        return {0: -.25, 1: 1., 2: .68, 3: .18}.get(delta, 0.)
    return [[[bonus(col, sign, k) for k in range(keys)] for col in range(keys)] for sign in (-1, 1)]


class _ManiaPrior:
    """Add finite logits after the model masks. Never force an event or a lane.

    In time-first mania a group has 3..6 tokens: time, optional snap, column,
    optional hitsound/volume, then type. The suffix is enough for a three-note
    chord. No mutable count can leak across a retry or a rejected draft.
    """

    def __init__(self, tokenizer, prompt_len, holds, cutoff, columns, chords, attacks, upcoming, lead, step_ms):
        self.cutoff = cutoff
        self.prompt_len = prompt_len
        self.hold = tokenizer.event_start[EventType.HOLD_NOTE]
        self.circle = tokenizer.event_start.get(EventType.CIRCLE, -1)
        self.column = tokenizer.event_start.get(EventType.MANIA_COLUMN, -1)
        self.start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.holds = holds
        self.columns = columns
        self.chords = chords
        self.attacks = attacks
        self.upcoming = upcoming
        self.lead = lead
        self.step_ms = step_ms
        self.keys = len(columns[0]) if columns else 0
        self.device = None

    def _prepare(self, scores):
        if self.device == (scores.device, scores.dtype):
            return
        self.device = (scores.device, scores.dtype)
        self._hold, self._chord, self._attack, self._columns = (
            torch.tensor(data, device=scores.device, dtype=scores.dtype)
            for data in (self.holds, self.chords, self.attacks, self.columns)
        )
        if self.lead:
            self._lead = torch.tensor(self.lead, device=scores.device, dtype=torch.float32)
            self._motion = scores.new_tensor(_motion(self.keys))
            self._tail = torch.arange(18, device=scores.device)
        if self.upcoming:
            # A time step only ever addresses a five-token neighbourhood.
            # Avoid an O(vocabulary²) bias matrix.
            self._next = torch.tensor([t for t, _ in self.upcoming], device=scores.device)
            self._bonus = scores.new_tensor([weight for _, weight in self.upcoming])
            self._ticks = torch.arange(-2, 3, device=scores.device)

    def __call__(self, input_ids, scores):
        tail = input_ids[0, max(self.prompt_len, input_ids.shape[1] - 18):]
        if not tail.numel():
            return scores
        self._prepare(scores)
        if tail.device.type != "cpu":
            return self._gpu(tail, scores)
        ids = tail.tolist()
        times = [(n, t - self.start) for n, t in enumerate(reversed(ids)) if self.start <= t < self.end]
        if not times:
            return scores
        age, step = times[0]
        count = min(3, sum(abs(step - s) <= 1 for _, s in times))
        if age < 6 and self.holds[step]:
            scores[0, self.hold] -= self.holds[step]
        if self.columns and age <= 1 and count == 1:
            region = scores[0, self.column:self.column + self.keys]
            region += self._columns[step]
            if self.lead and len(times) > 1 and ids[-2 - age] == self.circle:
                prev_age, prev = times[1]
                if (60 <= (step - prev) * self.step_ms <= 600
                        and (len(times) == 2 or abs(prev - times[2][1]) > 1)):
                    here, w = self.lead[step]
                    before, v = self.lead[prev]
                    if min(w, v) > 0 and .75 <= abs(here - before) <= 12:
                        # The column follows the time or a single snap token.
                        for token in ids[len(ids) - prev_age:len(ids) - prev_age + 2]:
                            col = token - self.column
                            if 0 <= col < self.keys:
                                direction = int(here > before)
                                region += self._motion[direction, col] * (2.5 * (w * v) ** .5)
                                break
        if self.chords and ids[-1] == self.circle:
            scores[0, self.start:self.end] += self._attack
            if self.upcoming:
                nxt, bonus = self.upcoming[step]
                if bonus:
                    t = self.start + nxt
                    scores[0, t-2:t+3] += bonus
            value = self.chords[step][count - 1]
            if value:
                t = self.start + step
                scores[0, t:min(self.end, t + 2)] += value
        return scores

    def _gpu(self, tail, scores):
        """Same suffix lookup on device, without a per-token scalar read."""
        ids = tail.flip(0)
        shifts = (ids >= self.start) & (ids < self.end)
        age = shifts.long().argmax().view(1)
        step = (ids.gather(0, age) - self.start).clamp(0, self.end - self.start - 1)
        count = (shifts & ((ids - self.start - step).abs() <= 1)).sum().clamp(1, 3)
        valid = shifts.any()
        scores[:, self.hold] -= self._hold.gather(0, step) * (valid & (age < 6))
        if self.columns:
            add = self._columns.index_select(0, step) * (valid & (age <= 1) & (count == 1))
            if self.lead and ids.numel() >= 4:
                earlier = shifts & (self._tail[:ids.numel()] > age)
                prev_age = earlier.long().argmax().view(1)
                prev = (ids.gather(0, prev_age) - self.start).clamp(0, self.end - self.start - 1)
                delta = (step - prev) * self.step_ms
                single = (shifts & ((ids - self.start - prev).abs() <= 1)).sum() == 1
                col = ids.gather(0, (prev_age - 1).clamp_min(0)) - self.column
                alt = ids.gather(0, (prev_age - 2).clamp_min(0)) - self.column
                col = torch.where((col >= 0) & (col < self.keys), col, alt)
                here, w = self._lead.index_select(0, step).unbind(1)
                before, v = self._lead.index_select(0, prev).unbind(1)
                jump = (here - before).abs()
                tap = ids.gather(0, (age + 1).clamp_max(ids.numel() - 1)) == self.circle
                ok = (valid & (age <= 1) & (count == 1) & single & tap & earlier.any()
                      & (delta >= 60) & (delta <= 600) & (jump >= .75) & (jump <= 12)
                      & (col >= 0) & (col < self.keys))
                index = (here > before).long() * self.keys + col.clamp(0, self.keys - 1)
                motion = self._motion.view(-1, self.keys).index_select(0, index)
                add = add + motion * (ok * 2.5 * (w * v).sqrt()).to(scores.dtype)
            scores[:, self.column:self.column + self.keys] += add
        if self.chords:
            done = valid & (ids[0] == self.circle)
            values = self._chord.flatten().gather(0, step * 3 + count - 1) * done
            scores[0, self.start:self.end] += self._attack * done
            if self.upcoming:
                ticks = self.start + self._next.gather(0, step) + self._ticks
                bonus = self._bonus.gather(0, step) * done
                scores[0].scatter_add_(0, ticks, bonus.expand_as(ticks))
            scores[0].scatter_add_(0, step + self.start, values)
            nxt = step + self.start + 1
            scores[0].scatter_add_(0, nxt.clamp_max(self.end - 1), values * (nxt < self.end))
        return scores


def _tap_drafts(tokenizer, events, times, src, dst, duration, frame_ms, lo_ms, hi_ms, step_ms):
    """Re-encode completed taps on the target window's time axis, never their logits."""
    by_time = {}
    zero = tokenizer.encode(Event(EventType.TIME_SHIFT, 0))
    stop = tokenizer.event_end[EventType.TIME_SHIFT]
    tail = None
    for event, t in zip(events, times):
        if event.type == EventType.TIME_SHIFT:
            tail = None
            offset = t - src + dst - frame_ms
            if src - 25 <= t < src + duration - 25 and lo_ms <= offset < hi_ms:
                tick = zero + int(offset // step_ms)
                if zero <= tick < stop:
                    tail = []
        elif tail is not None:
            if event.type not in (EventType.SNAPPING, EventType.MANIA_COLUMN, EventType.HITSOUND,
                                   EventType.VOLUME, EventType.CIRCLE):
                tail = None
                continue
            tail.append(tokenizer.encode(event))
            if event.type == EventType.CIRCLE:
                by_time.setdefault(tick, []).append(tail)
                tail = None
    # One note and a possible follow-up cover the compact decoder's short draft.
    notes = [(tick, rank, row) for tick, group in by_time.items() for rank, row in enumerate(group)]
    drafts = {}
    for i, (tick, rank, row) in enumerate(notes):
        if i + 1 < len(notes):
            nxt, _, following = notes[i + 1]
            if 0 <= nxt - tick <= 40:
                row = [*row, nxt, *following]
        drafts[tick, rank] = row
    return drafts


def repeat_guide(tokenizer, spans, events, times, frame_ms, lo_ms, hi_ms, prompt_len, step_ms,
                 *, keys=0, melody=(), density=0., draft_taps=False):
    """A soft reference only from committed groups and confident audio attacks."""
    if EventType.HOLD_NOTE not in tokenizer.event_start:
        return None
    zero = tokenizer.encode(Event(EventType.TIME_SHIFT, 0)) - tokenizer.event_start[EventType.TIME_SHIFT]
    size = tokenizer.event_end[EventType.TIME_SHIFT] - tokenizer.event_start[EventType.TIME_SHIFT]
    holds = [0.] * size
    cutoff = None
    chords, attacks, columns, upcoming, lead = [], [], [], [], []
    drafts = {}

    def steps(offset):
        mid = int(offset // step_ms)
        for step in range(mid - 3, mid + 4):
            ms = (step + .5) * step_ms
            if lo_ms <= ms < hi_ms and 0 <= step + zero < size and abs(ms - offset) <= 30:
                yield step + zero, ms

    for span in spans:
        src, dst, length, confidence = (span.get(k, -1) for k in ("sourceMs", "targetMs", "durationMs", "confidence"))
        if (not all(isfinite(v) for v in (src, dst, length, confidence))
                or not (0 <= src < src + length <= dst and .7 <= confidence <= 1)
                or dst >= frame_ms + hi_ms or dst + length <= frame_ms + lo_ms
                or src + length > frame_ms + lo_ms):
            continue
        taps, long = Counter(), set()
        group = None
        for event, t in zip(events, times):
            if src - 25 <= t < src + length - 25 and event.type in (EventType.CIRCLE, EventType.HOLD_NOTE):
                # Adjacent raw time tokens can resolve to the same snapped
                # onset. Anchor to the first token to avoid chaining a roll.
                if group is None or abs(t - group) > 1.5 * step_ms:
                    group = t
                if event.type == EventType.CIRCLE:
                    taps[group] += 1
                else:
                    long.add(group)
        if len(taps) < 8:
            continue
        tap_run = len(long) <= len(taps) * .05
        if draft_taps and tap_run:
            drafts.update(_tap_drafts(tokenizer, events, times, src, dst, length, frame_ms,
                                      lo_ms, hi_ms, step_ms))
        # A prior is a braking reference, not a hard note quota. Only temper
        # the extra chord mass when the source is already unusually dense.
        if 0 < density < 50 and keys in (4, 5, 6, 8):
            scale = max(.35, min(1., 1.35 * density * length / (1000 * sum(taps.values()))))
            chords = chords or [(0., 0., 0.)] * size
            attacks = attacks or [0.] * size
        else:
            scale = 0.
        refs = sorted(taps.keys() - long)
        # A melody over a fast rolling accompaniment can return as half-time
        # chords. Prefer the next nearby attack for short, regular tap runs.
        tight = sum(40 <= b - a <= 85 for a, b in zip(refs, refs[1:]))
        rolling = keys > 4 and tap_run and tight >= max(6, len(refs) * .12)
        for i, t in enumerate(refs):
            offset = t - src + dst - frame_ms
            for idx, ms in steps(offset):
                if not dst <= frame_ms + ms < dst + length:
                    continue
                if tap_run:
                    holds[idx] = 2.5
                    if span.get("silentTail") == 1:
                        cutoff = dst + length
                if scale:
                    target = min(3, taps[t])
                    chords[idx] = tuple(2.6 * scale if n < target else -1.45 for n in (1, 2, 3))
                    attacks[idx] = 1.1 * scale
                    # Preserve short syncopations as well as the chord
                    # size. Only follow the next nearby attack in the
                    # verified fragment, never across a held note.
                    if (keys == 4 or rolling) and i + 1 < len(refs):
                        delay = refs[i + 1] - t
                        ahead = offset + delay
                        nxt = int(ahead // step_ms) + zero
                        if ((45 if rolling else 65) <= delay <= 400 and 2 <= nxt < size - 2
                                and lo_ms + 20 <= ahead < hi_ms - 20
                                and not any(t < h <= refs[i + 1] for h in long)):
                            upcoming = upcoming or [(2, 0.)] * size
                            upcoming[idx] = (nxt, (3.5 if rolling else 2.65) * scale)

    if keys in (4, 5, 6, 8) and EventType.MANIA_COLUMN in tokenizer.event_start:
        distance = {}
        for point in melody:
            t, register, weight = point[:3]
            if not (frame_ms + lo_ms - 45 <= t < frame_ms + hi_ms + 45
                    and 0 <= register <= 1 and 0 < weight <= 1):
                continue
            offset = t - frame_ms
            mid = int(offset // step_ms)
            for n in range(mid - 5, mid + 6):
                idx, ms = n + zero, (n + .5) * step_ms
                delta = abs(ms - offset)
                if not (lo_ms <= ms < hi_ms and 0 <= idx < size and delta <= 45
                        and delta < distance.get(idx, 46)):
                    continue
                distance[idx] = delta
                if not columns:
                    columns = [(0.,) * keys] * size
                columns[idx] = tuple(.65 * weight * (.4 - abs(lane / (keys - 1) - register))
                                     for lane in range(keys))
                if len(point) >= 4 and 20 <= point[3] <= 110:
                    lead = lead or [(0., 0.)] * size
                    lead[idx] = (point[3], weight)
                elif lead:
                    lead[idx] = (0., 0.)
    if columns or chords or any(holds):
        prior = _ManiaPrior(tokenizer, prompt_len, holds, cutoff, columns, chords, attacks, upcoming, lead, step_ms)
        prior.drafts = drafts
        return prior
    return None


def without_tail_starts(events, cutoff):
    """Drop whole tap/hold head groups in the verified tail. Keep releases."""
    from ..dataset.data_utils import get_groups

    groups, indices = get_groups(events, types_first=False)
    # Use the same 25 ms downbeat tolerance as the reference lookup. The
    # unsnapped timestamp may be earlier than the final beat-grid position.
    skip = {i for group, ids in zip(groups, indices)
            if group.event_type in (EventType.CIRCLE, EventType.HOLD_NOTE)
            and group.time >= cutoff - 25 for i in ids}
    return [e for i, e in enumerate(events) if i not in skip]
