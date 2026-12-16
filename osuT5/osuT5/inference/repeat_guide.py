"""Optional mania guidance using *completed* phrases from the same decode."""

from math import isfinite

import torch

from ..event import Event, EventType


class _TapPrior:
    """Only penalize starting a hold at a matched tap. Never mask a token."""

    def __init__(self, tokenizer, prompt_len, bias, cutoff):
        self.cutoff = cutoff
        self.prompt_len = prompt_len
        self.hold = tokenizer.event_start[EventType.HOLD_NOTE]
        self.start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.bias = bias

    def __call__(self, input_ids, scores):
        # v32 puts the event type last. Look only inside the newly decoded
        # group (time, optional snap, column, optional hitsound + volume).
        tail = input_ids[0, max(self.prompt_len, input_ids.shape[1] - 6):]
        if tail.numel() == 0:
            return scores
        if tail.device.type == "cpu":
            for token in reversed(tail.tolist()):
                if self.start <= token < self.end:
                    penalty = self.bias[token - self.start]
                    if penalty:
                        scores[0, self.hold] -= penalty
                    break
        else:
            # Keep the lookup on device without synchronizing per token.
            if not isinstance(self.bias, torch.Tensor):
                self.bias = torch.tensor(self.bias, device=scores.device, dtype=scores.dtype)
            shifts = (tail >= self.start) & (tail < self.end)
            last = shifts.flip(0).long().argmax()
            idx = (tail.flip(0).gather(0, last.view(1)) - self.start).clamp(0, self.end - self.start - 1)
            scores[:, self.hold] -= self.bias.gather(0, idx) * shifts.any()
        return scores


def repeat_guide(tokenizer, spans, events, times, frame_ms, lo_ms, hi_ms, prompt_len, step_ms):
    """Use a local prior only when the reference is a sustained run of taps."""
    if EventType.HOLD_NOTE not in tokenizer.event_start:
        return None
    zero = tokenizer.encode(Event(EventType.TIME_SHIFT, 0)) - tokenizer.event_start[EventType.TIME_SHIFT]
    size = tokenizer.event_end[EventType.TIME_SHIFT] - tokenizer.event_start[EventType.TIME_SHIFT]
    bias = [0.] * size
    cutoff = None
    for span in spans:
        src, dst, length, confidence = (span.get(k, -1) for k in ("sourceMs", "targetMs", "durationMs", "confidence"))
        if (not all(isfinite(v) for v in (src, dst, length, confidence))
                or not (0 <= src < src + length <= dst and 0.7 <= confidence <= 1)
                or dst >= frame_ms + hi_ms or dst + length <= frame_ms + lo_ms
                or src + length > frame_ms + lo_ms):
            continue
        # Include the beat on the boundary even if quantization put it a
        # few milliseconds early. Reject sparse or hold-heavy references.
        taps, holds = set(), set()
        for event, t in zip(events, times):
            if src - 25 <= t < src + length - 25:
                if event.type == EventType.CIRCLE:
                    taps.add(t)
                elif event.type == EventType.HOLD_NOTE:
                    holds.add(t)
        if len(taps) < 8 or len(holds) > len(taps) * 0.05:
            continue
        for t in taps - holds:
            offset = t - src + dst - frame_ms
            mid = int(offset // step_ms)
            for step in range(mid - 3, mid + 4):
                ms = (step + 0.5) * step_ms
                if (lo_ms <= ms < hi_ms and 0 <= step + zero < size
                        and dst <= frame_ms + ms < dst + length and abs(ms - offset) <= 30):
                    bias[zero + step] = 2.5
                    if span.get("silentTail") == 1:
                        cutoff = dst + length
    return _TapPrior(tokenizer, prompt_len, bias, cutoff) if any(bias) else None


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
