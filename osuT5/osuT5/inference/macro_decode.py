"""Opt-in lockstep decoding of independent, overlapping mania segments."""
import math

import torch

from ..dataset.data_utils import update_event_times
from ..event import Event, EventType
from .repeat_guide import repeat_guide


def split_windows(frames, times, rows, lookback, sample_rate, sections=()):
    """Find quiet cuts close to equal work, preferring supplied section starts.

    Each cut is at a window's first *committed* timestamp, not the start of
    its overlapping audio. Times and optional section boundaries are in ms.
    """
    count = len(times)
    if not 2 <= rows <= 4 or count < rows * 2:
        raise ValueError("Expected at least two windows per segment and 2-4 segments")
    cuts = [0]
    center = round(lookback * sample_rate / 1000)
    radius = max(1, sample_rate // 5)
    spread = max(1, min(5, count // (4 * rows)))
    for r in range(1, rows):
        target = round(count * r / rows)

        def cost(i):
            audio = frames[i, max(center - radius, 0):center + radius]
            rms = audio.float().square().mean().sqrt().item() if audio.numel() else 0.
            stamp = times[i] + lookback
            distance = min((abs(stamp - t) for t in sections), default=math.inf)
            return rms + .015 * abs(i - target) - (.12 if distance <= 800 else 0)

        left = max(cuts[-1] + 1, target - spread)
        right = min(count - (rows - r), target + spread)
        cuts.append(min(range(left, right + 1), key=cost))
    return cuts + [count]


def join_segments(streams, boundaries):
    """Join on whole time-first groups. Never link a hold to another stream.

    A segment starts with a full window to seed the lookback. Discard those
    warm-up events, including any releases from the discarded prefix. Turn
    an unmatched hold at a cut into a tap so it cannot stick across a seam.
    """
    merged = []
    repairs = 0
    for index, stream in enumerate(streams):
        lo = boundaries[index - 1] if index else -math.inf
        hi = boundaries[index] if index < len(boundaries) else math.inf
        active = {}
        group = []
        column = None
        for event, stamp in zip(stream["events"], stream["event_times"]):
            if not lo <= stamp < hi:
                continue
            group.append(event)
            if event.type == EventType.MANIA_COLUMN:
                column = event.value
            if event.type not in (EventType.CIRCLE, EventType.HOLD_NOTE, EventType.HOLD_NOTE_END):
                continue
            if event.type == EventType.HOLD_NOTE_END:
                if active.pop(column, None) is None:
                    group.clear()
                    column = None
                    repairs += 1
                    continue
            elif event.type == EventType.HOLD_NOTE:
                active[column] = len(merged) + len(group) - 1
            merged.extend(group)
            group.clear()
            column = None
        if index < len(boundaries):
            for pos in active.values():
                merged[pos] = Event(EventType.CIRCLE, merged[pos].value)
                repairs += 1
    return merged, repairs


def generate_segments(proc, rows, frames, times, hidden, in_context, contexts, model_kwargs,
                      required, repeat_spans, guide_keys):
    """Keep all segment outputs private until every row has completed."""
    times = times.tolist()
    ends = split_windows(frames, times, rows, proc.lookback_time, proc.sample_rate,
                         getattr(proc.args, "grg_section_ms", ()))
    boundaries = [times[i] + proc.lookback_time for i in ends[1:-1]]
    streams = [dict(contexts[-1], events=[], event_times=[]) for _ in range(rows)]
    lengths = [b - a for a, b in zip(ends, ends[1:])]
    totals = {"elapsed_seconds": 0., "generated_tokens": 0}
    for step in range(max(lengths)):
        active = [r for r in range(rows) if step < lengths[r]]
        indices = [ends[r] + step for r in active]
        back = proc.lookback_time if step else 0
        ahead = [proc.lookahead_time if i < len(times) - 1 else 0 for i in indices]
        prompts = []
        for r, i in zip(active, indices):
            prompt, _ = proc.get_prompts(
                proc.prepare_context_sequences(in_context, times[i], False, required),
                proc.prepare_context_sequences([*contexts[:-1], streams[r]], times[i], True, required),
            )
            prompts.append(prompt)
        padded, width = proc.pad_prompts(prompts)
        ids = torch.cat(padded, dim=0)
        guides = []
        for r, i, lookahead in zip(active, indices, ahead):
            guide = None
            if guide_keys:
                # A source in a concurrent segment is usable only after its
                # complete reference interval has been committed.
                spans = []
                events, stamps = [], []
                for span in repeat_spans:
                    src = span.get("sourceMs", -1)
                    end = src + span.get("durationMs", 0)
                    target = span.get("targetMs", -1)
                    if (target + span.get("durationMs", 0) <= times[i] + back
                            or target >= times[i] + proc.miliseconds_per_sequence):
                        continue
                    owner = sum(src >= edge for edge in boundaries)
                    last = ends[owner] + min(step, lengths[owner]) - 1
                    committed = times[last] + proc.lookahead_max_time if step else 0
                    if owner <= r and end <= committed and (owner == rows - 1 or end <= boundaries[owner]):
                        spans.append(span)
                if spans:
                    for owner in {sum(s["sourceMs"] >= edge for edge in boundaries) for s in spans}:
                        events.extend(streams[owner]["events"])
                        stamps.extend(streams[owner]["event_times"])
                guide = repeat_guide(proc.tokenizer, spans, events, stamps, times[i], back,
                                     proc.miliseconds_per_sequence - lookahead, width, 10,
                                     keys=guide_keys, melody=proc.melody, density=proc.density)
                if guide is not None and guide.cutoff is not None:
                    streams[r]["repeat_cutoff"] = guide.cutoff
            guides.append(guide)
        options = (dict(row_guides=guides, row_lookahead=ahead) if len(active) > 1 else
                   dict(repeat_guide=guides[0], lookahead_time=ahead[0]))
        result, stats = proc.model_generate(
            model_kwargs | dict(encoder_outputs=hidden[indices], decoder_input_ids=ids,
                                decoder_attention_mask=ids.ne(proc.tokenizer.pad_id)),
            lookback_time=back, context_type=contexts[-1]["context_type"].value, **options,
        )
        for key in totals:
            totals[key] += stats[key]
        for batch_row, (r, i, lookahead) in enumerate(zip(active, indices, ahead)):
            length = stats.get("row_lengths", [result.shape[1] - width] * len(active))[batch_row]
            proc.add_predicted_tokens_to_context(
                streams[r], result[batch_row, width:width + length], times[i], step > 0, bool(lookahead),
            )

    merged, repairs = join_segments(streams, boundaries)
    context = contexts[-1]
    context["events"], context["event_times"] = merged, []
    update_event_times(merged, context["event_times"], types_first=False)
    if "repeat_cutoff" in streams[-1]:
        context["repeat_cutoff"] = streams[-1]["repeat_cutoff"]
    proc._record_generation_stats(totals)
    proc.grg_stats.update(macro_batch=rows, macro_boundaries_ms=boundaries, macro_repairs=repairs,
                          macro_windows=lengths, macro_tokens=totals["generated_tokens"])
