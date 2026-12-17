"""Single-stream CPU decode for the GRG mania VarWhisper checkpoints.

Verify a short continuation of earlier token groups with one causal forward.
Only the model's own samples are committed. A wrong guess stops verification
and the next block overwrites every unverified cache entry it can attend to.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from transformers import TopKLogitsWarper, TopPLogitsWarper

from ..event import ContextType, Event, EventType
from .server import _build_generation_stats, build_logits_processors, get_eos_token_id


class HistoryDraft:
    """Predict a suffix by finding a recent match in the accepted prompt."""

    def __init__(self, tokenizer, prompt, drafts=None):
        self.drafts = drafts
        self.references = 0
        self.start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.boundaries = {tokenizer.sos_id, *tokenizer.context_sos.values()}
        # The input timing context covers the current audio window. A copied
        # suffix often gets a note's snap wrong by moving it between beat
        # subdivisions. Only change the *guess*, never any model score.
        self.snap = {}
        self.grid = {}
        self.residual = {}
        if EventType.SNAPPING in tokenizer.event_start:
            types = {tokenizer.event_start.get(kind) for kind in
                     (EventType.BEAT, EventType.MEASURE, EventType.TIMING_POINT)}
            beats = [t for t, kind in zip(prompt, prompt[1:]) if self.start <= t < self.end and kind in types]
            self.snap_start = tokenizer.event_start[EventType.SNAPPING]
            self.snap_end = tokenizer.event_end[EventType.SNAPPING]
            values = [tokenizer.encode(Event(EventType.SNAPPING, n)) for n in (1, 4, 2, 4, 1)]
            for a, b in zip(beats, beats[1:]):
                if 20 <= b - a <= 90:
                    for i, token in enumerate(values):
                        position = a + i * (b - a) / 4
                        t = round(position)
                        for x in range(t - 2, t + 3):
                            self.snap[x] = token
                        for x in range(t - 3, t + 4):
                            self.grid[x] = position
        self.history = []
        self.times = []
        self.indices = {}
        self.tail = ()
        for token in prompt:
            self.add(token)

    def add(self, token):
        if token in self.boundaries:
            self.history.clear()
            self.times.clear()
            self.indices.clear()
            self.residual.clear()
            self.tail = ()
            return
        last = self.times[-1] if self.times else None
        is_time = self.start <= token < self.end
        # Beat boundaries are quantized at 10 ms. Learn how the model
        # rounded a fractional tick on this passage. Chord tones tend to
        # trail their lead, so keep their rounding independent.
        if is_time and token in self.grid and last in self.grid:
            grid = self.grid[token]
            self.residual[token - last <= 2, grid % 1] = token - int(grid)
        key = (-1 if last is None else -(1 + max(0, token - last))) if is_time else token
        if self.tail:
            for n in range(1, len(self.tail) + 1):
                self.indices[self.tail[-n:]] = len(self.history)
        self.history.append(token)
        self.times.append(token if is_time else last)
        self.tail = (*self.tail[-7:], key)

    def guess(self, limit):
        local = self._local(limit)
        if not self.drafts or limit <= 0 or not self.times or self.times[-1] is None:
            return local
        # A second occurrence can change chord size. Use only the matching
        # ordinal in the same attack, within one 10 ms rounding step.
        tick = self.times[-1]
        i = len(self.history) - 1
        while i >= 0 and not self.start <= self.history[i] < self.end:
            i -= 1
        used = len(self.history) - i - 1
        if i < 0 or used > 5:
            return local
        rank = sum(abs(t - tick) <= 1 for t in self.history[max(0, i - 24):i]
                   if self.start <= t < self.end)
        for ref in (tick, tick - 1, tick + 1):
            row = self.drafts.get((ref, rank))
            if row and used < len(row):
                self.references += 1
                proposed = row[used:used + limit]
                if self.snap and self.snap_start <= proposed[0] < self.snap_end and local:
                    proposed[0] = local[0]
                for j in range(min(len(local), len(proposed))):
                    if (self.start <= proposed[j] < self.end and self.start <= local[j] < self.end
                            and abs(proposed[j] - local[j]) <= 1):
                        proposed[j] = local[j]
                return proposed
        return local

    def _local(self, limit):
        if limit <= 0 or not self.history:
            return []
        last = self.times[-1]
        for n in range(len(self.tail), 0, -1):
            j = self.indices.get(self.tail[-n:])
            if j is None:
                continue
            proposed = []
            offset = (last or 0) - (self.times[j - 1] or 0)
            for token in self.history[j:j + limit]:
                if self.start <= token < self.end:
                    token += offset
                    if token != last and token in self.grid and last in self.grid:
                        grid = self.grid[token]
                        delta = self.residual.get((token - last <= 2, grid % 1))
                        token = max(last, round(grid) if delta is None else int(grid) + delta)
                    if not self.start <= token < self.end:
                        break
                    last = token
                elif self.snap and self.snap_start <= token < self.snap_end:
                    token = self.snap.get(last, token)
                proposed.append(token)
            return proposed
        if self.history[-1] in self.snap:
            return [self.snap[self.history[-1]]]
        return []


class TimingDraft(HistoryDraft):
    """Propose a regular beat continuation. The TIMING model still checks every token."""

    def __init__(self, tokenizer, prompt):
        super().__init__(tokenizer, prompt)
        self.types = tuple(tokenizer.event_start.get(kind) for kind in
                           (EventType.BEAT, EventType.MEASURE, EventType.TIMING_POINT))

    def guess(self, limit):
        if limit <= 0 or not self.history:
            return []
        beat, measure, change = self.types
        seq = self.history
        partial = self.start <= seq[-1] < self.end
        if beat is None or measure is None or (not partial and seq[-1] not in self.types):
            return self._local(limit)

        # Only read the accepted tail. A BPM change or an irregular beat gap
        # falls back to the suffix matcher. No analysis grid is assumed here.
        ticks, bars = [], []
        for i in range(len(seq) - 1 - int(partial), 0, -2):
            if seq[i] not in self.types or not self.start <= seq[i - 1] < self.end:
                break
            if seq[i] != beat:
                bars.append(len(ticks))
            ticks.append(seq[i - 1])
            if seq[i] == change or len(ticks) >= 24:
                break
        if not ticks:
            return self._local(limit)
        period = bars[1] - bars[0] if len(bars) > 1 else 4

        def kind(step):
            return measure if bars and 2 <= period <= 8 and (bars[0] + step) % period == 0 else beat

        proposed = [kind(1)] if partial else []
        if partial:
            ticks.insert(0, seq[-1])
        n = len(ticks)
        if n < 2:
            return proposed
        gaps = [a - b for a, b in zip(ticks, ticks[1:])]
        if min(gaps) < 12 or max(gaps) > 128 or max(gaps) - min(gaps) > 5:
            return self._local(limit)

        # Fit a line to quantized 10 ms ticks instead of repeating one rounded interval.
        center = (n - 1) / 2
        slope = sum((center - i) * t for i, t in enumerate(ticks)) * 12 / (n * (n * n - 1))
        origin = sum(ticks) / n + center * slope
        step = 1
        while len(proposed) < limit:
            tick = round(origin + slope * step)
            if not self.start <= tick < self.end:
                break
            proposed.extend((tick, kind(step + int(partial))))
            step += 1
        return proposed[:limit]


class _Workspace:
    """One sequential song pass owns this storage. Each window refills its prefix."""

    def __init__(self, model, capacity, width):
        self.model = model
        self.capacity = capacity
        self.width = width
        layers = model.transformer.model.decoder.layers
        attn = layers[0].self_attn
        emb = model.decoder_embedder.weight
        self.ids = torch.empty(1, capacity, dtype=torch.long)
        self.kv = emb.new_empty(len(layers), 2, 1, attn.num_heads, capacity, attn.head_dim)
        positions = torch.arange(capacity)[None, :]
        self.rot = [v[:, None] for v in attn.rotary_emb(emb, position_ids=positions)]
        # Sliding view of an additive causal mask. No quadratic allocation,
        # and no per-layer conversion from a freshly allocated boolean mask.
        rows = min(capacity, 16, width + 1)
        self.mask = emb.new_full((rows, capacity + rows - 1), -torch.inf).triu_(capacity)

    def causal(self, pos, n):
        if not pos or n == 1:
            return None
        if n > self.mask.size(0):
            return torch.ones(n, pos + n, dtype=torch.bool).tril_(pos)
        start = self.capacity - 1 - pos
        return self.mask[:n, start:start + pos + n]


class CPUBlock:
    """Forward a prompt or a short continuation using the loaded model's weights."""

    def __init__(self, model, enc, max_len, workspace=None):
        base = model.transformer
        dec = base.model.decoder
        self.emb = model.decoder_embedder.weight
        self.d = self.emb.shape[-1]
        attn = dec.layers[0].self_attn
        self.h = attn.num_heads
        self.q = attn.head_dim
        self.workspace = workspace if workspace is not None else _Workspace(model, max_len, 5)
        self.rot = self.workspace.rot
        self.norm = dec.layer_norm.weight
        self.proj = base.proj_out
        self.blocks = []
        kv = self.workspace.kv
        for i, layer in enumerate(dec.layers):
            a, c = layer.self_attn, layer.cross_attn
            ek, ev = c.Wkv(enc).view(1, -1, 2, self.h, self.q).transpose(1, 3).unbind(2)
            self.blocks.append((layer.self_attn_layer_norm.weight, a.Wqkv, a.Wo,
                                layer.cross_attn_layer_norm.weight, c.Wq, c.Wo,
                                layer.final_layer_norm.weight, layer.fc1, layer.fc2,
                                ek.contiguous(), ev.contiguous(), *kv[i].unbind(0)))

    def forward(self, ids, pos, last=False):
        n = ids.size(1)
        end = pos + n
        width = self.d
        x = F.embedding(ids, self.emb)
        cos, sin = [v[:, :, pos:end, :] for v in self.rot]
        mask = self.workspace.causal(pos, n)
        for ns, qkv, so, nc, cq, co, nf, fc1, fc2, ek, ev, sk, sv in self.blocks:
            q, k, v = qkv(F.rms_norm(x, (width,), ns)).view(1, n, 3, self.h, self.q).transpose(1, 3).unbind(2)
            a, b = q.chunk(2, -1)
            q = q * cos + torch.cat((-b, a), dim=-1) * sin
            a, b = k.chunk(2, -1)
            k = k * cos + torch.cat((-b, a), dim=-1) * sin
            sk[:, :, pos:end, :] = k
            sv[:, :, pos:end, :] = v
            y = F.scaled_dot_product_attention(q, sk[:, :, :end], sv[:, :, :end],
                                               attn_mask=mask, is_causal=(n > 1 and pos == 0))
            x = x + so(y.transpose(1, 2).reshape(1, n, width))
            q = cq(F.rms_norm(x, (width,), nc)).view(1, n, self.h, self.q).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, ek, ev)
            x = x + co(y.transpose(1, 2).reshape(1, n, width))
            x = x + fc2(F.gelu(fc1(F.rms_norm(x, (width,), nf))))
        if last:
            x = x[:, -1:]
        return self.proj(F.rms_norm(x, (width,), self.norm))[0]


def supports(model, kwargs, opts):
    """Restrict the compact path to the exact inference layout it implements."""
    enc = kwargs.get("encoder_outputs")
    prompt = kwargs.get("decoder_input_ids")
    mask = kwargs.get("decoder_attention_mask")
    if (not isinstance(enc, torch.Tensor) or enc.ndim != 3 or enc.shape[0] != 1 or enc.dtype != torch.float32
            or enc.device.type != "cpu" or model.device.type != "cpu" or model.training
            or opts.get("precision", "fp32") != "fp32" or model.dtype != torch.float32
            or not getattr(model, "embed_decoder_input", False)
            or opts.get("num_beams", 1) != 1 or opts.get("cfg_scale", 1) != 1
            or kwargs.get("negative_prompt") is not None or prompt is None or prompt.ndim != 2
            or prompt.device.type != "cpu" or prompt.shape[0] != 1 or mask is None or not mask.all().item()
            or not 0 < prompt.shape[1] < opts["max_length"]):
        return False
    decoder = getattr(getattr(model.transformer, "model", None), "decoder", None)
    if type(decoder).__name__ != "VarWhisperDecoder":
        return False
    cfg = decoder.config
    return (cfg.activation_function == "gelu" and cfg._attn_implementation == "sdpa"
            and cfg.global_attn_every_n_layers == 1 and not torch.is_autocast_enabled("cpu")
            and decoder.layers[0].self_attn.rotary_emb.rope_type == "default"
            and opts["max_length"] <= cfg.max_target_positions)


@torch.inference_mode()
def generate_cpu(model, tokenizer, kwargs, opts, width=5, *, scratch=None):
    started = time.perf_counter()
    cap = opts["max_length"]
    sample = opts["do_sample"]
    lookback, lookahead = opts.get("lookback_time", 0), opts.get("lookahead_time", 0)
    ctx = opts.get("context_type")
    eos = set(get_eos_token_id(tokenizer, lookback, lookahead, ContextType(ctx) if ctx else None))
    rules = build_logits_processors(
        tokenizer, 1., opts["timeshift_bias"], opts["types_first"], opts["temperature"],
        opts["timing_temperature"], opts["mania_column_temperature"], opts["taiko_hit_temperature"],
        lookback, model.device)
    if opts.get("repeat_guide") is not None:
        rules.append(opts["repeat_guide"])
    if sample and opts["top_k"] > 0:
        rules.append(TopKLogitsWarper(opts["top_k"]))
    if sample and opts["top_p"] < 1:
        rules.append(TopPLogitsWarper(opts["top_p"]))
    prompt = kwargs["decoder_input_ids"]
    if ctx and ContextType(ctx) == ContextType.TIMING:
        draft = TimingDraft(tokenizer, prompt[0].tolist())
    else:
        draft = HistoryDraft(tokenizer, prompt[0].tolist(), getattr(opts.get("repeat_guide"), "drafts", None))
    work = scratch.get("work") if scratch is not None else None
    if work is None or work.model is not model or work.capacity != cap or work.width != width:
        work = _Workspace(model, cap, width)
        if scratch is not None:
            scratch["work"] = work
    cpu = CPUBlock(model, kwargs["encoder_outputs"], cap, work)
    length = prompt.shape[1]
    buf = work.ids
    host = buf.numpy()[0]
    buf[:, :length] = prompt
    logits = cpu.forward(prompt, 0, last=True)
    guessed = []
    calls = 1
    done = False
    while length < cap:
        for i in range(len(guessed) + 1):
            history = buf[:, :length]
            scores = logits[i:i+1]
            for rule in rules:
                scores = rule(history, scores)
            token = (torch.multinomial(F.softmax(scores, dim=-1), 1) if sample else scores.argmax(-1)).item()
            host[length] = token
            length += 1
            if token in eos or length == cap:
                done = True
                break
            draft.add(token)
            if i == len(guessed) or token != guessed[i]:
                break
        if done:
            break
        guessed = draft.guess(min(width, cap - length - 1))
        if guessed:
            host[length:length+len(guessed)] = guessed
        logits = cpu.forward(buf[:, length-1:length+len(guessed)], length-1)
        calls += 1
    result = buf[:, :length].clone()
    stats = _build_generation_stats(result, kwargs, tokenizer.pad_id, time.perf_counter() - started)
    stats["block_calls"] = calls
    stats["repeat_drafts"] = draft.references
    return result, stats
