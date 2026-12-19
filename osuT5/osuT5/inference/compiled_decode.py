"""Custom decode loop for osuT5 using direct CUDA graph capture.

model.generate() rebuilds tensors and runs host-syncing logits processors every
step, which leaves this small decoder GPU-underutilised. This module replaces it
with a tight loop:
  1. prefill  — eager, processes the prompt, fills the StaticCache
  2. decode   — the single-token forward is captured into a CUDA graph and
                replayed per token. prepare_inputs runs on CPU between replays
                (cheap), logits processors + top-p sampling run in Python.

The decode graph is shape-static (batch, 1 token) and is captured ONCE then
reused across all windows. The encoder hidden state is a static buffer rewritten
per window; the StaticCache is reset (not reallocated) per window.

Output is quality-equivalent (not bit-identical) to HF generate: the sampling RNG
draw order differs, and the batched encoder precompute perturbs the encoder
hidden states at the last bit, so sampled tokens can diverge. Greedy decoding
matches HF token-for-token.
"""
import os
import time
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutput
from transformers import LogitsProcessorList

from .cache_utils import get_cache
from .server import get_eos_token_id, _build_generation_stats, build_logits_processors, model_generate
from ..event import ContextType, EventType
from .logit_processors import MonotonicTimeShiftLogitsProcessor


class CaptureError(RuntimeError):
    """CUDA graph capture failed (unsupported GPU/backend or model architecture)."""


class NonFiniteLogits(RuntimeError):
    """A window's sampling distribution held NaN (non-finite or fully masked logits),
    which torch.multinomial refuses. Raised once the window ends; a fp16 caller can
    make the request again in fp32."""


# Opt-in stage timings (GRG_PROFILE=1). Every lap synchronizes the device
# first, so a profiled decode runs slower than an ordinary one; compare the
# shares, not the totals. The worker resets and reads this per request.
PROFILE = {}


def profile_reset():
    PROFILE.clear()


class _Laps:
    """Accumulate device-synchronized section times into PROFILE."""

    def __init__(self, device):
        self.on = os.environ.get("GRG_PROFILE") == "1" and device.type == "cuda"
        self.last = 0.

    def start(self):
        if self.on:
            torch.cuda.synchronize()
            self.last = time.perf_counter()

    def lap(self, name):
        if self.on:
            torch.cuda.synchronize()
            now = time.perf_counter()
            PROFILE[name] = PROFILE.get(name, 0.) + now - self.last
            self.last = now

    def count(self, name, n=1):
        if self.on:
            PROFILE[name] = PROFILE.get(name, 0) + n


def neutralize_dynamic_rope(model) -> int:
    """Make dynamic-RoPE decoders (e.g. Mapperatorinator-v30) CUDA-graph capturable.

    Dynamic RoPE runs `_dynamic_frequency_update` inside the forward, which does a
    data-dependent branch (`if seq_len > max_seq_len_cached`) and a buffer mutation.
    Both a device->host sync and in-capture state mutation are illegal during graph
    capture. But the branch only fires when the sequence grows past the rotary
    embedding's cached length, and that cache is sized to `max_target_positions`
    (see RoPEWhisperDecoder), which also caps generation length. So during decode
    the branch is *always* False: inv_freq is never recomputed and the update is a
    pure no-op whose only runtime effect is the illegal sync.

    Flipping rope_type to a static value skips that branch with bit-identical
    frequencies (inv_freq is untouched). Returns the number of modules neutralized.
    Only safe while the cache covers the whole decode range, so we require
    max_seq_len_cached >= max_target_positions before flipping.
    """
    max_target = getattr(getattr(model, "config", None), "max_target_positions", None)
    count = 0
    for module in model.modules():
        rope_type = getattr(module, "rope_type", None)
        if not (isinstance(rope_type, str) and "dynamic" in rope_type):
            continue
        cached = getattr(module, "max_seq_len_cached", None)
        if max_target is not None and cached is not None and cached < max_target:
            continue  # cache doesn't cover the decode range; leave dynamic behaviour
        module.rope_type = "default"
        count += 1
    return count


class _HostMonotonicMask:
    """Keep the last timestamp since SOS in each CPU token stream."""

    def __init__(self, tokenizer):
        self.start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.sos = {tokenizer.sos_id, *getattr(tokenizer, "context_sos", {}).values()}

    def init_from_prompt(self, ids):
        self.limits = [self.start] * len(ids)
        for row, prompt in enumerate(ids.tolist()):
            for token in reversed(prompt):
                if token in self.sos:
                    break
                if self.start <= token < self.end:
                    self.limits[row] = token
                    break

    def apply(self, scores):
        for row, limit in enumerate(self.limits):
            if limit > self.start:
                scores[row, self.start:limit] = -torch.inf
        return scores

    def update(self, tokens):
        for row, token in enumerate(tokens):
            if token in self.sos:
                self.limits[row] = self.start
            elif self.start <= token < self.end:
                self.limits[row] = token


class _IncrementalMonotonicMask:
    """O(1)-per-step replacement for MonotonicTimeShiftLogitsProcessor.

    The stock processor re-scans the whole growing sequence every token (O(T^2)
    per window) to find the last TIME_SHIFT and whether it came after the last
    SOS. We track that as running per-row state instead: the mask forbids any
    time-shift token strictly smaller than the last emitted one (time can't go
    backwards), active only while a time-shift is the most recent structural
    event. Produces bit-identical masks to the stock processor (greedy-verified).
    """

    def __init__(self, tokenizer, device):
        self.ts_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.ts_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.sos_ids = torch.tensor(
            [tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values()),
            dtype=torch.long, device=device)
        self.ts_vocab = torch.arange(self.ts_start, self.ts_end, device=device)
        self.last_ts_value = None  # (batch,) long
        self.active = None         # (batch,) bool

    def init_from_prompt(self, input_ids):
        device = input_ids.device
        b, L = input_ids.shape
        is_ts = (input_ids >= self.ts_start) & (input_ids < self.ts_end)
        is_sos = torch.isin(input_ids, self.sos_ids)
        idx = torch.arange(L, device=device).expand(b, -1)
        last_ts_idx = torch.max(torch.where(is_ts, idx, -1), dim=1).values
        last_sos_idx = torch.max(torch.where(is_sos, idx, -1), dim=1).values
        rows = torch.arange(b, device=device)
        self.last_ts_value = torch.where(
            last_ts_idx != -1,
            input_ids[rows, last_ts_idx.clamp(min=0)] - self.ts_start,
            torch.zeros(b, dtype=torch.long, device=device))
        self.active = (last_ts_idx != -1) & (last_ts_idx > last_sos_idx)
        return self

    def apply(self, scores):
        # Forbid time-shift *tokens* below the last emitted one, for active rows.
        # ts_vocab holds token ids, so the threshold is ts_start + last value (the
        # id of the last time-shift), matching the stock processor exactly.
        thresh = (self.ts_start + self.last_ts_value).unsqueeze(1)
        invalid = (self.ts_vocab.unsqueeze(0) < thresh) & self.active.unsqueeze(1)
        scores[:, self.ts_start:self.ts_end].masked_fill_(invalid, -float('inf'))
        return scores

    def update(self, tok):
        t = tok.reshape(-1)
        is_ts = (t >= self.ts_start) & (t < self.ts_end)
        is_sos = torch.isin(t, self.sos_ids)
        self.last_ts_value = torch.where(is_ts, t - self.ts_start, self.last_ts_value)
        self.active = torch.where(is_ts, torch.ones_like(self.active),
                                  torch.where(is_sos, torch.zeros_like(self.active), self.active))


class CUDAGraphDecoder:
    """Captures a fixed-shape single-token decode step into a CUDA graph.

    All inputs are static buffers; callers write new values then replay.
    The encoder hidden state and cache are also static (rewritten/reset externally).
    Captured once, reused across windows.
    """

    def __init__(self, model, batch_size, enc_shape, dtype):
        self.model = model
        self.batch_size = batch_size
        device = model.device
        self.vocab = model.config.vocab_size

        # Static input buffers
        self.static_token = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.static_cache_pos = torch.zeros((1,), dtype=torch.long, device=device)
        # encoder hidden state as a static buffer (rewritten per window)
        self.static_enc_hidden = torch.zeros(enc_shape, dtype=dtype, device=device)
        # static output
        self.static_logits = torch.zeros((batch_size, self.vocab),
                                         dtype=torch.float32, device=device)
        self._graph = None
        self._cache = None  # set at capture; reused (reset) across windows

    def capture(self, cache):
        """Warmup + capture the decode forward into a CUDA graph."""
        model = self.model
        self._cache = cache

        # Discover model_inputs structure with a probe call (outside graph)
        enc_out = BaseModelOutput(last_hidden_state=self.static_enc_hidden)
        probe = model.prepare_inputs_for_generation(
            self.static_token,
            past_key_values=cache,
            use_cache=True,
            encoder_outputs=enc_out,
            cache_position=self.static_cache_pos,
            decoder_attention_mask=None,
        )
        self._input_keys = [k for k, v in probe.items() if isinstance(v, torch.Tensor)]
        # Static input buffers matching probe shapes/dtypes
        self._static_inputs = {}
        for k in self._input_keys:
            t = probe[k]
            self._static_inputs[k] = torch.empty_like(t)
            self._static_inputs[k].copy_(t)
        self._extra_kwargs = {k: v for k, v in probe.items() if not isinstance(v, torch.Tensor)}

        # Different prompt lengths share a physical KV position. Keep the
        # left padding masked on *every* replay, and index RoPE in each
        # row's unpadded coordinates, as in the eager prefill.
        self.row_mask = None
        if self.batch_size > 1 and cache.cfg_scale <= 1:
            length = cache.get_max_cache_shape()
            self.row_mask = torch.ones((self.batch_size, length), dtype=torch.bool, device=model.device)
            self.padding = torch.zeros((self.batch_size, 1), dtype=torch.long, device=model.device)

        def forward_only():
            inputs = {**self._extra_kwargs, **self._static_inputs}
            if self.row_mask is not None:
                inputs["decoder_attention_mask"] = self.row_mask
                inputs["decoder_position_ids"] = (inputs["cache_position"] - self.padding).clamp_min(0)
            outputs = model(**inputs)
            self.static_logits.copy_(outputs.logits[:, -1, :].float())

        # Warmup on a side stream (required for cudagraph capture safety)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                forward_only()
        torch.cuda.current_stream().wait_stream(s)

        # Capture
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            forward_only()

    def set_encoder_hidden(self, enc_hidden):
        """Copy a new encoder hidden state into the static buffer (per window)."""
        self.static_enc_hidden.copy_(enc_hidden)

    def set_prompt_mask(self, mask):
        self.row_mask.fill_(True)
        self.padding.zero_()
        if mask is not None:
            self.row_mask[:, :mask.shape[1]].copy_(mask)
            self.padding.copy_((mask == 0).sum(-1, keepdim=True))

    def replay(self, token, cache_position):
        """Write the only two per-step inputs into the static buffers, replay.

        The graph probe (see ``capture``) showed only two tensor inputs vary
        across decode steps — ``decoder_input_ids`` (the last token) and
        ``cache_position``; everything else (encoder outputs, cache, attention
        mask, position ids) is static and baked into the graph. So we skip
        ``prepare_inputs_for_generation`` entirely in the hot loop and copy the
        two directly.
        """
        self._static_inputs["decoder_input_ids"].copy_(token)
        self._static_inputs["cache_position"].copy_(cache_position)
        self._graph.replay()
        return self.static_logits  # (B, vocab)


# Module-level cache of (decoder, cache) keyed by (model, batch_size, cfg, cache_len)
# so one graph is captured per cache-length bucket and reused across windows.
_decoder_cache = {}
# The cross-attention keys and values are encoder-length (max_source_positions)
# whatever the bucket, and only one window decodes at a time: every bucket of a
# (model, batch_size, cfg) shares one cross-attention cache instead of holding its own.
_cross_caches = {}


def clear_decoder_cache(model):
    """Drop graphs retaining this model before a worker swaps adapters (upstream 517f632)."""
    from .encoder_cache import clear_encoder_cache
    clear_encoder_cache(model)
    for store in (_decoder_cache, _cross_caches):
        for key in list(store):
            if key[0] == id(model):
                del store[key]


# Decoder self-attention cache-length buckets. A static cache attends over its
# full allocated length every decode step, so we pick the smallest bucket that
# holds this window's prompt + generation headroom (a bigger cache = slower step).
# The last bucket is the model max.
_CACHE_BUCKETS = (384, 512, 768, 1024, 1280, 1536, 2048, 2560)
# Extra room reserved for generated tokens beyond the prompt when choosing a
# bucket. The prompt (lookback context) usually dominates the cache requirement;
# if a window generates past its bucket, model_generate_compiled retries it on a
# larger cache (see below), so this only needs to cover the common case.
_GEN_HEADROOM = 384


def _pick_bucket(prompt_len, model_max):
    """Smallest bucket >= prompt_len + headroom, capped at the model max."""
    need = min(prompt_len + _GEN_HEADROOM, model_max)
    for b in _CACHE_BUCKETS:
        if b >= need:
            return min(b, model_max)
    return model_max


def _bucket_ceil(need, model_max):
    """Smallest bucket >= need, capped at the model max (no generation headroom)."""
    for b in _CACHE_BUCKETS:
        if b >= need:
            return min(b, model_max)
    return model_max


def _get_decoder(model, batch_size, cfg_scale, enc_shape, dtype, cache_len, enc_hidden=None):
    key = (id(model), batch_size, cfg_scale, cache_len)
    if key not in _decoder_cache:
        cache = get_cache(model, batch_size, 1, cfg_scale, max_cache_len=cache_len)
        shared = _cross_caches.setdefault(key[:3], cache.cross_attention_cache)
        cache.cross_attention_cache = shared
        decoder = CUDAGraphDecoder(model, batch_size, enc_shape, dtype)
        if enc_hidden is not None:
            # The first warmup forward writes the shared cross-attention cache from
            # this state: the current window's own keys and values, so a bucket
            # captured mid-window (see _carry_cache) leaves them as they were.
            decoder.set_encoder_hidden(enc_hidden)
        try:
            decoder.capture(cache)
        except Exception as e:
            raise CaptureError(str(e)) from e
        # After capture the cache holds garbage from the warmup forwards. The
        # decode loop calls _reset_cache + prefill before each window, which
        # restores correct state, so the capture corruption is harmless.
        _decoder_cache[key] = (decoder, cache)
    return _decoder_cache[key]


def _reset_cache(cache):
    """Reset the cache buffers for reuse (avoid realloc).

    Must go through EncoderDecoderCache.reset() (not the sub-caches directly) so
    the per-layer ``is_updated`` cross-attention flags are cleared too. Otherwise
    prefill sees ``is_updated=True`` (set during graph-capture warmup) and reuses
    the just-zeroed cross-attention K/V instead of recomputing it from the new
    window's encoder outputs — producing garbage logits.
    """
    cache.reset()


def _carry_cache(src, dst, length):
    """Move a window that filled its bucket into a larger one.

    The first ``length`` self-attention positions are copied in place (the
    destination graph reads these buffers; the cross-attention keys and values
    too, unless the two buckets share them), so decoding continues where it
    stopped instead of starting the window over.
    """
    for s, d in zip(src.self_attention_cache.layers, dst.self_attention_cache.layers):
        d.keys[:, :, :length].copy_(s.keys[:, :, :length])
        d.values[:, :, :length].copy_(s.values[:, :, :length])
    if dst.cross_attention_cache is not src.cross_attention_cache:
        for s, d in zip(src.cross_attention_cache.layers, dst.cross_attention_cache.layers):
            d.keys.copy_(s.keys)
            d.values.copy_(s.values)
    for layer in dst.is_updated:
        dst.is_updated[layer] = True


# Set on the first capture failure (e.g. a CUDA-like backend without working
# graph capture); all subsequent calls go straight to the stock generate.
_capture_unsupported = False


@torch.no_grad()
def model_generate_compiled(model, tokenizer, model_kwargs, generate_kwargs):
    """Custom decode loop with CUDA-graph-captured forward.

    Expects precomputed encoder hidden states as model_kwargs['encoder_outputs']
    (a (B, L_enc, D) tensor, see server.precompute_encoder_outputs). If graph
    capture fails on this system, falls back to the stock generate permanently
    for this process.
    """
    global _capture_unsupported
    rows = model_kwargs["decoder_input_ids"].shape[0]
    batched = rows > 1
    if batched and (rows > 4 or generate_kwargs.get("cfg_scale", 1.) > 1
                    or generate_kwargs.get("types_first", False)
                    or generate_kwargs.get("num_beams", 1) != 1):
        raise ValueError("Batched CUDA decode requires 2-4 time-first rows without beams or CFG")
    if _capture_unsupported and batched:
        raise CaptureError("CUDA graph capture unavailable")
    if _capture_unsupported:
        return model_generate(model, tokenizer, model_kwargs, generate_kwargs)
    # Shallow copies so a capture-failure fallback still sees the kwargs consumed below
    fallback_args = (dict(model_kwargs), dict(generate_kwargs))

    # Dynamic-RoPE models (e.g. v30) can't be graph-captured until their no-op
    # frequency update is disabled. Idempotent: a no-op once already flipped.
    neutralize_dynamic_rope(model)

    model_kwargs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                    for k, v in model_kwargs.items()}
    model_kwargs = {k: v.to(model.dtype) if k != "inputs" and isinstance(v, torch.Tensor)
                    and v.dtype == torch.float32 else v for k, v in model_kwargs.items()}
    encoder_outputs = BaseModelOutput(last_hidden_state=model_kwargs.pop('encoder_outputs'))

    precision = generate_kwargs.pop('precision', 'fp32')
    cfg_scale = generate_kwargs.pop('cfg_scale', 1.0)
    timeshift_bias = generate_kwargs.pop('timeshift_bias', 0)
    types_first = generate_kwargs.pop('types_first', False)
    temperature = generate_kwargs.pop('temperature', 1.0)
    timing_temperature = generate_kwargs.pop('timing_temperature', temperature)
    mania_column_temperature = generate_kwargs.pop('mania_column_temperature', temperature)
    taiko_hit_temperature = generate_kwargs.pop('taiko_hit_temperature', temperature)
    lookback_time = generate_kwargs.pop('lookback_time', 0.0)
    lookahead_time = generate_kwargs.pop('lookahead_time', 0.0)
    context_type = generate_kwargs.pop('context_type', None)
    do_sample = generate_kwargs.pop('do_sample', True)
    top_p = generate_kwargs.pop('top_p', 0.95)
    top_k = generate_kwargs.pop('top_k', 0)
    max_length = generate_kwargs.pop('max_length', 2560)
    if context_type is not None:
        context_type = ContextType(context_type)

    decoder_input_ids = model_kwargs["decoder_input_ids"]
    decoder_attention_mask = model_kwargs.get("decoder_attention_mask")
    negative_prompt = model_kwargs.get("negative_prompt")
    negative_prompt_attention_mask = model_kwargs.get("negative_prompt_attention_mask")
    pad_token_id = getattr(tokenizer, 'pad_id', None)
    device = model.device

    eff_batch = decoder_input_ids.shape[0] * (2 if (cfg_scale > 1 and negative_prompt is not None) else 1)
    end_times = generate_kwargs.pop("row_lookahead", [lookahead_time] * rows)
    eos_sets = [frozenset(get_eos_token_id(tokenizer, lookback_time=lookback_time,
                                           lookahead_time=end, context_type=context_type)) for end in end_times]
    if len(eos_sets) != rows:
        raise ValueError("Expected one lookahead per row")
    logits_processor_list = build_logits_processors(
        tokenizer, cfg_scale, timeshift_bias, types_first, temperature,
        timing_temperature, mania_column_temperature, taiko_hit_temperature,
        lookback_time, device,
    )
    guide = generate_kwargs.pop("repeat_guide", None)
    row_guides = generate_kwargs.pop("row_guides", [None] * rows)
    if len(row_guides) != rows or (batched and guide is not None):
        raise ValueError("Expected one guide per row")
    if guide is not None:
        logits_processor_list.append(guide)
    # Hoist MonotonicTimeShift out of the per-step list into an O(1) incremental
    # masker. Only safe without CFG (CFG merges the 2-stream logits before the
    # monotonic mask and the merged-batch state bookkeeping differs); with CFG we
    # keep the stock O(T^2) processor.
    mono_mask = None
    # The guided single-chart path needs a short suffix. Sampling already
    # reads one scalar for EOS, so keep those IDs on the host rather than
    # launching a history scan on the GPU for every generated token.
    host_history = batched or (
        cfg_scale <= 1 and os.environ.get("GRG_HOST_HISTORY", "1" if guide is not None else "0") == "1"
    )
    if cfg_scale <= 1:
        rest = LogitsProcessorList([p for p in logits_processor_list
                                    if not isinstance(p, MonotonicTimeShiftLogitsProcessor)])
        if len(rest) != len(logits_processor_list):  # one was actually removed
            mono_mask = _HostMonotonicMask(tokenizer) if host_history else _IncrementalMonotonicMask(tokenizer, device)
            logits_processor_list = rest

    prompt_len = decoder_input_ids.shape[1]
    b0 = decoder_input_ids.shape[0]
    model_max = model.config.max_target_positions
    enc_hidden = encoder_outputs.last_hidden_state  # (B, L_enc, D)
    if host_history:
        positions = torch.arange(model_max, device=device)
    else:
        eos_t = torch.tensor(list(eos_sets[0]), device=device, dtype=torch.long)
    done = [False] * rows
    row_lengths = [0] * rows
    # The true generation limit, matching the non-compiled path (which caps at
    # max_length and its full-size cache). We must never stop a window short of
    # this just because a bucket was too small.
    hard_cap = min(max_length, model_max)
    laps = _Laps(device)

    def _run_window(cache_len, resume=None):
        """Prefill + captured decode with a given static-cache length.

        Returns (generated_tokens, truncated, state) where ``truncated`` means the
        loop stopped because it filled the cache (``win_max``) rather than emitting
        EOS. A static cache attends over its full length every step, so a
        right-sized cache is cheaper; we start small and only grow on truncation.
        ``state`` lets a larger bucket carry on from where this one stopped:
        passed back as ``resume``, its keys and values are copied over and
        decoding continues from the logits already computed, instead of the
        window being generated again from its prompt.
        """
        win_max = min(hard_cap, cache_len)
        laps.start()
        captured = (id(model), eff_batch, cfg_scale, cache_len) not in _decoder_cache
        decoder, cache = _get_decoder(model, eff_batch, cfg_scale, enc_hidden.shape,
                                      model.dtype, cache_len, enc_hidden)
        if captured:
            laps.lap("capture")
            laps.count("captures")
        if batched:
            decoder.set_prompt_mask(decoder_attention_mask)
        if resume is None:
            done[:] = [False] * rows
            row_lengths[:] = [0] * rows
            _reset_cache(cache)                # fresh generation for this window
        else:
            # Keep the shared cross-attention keys and values this window holds.
            cache.self_attention_cache.reset()
        decoder.set_encoder_hidden(enc_hidden)  # write this window's encoder state

        if resume is None:
            # 1. PREFILL (eager) — process the whole prompt, fill the cache. Must use
            # the SAME cache object the graph references so decode steps see it.
            cache_position = torch.arange(prompt_len, device=device)
            prefill_inputs = model.prepare_inputs_for_generation(
                decoder_input_ids,
                past_key_values=cache,
                use_cache=True,
                encoder_outputs=encoder_outputs,
                decoder_attention_mask=decoder_attention_mask,
                negative_prompt=negative_prompt,
                negative_prompt_attention_mask=negative_prompt_attention_mask,
                cache_position=cache_position,
            )
            prefill_out = model(**prefill_inputs)
            last_logits = prefill_out.logits[:, -1, :].float()  # (B, vocab)
            laps.lap("prefill")
            cur_len = prompt_len
            generated = []
        else:
            src_cache, cur_len, last_logits, src_ids, generated = resume
            _carry_cache(src_cache, cache, cur_len)
            laps.lap("carry")
            laps.count("carries")

        # Preallocated id buffer: O(1) append + O(1) view of the sequence so far,
        # replacing the per-step growing torch.cat (O(T^2)/window). Processors that
        # still need history (types_first) read a cheap slice view.
        id_buffer = torch.empty((b0, win_max), dtype=torch.long, device="cpu" if host_history else device)
        if resume is None:
            id_buffer[:, :prompt_len] = decoder_input_ids
            if mono_mask is not None:
                mono_mask.init_from_prompt(id_buffer[:, :prompt_len])
        else:
            id_buffer[:, :cur_len] = src_ids[:, :cur_len]

        first = len(generated)
        truncated = True
        bad = torch.zeros((), dtype=torch.bool, device=device)
        # 2. DECODE LOOP — `last_logits` holds the logits for the current position
        # (prefill output on entry, else the previous replay). Sample, check EOS,
        # then replay for the next position. The EOS token is kept (appended) so
        # downstream trimming matches HF.
        while cur_len < win_max:
            if mono_mask is not None:
                last_logits = mono_mask.apply(last_logits)
            proc_logits = logits_processor_list(id_buffer[:, :cur_len], last_logits)
            if batched:
                for row, prior in enumerate(row_guides):
                    if done[row]:
                        # A completed row must not spoil the window's NaN guard.
                        proc_logits[row].zero_()
                    elif prior is not None:
                        span = slice(row, row + 1)
                        proc_logits[span] = prior(id_buffer[span, :cur_len], proc_logits[span])
            laps.lap("process")
            # Temperature is already applied by logits_processor_list, so _sample
            # must NOT re-apply it — pass 1.0. It still handles top-p / top-k, which
            # the processor list omits (matching model.generate's sampling step).
            next_token = _sample(proc_logits, do_sample, top_p, top_k, 1.0, bad)
            laps.lap("sample")

            if host_history:
                # One D2H read for the entire batch. Include the terminating
                # token, then pad just this row while its neighbours continue.
                tokens = next_token.reshape(-1).tolist()
                for row, token in enumerate(tokens):
                    if done[row]:
                        token = tokens[row] = pad_token_id or 0
                        next_token[row, 0] = token
                    else:
                        row_lengths[row] += 1
                        done[row] = token in eos_sets[row]
                    id_buffer[row, cur_len] = token
                finished = all(done)
            else:
                id_buffer[:, cur_len] = next_token.reshape(b0)
                finished = torch.isin(next_token, eos_t).any().item()
            generated.append(next_token)
            if mono_mask is not None:
                mono_mask.update(tokens if host_history else next_token)
            cur_len += 1

            laps.lap("sync")
            if finished:
                truncated = False
                break
            cache_position = (positions[cur_len - 1:cur_len] if host_history else
                              torch.tensor([cur_len - 1], device=device, dtype=torch.long))
            last_logits = decoder.replay(next_token, cache_position)
            laps.lap("replay")
        laps.count("tokens", len(generated) - first)
        laps.count(f"tokensAt{cache_len}", len(generated) - first)
        laps.count("windows")
        if bad.item():
            raise NonFiniteLogits("probability tensor contains either `inf`, `nan` or element < 0 "
                                  f"(a {model.dtype} decoder window, {len(generated)} tokens)")
        return generated, truncated, (cache, cur_len, last_logits, id_buffer, generated)

    start_time = time.perf_counter()
    try:
        # Start with a small bucket sized for the common short-generation case.
        cache_len = _pick_bucket(prompt_len, model_max)
        generated, truncated, state = _run_window(cache_len)
        # A window that filled its bucket without hitting EOS while the model was still
        # allowed to generate (bucket < hard_cap) would otherwise end truncated. It
        # moves on to a larger bucket — the next one with generation headroom past
        # where it stopped — carrying its keys and values over, so the output is the
        # one a single large cache would give and nothing is generated twice.
        # GRG_BUCKET_RESTART=1 restores the old restart in the largest bucket.
        if os.environ.get("GRG_BUCKET_RESTART") == "1":
            if truncated and cache_len < hard_cap:
                laps.count("bucket_retries")
                cache_len = _bucket_ceil(hard_cap, model_max)
                generated, truncated, state = _run_window(cache_len)
        else:
            while truncated and cache_len < hard_cap:
                cache_len = _bucket_ceil(min(state[1] + _GEN_HEADROOM, hard_cap), model_max)
                generated, truncated, state = _run_window(cache_len, resume=state)
    except CaptureError as e:
        if batched:
            raise
        _capture_unsupported = True
        print(f"CUDA graph capture is not supported on this system; "
              f"falling back to the stock generate loop. ({e})")
        return model_generate(model, tokenizer, *fallback_args)
    elapsed = time.perf_counter() - start_time

    gen_tensor = torch.cat(generated, dim=1) if generated else torch.empty(
        (decoder_input_ids.shape[0], 0), dtype=torch.long, device=device)
    result = torch.cat([decoder_input_ids, gen_tensor], dim=1).cpu()
    stats = _build_generation_stats(result, model_kwargs, pad_token_id, elapsed)
    if batched:
        stats["row_lengths"] = row_lengths
    return result, stats


def _sample(logits, do_sample, top_p, top_k, temperature, bad=None):
    """Top-p (nucleus) sampling. Returns (B, 1) token tensor.

    On CUDA, torch.multinomial(p, 1) is ATen's exponential race (argmax of
    p / Exp(1)) behind validity reads that synchronise the host twice per token.
    The race is run here directly: the same token from the same RNG stream
    (checked on an RTX 2060). The validity check stays on the device: `bad`, a
    bool tensor, is or-ed with whether the distribution held NaN, and the caller
    reads it once a window."""
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    if temperature != 1.0:
        logits = logits / temperature
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        vals, _ = torch.topk(logits, top_k)
        thresh = vals[..., -1, None]
        logits = torch.where(logits < thresh, torch.full_like(logits, -float('inf')), logits)
    sorted_idx = None
    if 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        # Keep the first token that crosses top_p. Both multinomial and the
        # exponential race accept unnormalized weights. Stay in sorted order.
        remove = probs.cumsum(dim=-1)[..., :-1] > top_p
        probs[..., 1:].masked_fill_(remove, 0)
    else:
        probs = F.softmax(logits, dim=-1)
    flat = probs.view(-1, probs.size(-1))
    if flat.device.type == "cuda" and bad is not None:
        bad.logical_or_(torch.isnan(flat).any())
        q = torch.empty_like(flat).exponential_(1)
        if sorted_idx is not None:
            # Assign each original token its original RNG draw.
            q = q.gather(-1, sorted_idx)
        sampled = torch.argmax(flat / q, dim=-1, keepdim=True)
    else:
        sampled = torch.multinomial(flat, num_samples=1)
    if sorted_idx is not None:
        sampled = sorted_idx.gather(-1, sampled)
    return sampled.view(probs.size(0), -1)
