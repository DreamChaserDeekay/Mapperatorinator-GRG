"""Bounded audio-encoder cache for repeated tiers, key changes and interleaved songs.

The results stay in CPU memory whatever device ran the encoder (the precompute
returns them there), so a CUDA model's entries take no GPU memory."""
import hashlib
import os
import weakref
from collections import OrderedDict
from itertools import chain

import torch

from . import server


_LIMIT = 256 * 1024**2
# A GPU worker holds its weights in VRAM, and a long song's fp16 encoder states
# (1.5 MiB a window, a window every 1.6 s of music: a 5-minute song is about
# 280 MiB) would not fit the CPU worker's bound, and a retry or another key
# mode of the same song would run the encoder again.
_LIMIT_CUDA = 768 * 1024**2
_MAX_SONGS = 3
_entries = OrderedDict()


def _limit(model):
    return _LIMIT_CUDA if model.device.type == "cuda" else _LIMIT


# Windows a CUDA encoder pass takes at once, by the card's memory (GiB, at most).
# The encoder's activations grow with the batch (v32's fp32 encoder side: about
# 42 MiB a window, 680 MiB at the default 16), and a 6 GB card that runs out does
# not fail: the driver puts the rest in system memory (its sysmem fallback), where
# a full song's encoder took 514 s instead of about 8 and what it left there kept
# slowing the decoder. On an RTX 2060 batches of 4 and 8 ran 5-10% faster than 16
# (55 and 52 ms a window against 59), so the cap costs nothing.
_CUDA_BATCH = ((7, 4), (11, 8))


def encoder_batch(model, batch_size):
    """The batch a model's encoder runs at: the caller's, capped on a small GPU.
    GRG_ENCODER_BATCH sets it. The same on every call for one device, so the
    cache key (which holds it: batch shapes pick kernels) stays the same."""
    if model.device.type != "cuda":
        return batch_size
    if os.environ.get("GRG_ENCODER_BATCH"):
        return max(1, int(os.environ["GRG_ENCODER_BATCH"]))
    try:
        total = torch.cuda.get_device_properties(model.device).total_memory / 1024**3
    except (RuntimeError, AssertionError, AttributeError):
        return batch_size
    return min([batch_size] + [cap for gib, cap in _CUDA_BATCH if total <= gib])


def clear_encoder_cache(model):
    for key in list(_entries):
        if key[0]() is None or key[0]() is model:
            del _entries[key]


def _inputs(model):
    # The unconditional v32 path in server.precompute_encoder_outputs only uses
    # these modules. A GRG key change replaces transformer.proj_out, never any
    # of these. Unknown layouts retain the conservative whole-model check.
    # A fp16 GRG worker model keeps its fp32 encoder outside the module tree
    # (_grg_encoder32); that one is what runs.
    try:
        encoder = getattr(model, "_grg_encoder32", None)
        if encoder is None:
            encoder = model.transformer.model.encoder
        if isinstance(encoder, torch.nn.Module) and isinstance(model.spectrogram, torch.nn.Module):
            parts = [model.spectrogram, encoder]
            if model.project_encoder_input:
                parts.append(model.encoder_embedder)
            return parts
    except AttributeError:
        pass
    return [model]


def _guard_enabled(model):
    # The worker keeps the fp32 encoder outside the decoder module tree.
    # Reuse those master weights with AMP, without mutating either module.
    return (os.environ.get("GRG_GUARDED_FP16") == "1" and model.device.type == "cuda"
            and model.dtype == torch.float16 and getattr(model, "_grg_encoder32", None) is not None
            and getattr(model.spectrogram, "log_scale", False))


def _guarded_encode(model, frames, cond_kwargs, song_positions, batch_size, stats):
    """Retry just a bad chunk in fp32. Test after casting to decoder dtype."""
    if not len(frames) or batch_size < 1:
        raise ValueError("Expected audio and a positive encoder batch size")
    result = None
    for start in range(0, len(frames), batch_size):
        region = slice(start, start + batch_size)
        conds = {k: v if v is None or v.numel() == 1 else v[region] for k, v in cond_kwargs.items()}
        positions = None if song_positions is None else song_positions[region]

        def encode(amp):
            with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                return server.precompute_encoder_outputs(
                    model, frames[region], conds, positions, batch_size=batch_size,
                ).to(torch.float16)

        hidden = encode(True)
        if not torch.isfinite(hidden).all():
            if stats is not None:
                stats["encoder_fp32_retries"] = stats.get("encoder_fp32_retries", 0) + 1
            hidden = encode(False)
            if not torch.isfinite(hidden).all():
                from .compiled_decode import NonFiniteLogits
                raise NonFiniteLogits("Non-finite encoder states after fp32 retry")
        if result is None:
            result = hidden.new_empty((len(frames), *hidden.shape[1:]))
        result[region] = hidden
    if stats is not None:
        stats["encoder_guarded_chunks"] = (len(frames) + batch_size - 1) // batch_size
    return result


def _key(model, frames, batch_size):
    device = model.device.type
    if (model.training or device not in ("cpu", "cuda") or frames.device.type != "cpu" or frames.dtype != torch.float32
            or any(getattr(model, name, True) for name in
                   ("do_style_embed", "do_mapper_embed", "do_difficulty_embed", "do_song_position_embed"))
            or frames.numel() * frames.element_size() > _limit(model)):
        return None
    try:
        state = tuple((id(part), t.data_ptr(), t._version) for part in _inputs(model)
                      for t in chain(part.parameters(), part.buffers()))
        owner = weakref.ref(model)
        hash(owner)
    except (RuntimeError, TypeError):  # Inference tensors without version counters or unhashable models.
        return None
    # Windows can be strided views of an overlapping waveform. Bound the
    # temporary allocation to one window regardless of the length of a song.
    digest = hashlib.sha256()
    for row in frames.detach():
        digest.update(row.contiguous().numpy())
    autocast = torch.is_autocast_enabled(device)
    # CPU results depend on the thread count; a GPU's on its kernels, which the
    # device (index) and the fp32-encoder flag pin.
    threads = getattr(model, "_grg_encoder_threads", torch.get_num_threads()) if device == "cpu" else None
    return (owner, state, frames.shape, digest.digest(), model.dtype, batch_size, threads,
            torch.get_autocast_dtype(device) if autocast else None,
            str(model.device), getattr(model, "_grg_encoder32", None) is not None, _guard_enabled(model))


def cached_encode(model, frames, cond_kwargs, song_positions, *, batch_size, stats=None):
    batch_size = encoder_batch(model, batch_size)
    key = _key(model, frames, batch_size)
    for old in list(_entries):
        if old[0]() is None or (key is not None and old[0]() is model and old[1] != key[1]):
            del _entries[old]
    if key is not None and key in _entries:
        _entries.move_to_end(key)
        if stats is not None:
            stats["encoder_hit"] = True
        return _entries[key][0]

    # GRG's CPU worker is serial. This process-wide change is opt-in only for
    # that worker, and never persists into the many small decoder operations.
    previous = torch.get_num_threads()
    threads = getattr(model, "_grg_encoder_threads", previous) if key is not None else previous
    try:
        if previous != threads:
            torch.set_num_threads(threads)
        if _guard_enabled(model):
            result = _guarded_encode(model, frames, cond_kwargs, song_positions, batch_size, stats)
        else:
            result = server.precompute_encoder_outputs(model, frames, cond_kwargs, song_positions, batch_size=batch_size)
    finally:
        if previous != threads:
            torch.set_num_threads(previous)
        if model.device.type == "cuda":
            # The activations' blocks go back to the driver: the decoder's static
            # caches and graphs are made after this, and other processes (the stem
            # separator) share the card.
            torch.cuda.empty_cache()
    if stats is not None:
        stats["encoder_batch"] = batch_size
    if stats is not None and key is not None:
        stats["encoder_threads"] = threads
        stats["decoder_threads"] = previous
    if key is not None and result.device.type == "cpu" and not result.requires_grad:
        size = result.untyped_storage().nbytes()
        limit = _limit(model)
        if size <= limit:
            # Count the backing storage (a view can retain a much larger tensor).
            while _entries and (len(_entries) >= _MAX_SONGS or
                                size + sum(v[1] for v in _entries.values()) > limit):
                _entries.popitem(last=False)
            _entries[key] = result, size
    return result
