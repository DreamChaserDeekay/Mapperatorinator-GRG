"""Bounded CPU audio cache for repeated tiers, key changes and interleaved songs."""
import hashlib
import weakref
from collections import OrderedDict
from itertools import chain

import torch

from . import server


_LIMIT = 256 * 1024**2
_MAX_SONGS = 3
_entries = OrderedDict()


def clear_encoder_cache(model):
    for key in list(_entries):
        if key[0]() is None or key[0]() is model:
            del _entries[key]


def _inputs(model):
    # The unconditional v32 path in server.precompute_encoder_outputs only uses
    # these modules. A GRG key change replaces transformer.proj_out, never any
    # of these. Unknown layouts retain the conservative whole-model check.
    try:
        encoder = model.transformer.model.encoder
        if isinstance(encoder, torch.nn.Module) and isinstance(model.spectrogram, torch.nn.Module):
            parts = [model.spectrogram, encoder]
            if model.project_encoder_input:
                parts.append(model.encoder_embedder)
            return parts
    except AttributeError:
        pass
    return [model]


def _key(model, frames, batch_size):
    if (model.training or model.device.type != "cpu" or frames.device.type != "cpu" or frames.dtype != torch.float32
            or any(getattr(model, name, True) for name in
                   ("do_style_embed", "do_mapper_embed", "do_difficulty_embed", "do_song_position_embed"))
            or frames.numel() * frames.element_size() > _LIMIT):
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
    autocast = torch.is_autocast_enabled("cpu")
    return (owner, state, frames.shape, digest.digest(), model.dtype, batch_size,
            getattr(model, "_grg_encoder_threads", torch.get_num_threads()),
            torch.get_autocast_dtype("cpu") if autocast else None)


def cached_encode(model, frames, cond_kwargs, song_positions, *, batch_size, stats=None):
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
        result = server.precompute_encoder_outputs(model, frames, cond_kwargs, song_positions, batch_size=batch_size)
    finally:
        if previous != threads:
            torch.set_num_threads(previous)
    if stats is not None and key is not None:
        stats["encoder_threads"] = threads
        stats["decoder_threads"] = previous
    if key is not None and result.device.type == "cpu" and not result.requires_grad:
        size = result.untyped_storage().nbytes()
        if size <= _LIMIT:
            # Count the backing storage (a view can retain a much larger tensor).
            while _entries and (len(_entries) >= _MAX_SONGS or
                                size + sum(v[1] for v in _entries.values()) > _LIMIT):
                _entries.popitem(last=False)
            _entries[key] = result, size
    return result
