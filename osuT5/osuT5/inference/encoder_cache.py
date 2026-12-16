"""One CPU-resident encoder result for repeated tiers of the same audio."""
import hashlib
import weakref
from itertools import chain

import torch

from . import server


_LIMIT = 256 * 1024**2
_entry = None


def clear_encoder_cache(model):
    global _entry
    if _entry is not None and _entry[0]() is model:
        _entry = None


def _key(model, frames, batch_size):
    # Only the unconditional audio encoders of the v32 family are eligible.
    # Other models may consume difficulty, mapper ID or song position here.
    if (model.training or frames.device.type != "cpu" or frames.dtype != torch.float32
            or any(getattr(model, name, True) for name in
                   ("do_style_embed", "do_mapper_embed", "do_difficulty_embed", "do_song_position_embed"))
            or frames.numel() * frames.element_size() > _LIMIT):
        return None
    try:
        state = tuple((t.data_ptr(), t._version) for t in chain(model.parameters(), model.buffers()))
    except RuntimeError:  # inference tensors without version counters
        return None
    # Windows can be strided views of an overlapping waveform. Bound the
    # temporary allocation to one window regardless of the length of a song.
    digest = hashlib.sha256()
    for row in frames.detach():
        digest.update(row.contiguous().numpy())
    return (frames.shape, digest.digest(), model.device, model.dtype, state, batch_size,
            torch.get_num_threads(), torch.is_autocast_enabled(model.device.type))


def cached_encode(model, frames, cond_kwargs, song_positions, *, batch_size, stats=None):
    global _entry
    key = _key(model, frames, batch_size)
    previous = _entry
    if key is not None and previous is not None and previous[0]() is model and previous[1] == key:
        if stats is not None:
            stats["encoder_hit"] = True
        return previous[2]
    _entry = previous = None
    result = server.precompute_encoder_outputs(model, frames, cond_kwargs, song_positions, batch_size=batch_size)
    if key is not None and result.device.type == "cpu" and result.numel() * result.element_size() <= _LIMIT:
        _entry = weakref.ref(model), key, result
    return result
