# GRG decoder experiments

The game originally pinned `5884d1b`. This branch includes upstream `6e75eae` (CFG prompt order).
Keep the model, worker, precision, seed and input audio fixed for comparisons. No
model weights, training data or player records are distributed with this branch.

## Scope

* The CPU single-stream decoder searches recent tokens backwards for the last
  timestamp or context boundary. Batched requests keep the vectorized path.
* CPU VarWhisper SDPA skips the unused suffix of a static cache only when the
  mask blocks the entire suffix and the current position is visible. The full
  cache remains allocated for writes. Floating-point results can vary by kernel.
* Pretrained backbone defaults are cached in memory for this process. Each
  caller receives a private copy. Restart the worker to pick up remote changes.
* The worker can call `osuT5.osuT5.inference.compiled_decode.clear_decoder_cache(model)`
  after a request finishes and before discarding a model. This releases references
  held by the graph cache. The worker still owns adapter identity and reload policy.
* `GRG_HOST_HISTORY=1` opts into a CUDA graph experiment for single-stream
  requests without CFG. It reuses the scalar EOS read for token history. The
  default is off. The CPU tests simulate graph replay and do not establish
  GPU throughput, memory use or numerical equivalence on real hardware.

## Reproduction

Use a trusted checkout of the game and this fork. Use the Python interpreter
of the game's mapper runtime with the model and its backbone configuration
already downloaded. Run from the fork root with the same HF_HOME for both
processes. Set HF_HUB_OFFLINE=1 for a warm local-cache comparison. Do an
online warm-up first if the Whisper configuration has never been fetched.

```powershell
git worktree add --detach ../decoder-baseline 5884d1b
python -m unittest grg.test_decode -v
python grg/compare.py --base ../decoder-baseline --worker ../game/server/rhythm_server/mapper/worker.py --audio ../input.wav --threads 6 --rounds 2
```

The game server's Python can synthesize the 20 s benchmark clip using this
snippet outside the repository.

```python
import soundfile as sf
from rhythm_server.synth import make_structured_song

song = make_structured_song(bpm=128.0, seed=2)
sf.write("input.wav", song.pcm[:20 * song.sample_rate], song.sample_rate)
```

Each round runs both checkouts in separate new processes. Order alternates
between rounds. Each process generates 4K/6K/8K/4K at 3.13 stars with seeds
1/2/3/1. There is no given timing, adapter, postprocessing, or tier retry.
The first call includes model loading after the worker imports. The other
three calls contribute to the median warm total in seconds. Each JSON line
compares the output device, precision, count and SHA-256 from [TimingPoints]
through the last note. A mismatch exits nonzero. Maps are temporary.

The benchmark measures raw generation. It cannot establish playability or
melodic consistency. Run a separate music evaluation with real songs and
explicit timing. Retest negative prompts with CFG above one since the old
baseline reversed their meaning.

## First CPU comparison

Windows, i5-13500, 6 PyTorch threads, PyTorch 2.10.0+cpu, Transformers
4.57.3, v32-mini fp32, offline after prefetching both models and the Whisper
config. The game worker was from d0496da. The source tree was passed to the
worker directly to avoid reusing an installed copy.

| Round and order | First 4K | 6K | 8K | Warm 4K | Warm total |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 original | 22.853 | 27.449 | 15.927 | 22.420 | 65.796 |
| 1 candidate | 18.675 | 18.012 | 13.720 | 18.229 | 49.961 |
| 2 candidate | 21.194 | 18.038 | 14.361 | 17.197 | 49.596 |
| 2 original | 19.830 | 20.014 | 15.389 | 19.794 | 55.197 |

All eight comparisons matched. The warmed three-chart median fell from
60.497 s to 49.779 s (17.7%). One first call was slower. This small experiment
uses one short synthetic clip. Do not extrapolate to CUDA, v32, other songs,
or complete game latency including retries. The graph optimization is off.
