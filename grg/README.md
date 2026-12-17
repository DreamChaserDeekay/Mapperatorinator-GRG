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
  default is on for windows with a mania guide, off otherwise. Set
  `GRG_HOST_HISTORY=0` to opt out. The CPU tests simulate graph replay and do not establish
  GPU throughput, memory use or numerical equivalence on real hardware.

## Accelerated mania generation

The game worker opts in with `grg_accelerate=True`. A single CPU fp32
VarWhisper stream with SDPA, the default rotary embedding, no padding,
one beam and no CFG is eligible for block verification. Other layouts
keep the regular decoder. Each forward verifies up to five guesses after
the accepted prefix. Guesses come from earlier relative time steps, snap
tokens and event groups. Every emitted token still passes through the
model, logits processors and sampler. A rejected suffix is overwritten
before reuse. Floating point differences between kernel shapes can change
a sampled map, so compare quality as well as throughput.

The serial decoder reuses rotary tables, token and key/value storage, and a
sliding causal mask for one pass. The next window replaces the active prefix.
Verified tap passages can propose the corresponding token suffix from the
first occurrence, aligned by tick and chord rank. A separate TIMING draft
extrapolates the accepted beat positions and meter. It stops extrapolation
on a timing change or irregular gaps. Both paths still verify every sample.
The optional `repeat_drafts` counter counts proposals, including rejected ones.

The CPU cache holds up to three unconditional encoder results in LRU order.
The shared limit is 256 MiB of retained tensor storage. Entries use the audio
windows, model identity, input projection, spectrogram and encoder tensor
versions, batch size, precision and encoder thread count. Changing only the
mania output projection leaves the audio encoder reusable. For other layouts
the key includes all model tensors. `clear_decoder_cache(model)` evicts that
model's entries.

GRG's serial CPU worker can set `model._grg_encoder_threads` to run an
eligible cache miss with a higher thread count. This temporarily changes
process-wide PyTorch settings and restores the original value even on failure.
Leave the attribute unset for concurrent inference. Per-request stats report
`encoder_hit` on a hit and the encoder and decoder thread counts on a miss.
Changing thread counts can change floating point results.

Two independent controls modify mania logits in the sequential time-first
path. They accept audio analysis and the current generated prefix only.

* `mania_melody` contains time, normalized register, confidence and pitch.
  Nearby single notes favor the direction from the last played column.
  A pitch outside the confidence or interval limits gets no motion bonus.
* `mania_repeat_spans` marks verified returns. A positive `mania_density`
  (notes per second) enables soft chord-size and attack guidance plus short
  syncopation guidance in 4K. Wider layouts use the next-attack bonus only
  for rapid tap runs with few holds. A dense passage in the first appearance gets
  less weight. Supplying a manual hold ratio disables repeat transfer.

To isolate repetition with the same melody inputs and fixed timing, use
the mapper runtime's Python from the fork root. Supply a fresh output folder.
The example density approximates 4K level 13 at 150 BPM. This comparison
reports raw outputs, before game-side difficulty fitting, FX and lane scoring.
The second run may reuse the encoder, so do not use it as a latency benchmark.

```powershell
python -m unittest grg.test_decode grg.test_repeats grg.test_acceleration
python -m grg.compare_repeats --worker ../game/server/rhythm_server/mapper/worker.py --audio ../repeat.wav --analysis ../analysis.json --timing ../4K-timing.osu --out ../test-pair --seed 103 --keys 4 --stars 3.13 --accelerate --melody --density 8.1
```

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
through the last note. A mismatch exits nonzero. Maps are temporary. Add `--cpu-blocks`
with a GRG worker supporting acceleration to enable only the new CPU
path on the candidate at the same star rating. This is a strict diagnostic.
Mismatches are possible even without melodic or repeat guidance because
different floating point kernels can change a categorical sample.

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

## Experimental repeat guidance for mania

This opt-in experiment targets a specific failure. A second chorus can
turn an almost entirely tapped melody into a series of long holds even
when the recording is nearly the same. The decoder reads the completed
first phrase before sampling the repeat. No weights or global hold ratio
change. The default `mania_repeat_spans` is empty.

* `grg.repeats.verified_repeats(analysis)` reads the game's local analysis.
  A common group must also have confidence >= 0.70 on both sections,
  comparable energy and duration (ratio >= 0.80), and one-to-one onset
  agreement within 35 ms (at least eight and >= 80% of the larger count).
  It requires six pitched matches and >= 70% agreement within one semitone.
  No ground truth, reference charts or player history are inputs.
* In a sequential, local, single-beam mania MAP decode with time first,
  the source must already be complete and contain at least eight distinct
  tap times. More than one hold onset per twenty tap times disables the
  prior for that phrase. Within 30 ms of a corresponding tap, subtract
  2.5 from the hold-start logit after temperature. Mixed hold/tap times
  are exempt. The model still chooses timing, columns, chords and releases.
  Its later choices can change as the generated context changes.
* When both waveform and onset analysis verify a decaying tail followed by
  at least a second of silence, remove new heads in that tail after a guided
  phrase. Keep release groups intact. The game should still apply its own
  silence handling. This guard only covers the verified end of a repeat.
* An explicit hold ratio, parallel windows, beam search, remote inference,
  types-first tokenization or missing evidence disables guidance. Default
  game installations do not send the spans. A future game integration should
  send the verified spans on each request, include a guidance version and
  span digest in chart and fit keys, and keep the setting off by default.

Run from the fork root with the mapper runtime and a new output directory.
Provide the matching audio, timing file and offline analysis from one song.
Only use a trusted local worker. The test runner loads it into this process.

```powershell
python -m unittest grg.test_repeats grg.test_decode
python -m grg.compare_repeats --worker ../game/server/rhythm_server/mapper/worker.py --audio repeat.wav --analysis analysis.json --timing 4K-timing.osu --keys 4 --stars 3.13 --seed 103 --out repeat-pair
```

The runner writes `base.osu`, `guided.osu` and `report.json`. It counts raw
objects, holds and distinct attack times in equally long phrases, allowing
a 35 ms early downbeat. The two outputs use identical inputs and seed.
For a game-side comparison, use the game server's Python environment.

```powershell
python ../game/scripts/mapper_quality.py --analysis analysis.json --mode 4K --osu base=repeat-pair/base.osu --osu guided=repeat-pair/guided.osu
```

### Hold-only pilot at `1814bee`

The 150 BPM test used the game's `make_song(bpm=150., bars=40, seed=103,
repeat_melody=True)`, v32-mini, 4K, 3.13 stars and 0.5/0.4 window overlap.
The timing file was held fixed within each pair (known tempo for 103,
analyzed tempo for 1). Each chorus spans eight bars. The last column counts
the 64 known lead positions where the two choruses had identical nonempty
lane sets within 35 ms, after the game's musicality pass at `5278581` and
before any tier retry. The lead labels are for evaluation only.

| Seed | First chorus notes | Second chorus notes | Second chorus holds | Matching positions |
| --- | ---: | ---: | ---: | ---: |
| 103 | 177 | 93 → 159 | 54 → 2 | 8 → 24 |
| 1 | 161 | 111 → 111 | 54 → 5 | 52 → 60 |

The second seed still had 78 attack times versus 128 in the first chorus.
In a separate 165 BPM run (song and model seed 74, 2.44 stars), the first
chorus already contained 11 holds. The guide stayed inactive and the parsed
365 notes matched. This pilot covers one positive fixture and one negative
control. It does not establish effects on natural songs, other key counts,
retries, GPU throughput or player preference.

### Comparing attack and chord guidance

The following CPU runs keep v32-mini, the timing file, seed, star request,
melody guidance and CPU verified decoding fixed. Each pair uses the same
game-side lane algorithm, before tier fitting. The only switch is repeat
guidance. The two fixtures each have 40 bars and a repeated melody.
The 165 BPM fixture uses its own analyzed
timing. No reference note labels are sent to the model.

| BPM | Keys | Decoder seed | Stars | Shared eighths | Same chord size | Same lane set | Difference across sixteenths |
|---:|---:|---:|---:|---:|---:|---:|---:|
|150|4|1|3.13|64|28 → 41|24 → 40|86 → 24|
|150|4|103|3.13|64|63 → 64|63 → 64|1 → 0|
|150|6|103|3.16|64|31 → 63|29 → 61|33 → 1|
|165|4|103|3.13|64|52 → 49|46 → 47|42 → 17|
|165|4|74|2.44|56|55 → 55|55 → 55|9 → 9|

For each chorus pair, assign hits to their nearest sixteenth. The first
two match counts use eighth-note positions occupied in both choruses.
The final column sums absolute differences in number of lanes at **all**
sixteenths, including missing hits. Lower is closer. Seed 74/165 BPM
retained all 365 notes unchanged. Chord size agreement decreased in one
case. The figures describe these two synthetic tracks only.

The encoder now writes chunks to one preallocated CPU buffer. A short
last chunk preserves its own conditioning. The optional per-request stats
report encoder time (including cache lookup) in `encoder_seconds`.
Pretrained checkpoints load their tokenizer once and use local backbone
configuration files when available.
