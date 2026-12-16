"""Run a base/guided pair with a trusted local game worker and the same timing."""

import argparse
import json
from pathlib import Path
import runpy

from grg.repeats import melody_points, verified_repeats


def counts(osu, spans):
    """Compare equal-length phrases before the game's normalization and lane pass."""
    rows = []
    for line in osu.split("[HitObjects]", 1)[1].splitlines():
        if line.startswith("["):
            break
        if line.strip() and not line.startswith("//"):
            fields = line.split(",")
            rows.append((int(fields[2]), bool(int(fields[3]) & 128)))

    def window(start, length):
        # Allow a small downbeat timing residual at either boundary.
        hits = [(t, hold) for t, hold in rows if start - 35 <= t < start + length - 35]
        return dict(notes=len(hits), holds=sum(hold for _, hold in hits),
                    instants=len({t for t, _ in hits}))

    return [{side: window(s[side], s["durationMs"]) for side in ("sourceMs", "targetMs")} for s in spans]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "audio", "analysis", "timing", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--keys", type=int, choices=(4, 5, 6, 8), default=4)
    p.add_argument("--stars", type=float, default=3.13)
    p.add_argument("--model", default="v32-mini")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--accelerate", action="store_true", help="Use CPU blocks and reuse eligible encodings in both arms")
    p.add_argument("--melody", action="store_true", help="Use the same audio-only melody cues in both arms")
    p.add_argument("--density", type=float, default=0., help="Reprise reference in notes/s, zero for hold guidance only")
    args = p.parse_args()
    if not 0 <= args.density < 50:
        p.error("--density must be in [0, 50)")
    analysis = json.loads(args.analysis.read_text(encoding="utf-8-sig"))
    spans = verified_repeats(analysis, fragments=args.density > 0)
    lead = melody_points(analysis) if args.melody else []
    if not spans:
        p.error("No verified repeated phrases. No model was loaded.")

    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    req = dict(audio=str(args.audio.resolve(strict=True)), beatmap=str(args.timing.resolve(strict=True)),
               model=args.model, seed=args.seed, keycount=args.keys, difficulty=args.stars,
               title="Comparison", device=args.device, lookback=0.5, lookahead=0.4)
    worker = runpy.run_path(str(args.worker.resolve(strict=True)))
    worker["_enter"](root)

    class Generator(worker["Generator"]):
        def args_for(self, request):
            cfg = super().args_for(request)
            cfg.grg_accelerate = args.accelerate
            cfg.grg_stats = {}
            cfg.mania_melody = lead
            if request["guided"]:
                cfg.mania_repeat_spans = spans
                cfg.mania_density = args.density
            return cfg

    generator = Generator(root)
    if Path(generator.inference.__file__).resolve() != root / "inference.py":
        raise RuntimeError("Worker imported a different checkout")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(spans=spans, seed=args.seed, keys=args.keys, stars=args.stars, model=args.model,
                  melodyPoints=len(lead), density=args.density, accelerate=args.accelerate)
    for name in ("base", "guided"):
        folder = out / name
        folder.mkdir()
        result = generator.generate(dict(req, out=str(folder), guided=name == "guided"))
        osu = Path(result["osu"]).read_text(encoding="utf-8-sig")
        (out / (name + ".osu")).write_text(osu, encoding="utf-8")
        report[name] = counts(osu, spans)
    text = json.dumps(report, indent=2)
    (out / "report.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
