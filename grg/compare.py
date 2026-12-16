"""Run the same game worker and audio against two Mapperatorinator checkouts.

Use the game's inference interpreter. All maps stay in temporary storage.
Only run with trusted local worker and source paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import tempfile
import time


def measure(args):
    import torch

    torch.set_num_threads(args.threads)
    worker = runpy.run_path(str(args.worker))
    worker["_enter"](args.src)
    generator = worker["Generator"](args.src)
    if Path(generator.inference.__file__).resolve() != (args.src / "inference.py").resolve():
        raise RuntimeError("Worker imported a different checkout")
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for i, (keys, seed) in enumerate([(4, 1), (6, 2), (8, 3), (4, 1)]):
            out = Path(folder) / str(i)
            out.mkdir()
            req = dict(audio=str(args.audio), out=str(out), model=args.model, keycount=keys,
                       difficulty=3.13, seed=seed, device=args.device, title="bench", artist="GRG")
            if args.enable_blocks:
                req["accelerate"] = True
            start = time.perf_counter()
            answer = generator.generate(req)
            seconds = time.perf_counter() - start
            if args.enable_blocks and not answer.get("acceleration", {}).get("block_calls"):
                raise RuntimeError("The worker did not use CPU block verification")
            if answer["device"] != args.device:
                raise RuntimeError(f"Requested {args.device}, worker returned {answer['device']}")
            chart = Path(answer["osu"]).read_text(encoding="utf-8-sig")
            if "[TimingPoints]" not in chart or "[HitObjects]" not in chart:
                raise ValueError("Worker output missing timing or note data")
            notes = chart.split("[HitObjects]", 1)[1].strip().splitlines()
            if not notes:
                raise ValueError("Worker returned an empty chart")
            digest = hashlib.sha256(chart.split("[TimingPoints]", 1)[1].encode()).hexdigest()
            rows.append(dict(keys=keys, seed=seed, cold=i == 0, seconds=round(seconds, 3),
                             notes=len(notes), sha256=digest, device=answer["device"],
                             precision=answer["precision"]))
    args.report.write_text(json.dumps(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model", default="v32-mini")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--cpu-blocks", action="store_true", help="Enable CPU acceleration on the candidate only")
    parser.add_argument("--enable-blocks", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--src", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu_blocks and args.device != "cpu":
        parser.error("--cpu-blocks requires --device cpu")
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")
    args.audio, args.worker = args.audio.resolve(strict=True), args.worker.resolve(strict=True)
    if args.src:
        return measure(args)

    checkouts = [args.base.resolve(strict=True), Path(__file__).resolve().parents[1]]
    times = [[], []]
    mismatch = False
    with tempfile.TemporaryDirectory() as folder:
        for rnd in range(args.rounds):
            pair = {}
            for idx in ((1, 0) if rnd % 2 else (0, 1)):
                report = Path(folder) / f"{rnd}-{idx}.json"
                subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                                "--src", str(checkouts[idx]), "--report", str(report),
                                *(["--enable-blocks"] if idx and args.cpu_blocks else [])],
                               check=True, stdout=sys.stderr)
                pair[idx] = json.loads(report.read_text(encoding="utf-8"))
                times[idx].append(sum(row["seconds"] for row in pair[idx] if not row["cold"]))
            for ref, new in zip(pair[0], pair[1], strict=True):
                same = all(ref[k] == new[k] for k in ref if k != "seconds")
                mismatch |= not same
                print(json.dumps(dict(round=rnd+1, original=ref, candidate=new, match=same)), flush=True)
    print(json.dumps(dict(median_warm_total=[statistics.median(t) for t in times])))
    if mismatch:
        raise SystemExit("Generated timing, notes or runtime differ")


if __name__ == "__main__":
    main()
