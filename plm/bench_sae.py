"""Benchmark SAE inference with or without Atlas annotations and compare outputs across checkouts."""
import argparse
import filecmp
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def run(root, prefix, args):
    infer = [root / "cf-plm", f"--model={args.model}", f"--weights-dir={args.weights_dir}",
             f"--sae={args.sae}", f"--fasta={args.fasta}", f"--out={prefix}"]
    if args.layer is not None:
        infer.append(f"--layer={args.layer}")
    if args.sae_normalize:
        infer.append("--sae-normalize")
    if args.no_fp8:
        infer.append("--no-fp8")
    if args.exact:
        infer.append("--exact")
    annotate = [sys.executable, root / "plm/annotate_sae.py", f"--prefix={prefix}",
                f"--annotations={args.annotations}", f"--top-k={args.top_k or 64}"]
    start = time.perf_counter()
    subprocess.run(infer, check=True)
    split = time.perf_counter()
    if not args.annotations:
        return (split - start,)
    subprocess.run(annotate, check=True)
    end = time.perf_counter()
    return split - start, end - split, end - start


def describe(times):
    labels = ("inference", "annotation", "total")
    return "  ".join(f"{label} {value:.4f}s" for label, value in zip(labels, times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--model", choices=("esmc-300m", "esmc-600m", "esmc-6b"), default="esmc-6b")
    parser.add_argument("--sae", required=True, help="local SAE snapshot")
    parser.add_argument("--layer", type=int)
    parser.add_argument("--sae-normalize", action="store_true")
    parser.add_argument("--no-fp8", action="store_true")
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--annotations", help="official Parquet table for the Atlas 6B SAE, omit for inference only")
    parser.add_argument("--weights-dir", required=True, help="populated tower cache")
    parser.add_argument("--baseline", type=Path, help="another checkout with a built cf-plm")
    parser.add_argument("--top-k", type=int, help="positive features per residue to annotate (default 64)")
    parser.add_argument("--runs", type=int, default=5, help="timed runs after one warmup per checkout")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.top_k is not None and (not args.annotations or not 1 <= args.top_k <= 64):
        parser.error("--top-k requires --annotations and must be between 1 and 64")
    if args.annotations and args.model != "esmc-6b":
        parser.error("--annotations requires the Atlas esmc-6b checkpoint")
    suffixes = ["embeddings.npy", "sae_ids.npy", "sae_values.npy", "ids.txt", "offsets.npy", "sae.json"]
    if args.annotations:
        suffixes.append("features.tsv")
    versions = [("current", ROOT)]
    if args.baseline:
        versions.insert(0, ("baseline", args.baseline.resolve()))
    samples = {name: [] for name, _ in versions}
    # Use the current filesystem for real output I/O. Verify outside the timed regions.
    for trial in range(args.runs + 1):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            work = Path(tmp)
            for name, root in versions:
                times = run(root, work / name, args)
                print(f"{name} {trial or 'warmup'}  {describe(times)}", flush=True)
                if trial:
                    samples[name].append(times)
            if args.baseline:
                for suffix in suffixes:
                    if not filecmp.cmp(work / f"baseline_{suffix}", work / f"current_{suffix}", shallow=False):
                        raise SystemExit(f"outputs differ for {suffix} in trial {trial}")
            versions.reverse()
    for name, results in samples.items():
        print(f"{name} median  {describe(map(median, zip(*results)))}")


if __name__ == "__main__":
    main()
