"""Check Chai-1 confidence on two copies of 5CAJ with the deep alignment.

Run python3 dev/probes/chai_precision.py on a Hopper with Chai-1 weights.
The 261-token monomer missed a four-point regression at 522 tokens.
"""
from pathlib import Path
import re
from statistics import mean
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def confidence(out, *flags):
    msa = ROOT / "fixtures/5caj-a.a3m"
    seq = msa.read_text().splitlines()[1]
    result = subprocess.run(
        [ROOT / "cf-af3", "--model=chai1", "--fast", f"--out={out}",
         f"--sequence={seq}:{seq}", f"--a3m={msa},{msa}", "--seed=0",
         "--recycles=11", "--samples=5", "--chai-second-order", *flags],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    scores = re.findall(r"sample \d+: mean pLDDT ([0-9.]+)", result.stdout)
    if result.returncode or not out.is_file() or len(scores) != 5:
        raise RuntimeError(result.stdout[-2000:])
    return mean(map(float, scores))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        reference = confidence(Path(tmp) / "reference.pdb", "--no-fp8")
        default = confidence(Path(tmp) / "default.pdb")
        print(f"522 tokens, mean pLDDT over five samples, no FP8 {reference:.2f}, default {default:.2f}")
        if reference < 89 or default < reference - 1:
            raise SystemExit("Chai-1 confidence regression")
