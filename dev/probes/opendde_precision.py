"""Verify the Hopper wide triangle input and output selected by OpenDDE with --no-fp8.

Run python3 dev/probes/opendde_precision.py with OpenDDE weights and CUPTI.
Check the executed kernel because confidence alone can miss FP8 dispatch.
"""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def check_output(profile):
    # tinw90's output can be BF16 even when its matrix products use E4M3.
    if re.search(r"\btinw90(?:R)?K<", profile):
        raise SystemExit("OpenDDE ran FP8 triangle input with --no-fp8")
    if "tinw90F16K" in profile:
        input_kernel = "tinw90F16K"
    elif "triInGemmK<384, __nv_bfloat16," in profile:
        input_kernel = "triInGemmK<384, __nv_bfloat16>"
    else:
        raise SystemExit("Missing 16-bit triangle input in profile. Check Hopper and CUPTI availability.")
    kernels = re.findall(r"\b(toutW90(?:Fp8|F16)K<384>)", profile)
    if "toutW90Fp8K<384>" in kernels:
        raise SystemExit("OpenDDE ran FP8 triangle output with --no-fp8")
    if "toutW90F16K<384>" not in kernels:
        raise SystemExit("Missing FP16 triangle output in profile. Check Hopper and CUPTI availability.")
    print(f"OpenDDE --no-fp8 ran {input_kernel} and toutW90F16K<384>")


if __name__ == "__main__":
    msa = ROOT / "fixtures/5caj-a.a3m"
    seq = msa.read_text().splitlines()[1]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "opendde.pdb"
        result = subprocess.run(
            [ROOT / "cf-af3", "--model=opendde", "--fast", "--profile", "--no-fp8",
             f"--out={out}", f"--sequence={seq}", f"--a3m={msa}",
             "--seed=0", "--recycles=10", "--samples=5"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode or not out.is_file():
            raise RuntimeError(result.stdout[-2000:])
        check_output(result.stdout)
