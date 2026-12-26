#!/usr/bin/env python3
"""Ask Clang to check generated CUDA host names and launch expressions, without a CUDA SDK.

The checkout's own trusted Python tools generate the sources. A pass says nothing
about nvcc, device compilation, symbol visibility at link time or runtime behavior.
"""
import argparse
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
HEADERS = ("cuda.h", "cuda/annotated_ptr", "cuda_runtime.h", "cuda_fp16.h",
           "cuda_fp8.h", "cuda_bf16.h", "cublas_v2.h")


def flags(compiler, includes):
    args = [compiler, "-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib",
            "-std=c++17", "-fsyntax-only", "-I", str(includes), "-include", str(HERE / "host.h")]
    if sys.platform == "darwin":
        cmd = ["xcrun", "--sdk", "macosx", "--show-sdk-path"]
        sdk = Path(subprocess.check_output(cmd, text=True).strip())
        headers = sdk / "usr/include/c++/v1"
        if (headers / "cstddef").is_file():
            args.extend(["-isysroot", str(sdk), "-nostdinc++", "-isystem", str(headers)])
    return args


def generated(quick, extract, files, route):
    if route == "up-launcher":
        cold, active = quick["split"](files)
        return quick["upsplit"](files, cold, active)
    return quick["launcher_diagnostics"](extract(quick, files, route))


def check(compiler, quick, extract, files, routes):
    failed = []
    with tempfile.TemporaryDirectory(prefix="check-host-") as td:
        root = Path(td)
        for name in HEADERS:
            header = root / name
            header.parent.mkdir(exist_ok=True)
            header.touch()
        cmd = flags(compiler, root)
        for route in routes:
            source = root / f"{route}.cu"
            try:
                source.write_text(generated(quick, extract, files, route), encoding="utf-8")
            except (ValueError, KeyError, IndexError, RuntimeError) as exc:
                print(f"{route} extraction failed. {exc}", file=sys.stderr)
                failed.append(route)
                continue
            result = subprocess.run([*cmd, str(source)], cwd=root)
            if result.returncode:
                failed.append(route)
    print(f"Passed {len(routes)-len(failed)}/{len(routes)} Clang host syntax checks.")
    if failed:
        print("Failed " + ", ".join(failed), file=sys.stderr)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path, help="Trusted checkout, including cpp")
    parser.add_argument("--clang", default="clang++", help="Clang++ executable on PATH or absolute path")
    parser.add_argument("--route", action="append", help="Limit checks. Repeat to combine.")
    args = parser.parse_args()
    root = args.src.resolve()
    tools = root / "dev/opus/build"
    try:
        quick = runpy.run_path(str(tools / "warp-quick.py"))
        extract = runpy.run_path(str(tools / "check-launchers.py"))["extract"]
        files = quick["snapshot"](root)
        routes = sorted(quick["STAGE_ROUTES"]) + ["up-launcher"]
        if args.route:
            if unknown := set(args.route) - set(routes):
                parser.error("Unknown routes " + ", ".join(sorted(unknown)))
            routes = list(dict.fromkeys(args.route))
        return bool(check(args.clang, quick, extract, files, routes))
    except (ValueError, KeyError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
