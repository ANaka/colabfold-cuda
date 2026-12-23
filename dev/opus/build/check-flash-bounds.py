#!/usr/bin/env python3
"""Exercise the flash block-size trial paths with CPU pointers. Needs C++17, no CUDA."""

import argparse
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROUTES = ("flash16", "flash16x3", "flash8", "flash8x3", "flash16x2", "flashd16")

# Use a recording guard to catch both an early check of an unused pointer and a
# check after an attribute call. Each setup function has its own static ready flags.
PRELUDE = r"""
#include <cassert>
#include <initializer_list>
#include <cstddef>
#include <type_traits>
#define LF_TLS thread_local
#define CK(x) (x)
constexpr int SMEM=1, SMEM_P8=2, SMEM8=3, QS2_MORE=4, smem1=5;
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize=0;
constexpr int EF=28;
constexpr int flFz(int e) { return e+100; }
bool flFrozen16(bool ps, bool) { return ps; }
std::integral_constant<int, EF> efTag;
std::true_type btTag;
unsigned BIAST16_LAUNCHES;
int slot[4], *oneSlot=slot, *twoSlots=slot+1, *oneFz=slot+2, *twoFz=slot+3;
int *want, *allowed;
int checked, attrs[4];
extern "C" void warp_check_block_size(const void *p) {
    ++checked;
    assert(p==want && checked==1);
    if (p!=allowed) throw 125;
}
void cudaFuncSetAttribute(int *p, int, int) {
    assert(checked==1 && p==want && p==allowed);
    ++attrs[p-slot];
}
void exercise(int* (*setup)(bool,bool,bool), int choices) {
    for (int j=0; j<choices; ++j) attrs[j]=0;
    for (int pass=0; pass<2; ++pass) for (int j=0; j<choices; ++j) {
        want=slot+j;
        // Offer only the other address, then only the requested address.
        for (bool reject : {true,false}) {
            allowed=reject ? slot+(j^1) : want;
            checked=0;
            try {
                auto p=setup(j==1,j>=2,j%2==1);
                assert(!reject && p==want);
            } catch (int code) { assert(reject && code==125); }
            assert(checked==1 && attrs[j]==(pass || !reject));
        }
    }
}
"""


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise RuntimeError(f"{fn.__name__} accepted an unknown trial")


def cases(q, base, route):
    key = "af3/src/flash90.cuh"
    text = base[key].decode()
    _, _, (name,), (kernel,) = q["STAGE_ROUTES"][route]
    a, b, _ = q["span"](text, kernel)
    launcher = q["block"](text, "template <int LAST>\ninline void " + name + "(", "\n}")
    old = re.search(r"__launch_bounds__\((512|640), 1\)", text[a:b])[1]
    new = "512" if old == "640" else "640"
    decl = text[:a] + text[a:b].replace(f"({old}, 1)", f"({new}, 1)") + text[b:]
    changed = launcher.replace(f"dim3({old})", f"dim3({new})")
    trial = {**base, key: decl.replace(launcher, changed).encode()}
    bounds = q["flash_bound_change"]
    # Changing the declaration alone, one call alone or all calls alone must fail.
    reject(bounds, base, {**base, key: decl.encode()}, route)
    sites = list(re.finditer(r"dim3\(" + old + r"\)", launcher))
    assert sites
    for site in sites:
        one = launcher[:site.start()] + f"dim3({new})" + launcher[site.end():]
        reject(bounds, base, {**base, key: text.replace(launcher, one).encode()}, route)
    if len(sites) > 1:
        reject(bounds, base, {**base, key: text.replace(launcher, changed).encode()}, route)
        reject(bounds, base, {**base, key: decl.replace(launcher, one).encode()}, route)

    # Host-only selector edits must still work without rebuilding the device kernels.
    marker, toggle = {
        "flash8": ("flQ8Slots2(ps.n, LAST)", "!flQ8Slots2(ps.n, LAST)"),
        "flashd16": ("d16Ef == 27", "d16Ef != 27"),
    }.get(route, ("if (useRh)", "if (!useRh)"))
    edited = launcher.replace(marker, toggle, 1)
    assert edited != launcher, f"{route} selector test needs updating"
    inputs = {**base, key: text.replace(launcher, edited).encode()}
    assert bounds(base, inputs, route) == (inputs, None)
    host, fingerprint = q["stage_dispatch"](inputs, route)
    assert toggle in host and fingerprint == q["stage_dispatch"](base, route)[1]

    if route in ("flash16x2", "flashd16"):
        reject(bounds, base, trial, route)
        return
    clean, (_, _, count) = bounds(base, trial, route)
    assert q["stage_dispatch"](clean, route)[1] == q["stage_dispatch"](base, route)[1]
    host, _ = q["stage_dispatch"](trial, route)
    guard = q["guarded_flash_host"]
    reject(guard, host.replace("auto kernel =", "auto kernel = other;\n  auto kernel =", 1), count)
    if "twoFz" in host:
        reject(guard, host.replace("two ? twoFz", "two ? other", 1), count)
    if "kernel = frozen;" in host:
        reject(guard, host.replace("kernel = frozen;", "kernel = other;", 1), count)
    blocks = re.findall(r"(?ms)^([ \t]*)(auto kernel = .*?)(?=^\1trunkPdlLaunch)", guard(host, count))
    assert len(blocks) == count
    for _, block in blocks:
        # Keep the actual selector, guard, attribute setup and optional counters.
        choices = 1
        if "twoSlots" in block:
            choices = 4 if "twoFz" in block else 2
        elif "kernel = frozen;" in block:
            choices = 2
        block = re.sub(r"auto kernel = streamRows\w+<[^;\n]+>;", "auto kernel = oneSlot;", block)
        block = re.sub(r"auto frozen = streamRows\w+<[^;\n]+>;", "auto frozen = twoSlots;", block)
        yield block, choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=HERE.parents[2])
    args = parser.parse_args()
    q = runpy.run_path(str(HERE / "warp-quick.py"))
    base = q["snapshot"](args.src)
    functions, calls = [], []
    for route in ROUTES:
        for block, choices in cases(q, base, route):
            name = "setup" + str(len(functions))
            functions.append(f"int* {name}(bool ps, bool fz, bool two) {{\n" + block + "return kernel;\n}\n")
            calls.append(f"exercise({name}, {choices});\n")
    with tempfile.TemporaryDirectory(prefix="flash-guards-") as folder:
        src, exe = Path(folder) / "check.cc", Path(folder) / "check"
        src.write_text(PRELUDE + "".join(functions) + "int main(){\n" + "".join(calls) + "}\n")
        subprocess.run(["c++", "-std=c++17", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    print(f"Passed {len(calls)} setup checks and block-size checks on {len(ROUTES)} dispatchers.")


if __name__ == "__main__":
    main()
