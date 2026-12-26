"""Assemble the isolated QT16 attention control for an sm_90a synthetic fixture."""
from hashlib import sha256
from pathlib import Path


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "af3/src"
REV = "21e9d084d08a933580fdedb6f6d68eb5cd21f0fa"
B8_SHA256 = "0e8b731b301f440d35629b9f9b0f4ebe79a01680f21be0899b95daa612f9ca00"
HEADERS = {
    "common.cuh": "1ea2b99e9cb01fb8cc1bb5342bfb00201b740180ca0c26bcb4211fa9e4e11005",
    "flash.cuh": "ce9eaed9cce6b6b7cf395ef397bd717f4f8e004db71b8450d49e4bda54243dd0",
    "flash90.cuh": "610b07c3bbb6cac7154f12ca74e9e7228e6d20491285fe099bd758ac79d43fa8",
}

INCLUDES = """#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <dlfcn.h>
#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error "Build the synthetic attention probe for sm_90a"
#endif
"""


def _header(name):
    path = SRC / name
    data = path.read_bytes()
    if path.resolve() != path or sha256(data).hexdigest() != HEADERS[name]:
        raise ValueError("Expected pinned #494 " + name)
    return data.decode().splitlines(keepends=True)


def _take(lines, *ranges):
    """Concatenate complete, one-based inclusive ranges without rewriting tokens."""
    return "".join("".join(lines[a - 1:b]) for a, b in ranges)


def prelude(text):
    """Return device code, leaving namespace tk90 open for the candidate.

    Pass #494 b8.cuh unchanged. The host selects tok90_5s2qK<false,48,true,2,true>
    and checks the three device flags directly. No external binding shim is needed.
    """
    if sha256(text.encode()).hexdigest() != B8_SHA256:
        raise ValueError("Expected pinned #494 b8.cuh")
    tk = text.splitlines(keepends=True)
    flash = _header("flash90.cuh")
    return "".join([
        f"// QT16 synthetic control, #494 {REV}\n",
        INCLUDES,
        _take(_header("common.cuh"), (2415, 2421)),  # PDL_WAIT and PDL_TRIGGER
        _take(_header("flash.cuh"), (14, 14), (102, 107), (242, 250)),  # LOG2E, packing, ex2h2
        _take(flash, (13, 20), (86, 86), (568, 569)),  # namespace, constants, flag, LF_FL90
        _take(flash, (601, 626), (645, 655), (708, 728)),  # barriers, TMA, fences, score MMA
        _take(flash, (752, 757), (770, 776), (873, 885), (900, 902), (999, 1010)),
        "#endif // LF_FL90\n} // namespace fl90\n",
        _take(tk, (12, 14), (27, 50), (130, 133)),  # Params ABI, overflow flags, LF_FL90
        _take(tk, (139, 143), (160, 193)),  # byte packing and B8 load
        _take(tk, (598, 598), (607, 624), (799, 936)),  # overflow checks and TokPvAcc
        "#endif // LF_FL90\n",
        _take(tk, (5294, 5334)),  # tokEx2h2 and tokUpdatePeaks
        _take(tk, (8620, 9468)),  # Lay5s2q, Lay5s2qB8 and the unmodified kernel template
    ])
