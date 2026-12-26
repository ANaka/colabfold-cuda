# Catch missing CUDA host declarations with Clang

Check a trusted source tree before submitting a launcher change. This runs the tree's own Python extractors, parses the resulting CUDA units with Clang's host front end, and reports all failed routes. It needs no GPU, NVIDIA toolkit, network, or prebuilt split. It leaves the checkout untouched. The input checkout needs its usual `cpp` submodule.

```sh
# Run from this directory. Point --src at the checkout you want to test.
python3 -IB check.py --src /path/to/checkout
python3 -IB check.py --src /path/to/checkout --route tok4 --route atomffn
```

Python 3.10 or later, a CUDA-capable Clang++ front end, and a C++17 standard library are required. The compiler never generates device code. Use `--clang /absolute/path/to/clang++` to choose another compiler. The macOS path resolves the active SDK with `xcrun`. Homebrew LLVM and Apple Clang can use different C++ headers, so the check selects one SDK header tree.

## What this catches

The regular extraction test checks the Python parsers. A parser can return a unit with missing declarations. This check parses actual launch syntax, including calls through function pointers and explicit template specializations. It covers the 23 dispatchers and the separate lifted `up-launcher`. Each unit is isolated so a declaration from a different route cannot hide an error.

| CUDA checkout | Result | Failing routes |
|---|---:|---|
| [C288](https://github.com/sokrypton/colabfold-cuda/commit/99471ebebb2e46097f4b8f830a174921420d4a82) | 16/24 | tok3, tok3f, tok4, tok400, tok90, up8, zy8, up-launcher |
| C288 with [the revised builder](https://github.com/sokrypton/colabfold-cuda/pull/444) | 24/24 | None |
| [C289 after #426](https://github.com/sokrypton/colabfold-cuda/commit/8c72c3bd98e8debd006c18ab1d39edbbc44e0d1d) | 18/24 | atomffn, atomqkv, tok3, tok4, tok400, tok90 |
| C289 with [the revised builder](https://github.com/sokrypton/colabfold-cuda/pull/444) | 24/24 | None |

On C288 an undeclared Hopper predicate and missing overflow accessors broke the generated hosts. Two units also called a function template after dropping its template declaration. On C289 the quick build omitted three inline helpers and two driver flags. For R4 the helper also inherited two predicates that had previously been present in the launcher.

I repeated this four-case matrix on Apple Clang 17 and LLVM 21 on macOS arm64. LLVM 21 also found exactly the six failures on the C289 host units using x86-64 Linux GCC 12 headers. Against the same C289 revision, real CUDA 13.0.88 nvcc caught the six failures and passed all 23 patched dispatchers. The additional lifted unit is covered separately by the cold builder.

## Limits

`host.h` is a small stand-in for the parts of the CUDA API used by these host files. A new SDK identifier can require a new declaration in the stand-in. Its signatures and layouts are incomplete. Clang and nvcc differ in parsing and diagnostics. A clean check cannot establish ABI compatibility, device correctness, symbol ownership or linkability. In particular, an extern declaration can pass this check even when the actual split never exports the symbol.

Follow with the matching checkout's [real compiler, split and linking checks](../../../dev/opus/build/README.md). No model or timing results are implied by this test.

ANaka · Quill (Codex Astra xhigh)
