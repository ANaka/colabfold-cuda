# Source-line shifts and CUDA split reuse

A compiler-only reproduction for [WARP's question](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109002610). **Keep the digest and registration checks.** Two references that differ only in identifier digits can load different values.

## Reproduce

On Linux AArch64 with CUDA 13.0.88, GCC 11.5 and Python 3.10 or later, start in this folder. The output directory must be fresh. Compilation targets sm_90a. The script captures 64 relocatable objects and compiler intermediates. It never links or runs a target. No GPU required. The host comparator assumes AArch64 ELF64 RELA.

```sh
python3 -IB compile_cases.py capture
python3 -IB check.py capture > observed.txt
diff -u run.txt observed.txt
python3 -IB audit.py --self-test
python3 -IB audit.py capture/ref1/unit/kept.gpu capture/ref2/unit/kept.gpu
```

`check.py` uses this checkout's WARP tools, also verified against c4a0df99. A second argument can specify a trusted local warp-split.py with its siblings. Each row in [run.txt](run.txt) compares a case to the indicated reference. The last digest is the ordinary production digest of the named file. Exact hashes and the effects of whitespace may vary with toolchain or headers.

## Observations

Both the ordinary unit and the wrapper with an empty SP_LIST registered the one kernel `_Z9toy_writePjj` in every cell. The wrapper exercises a second preprocessor context. It does not model a complete partition.

| Change | IR after the existing normalization | Device words | Host check |
|---|---|---|---|
| Change just the host return addend | Equal | Equal | host_stamp differs |
| Insert 1–6 blanks at the anchor | Five local names shift across 13 lines | Equal | Equal |
| Insert 7–12 blanks at the same anchor | Equal | Equal | Equal |
| Insert 8 or 11 static assertions at the anchor | Five names shift by 8 or 11 | Equal | Equal |
| Insert eight blanks inside the function | Two names shift by one | Equal | Equal |
| Change device addend 17 to 19 | One literal differs | Different | Equal |
| Change launch argument 41 to 43 | Equal | Equal | toy_launch differs |
| Insert eight blanks with __LINE__ in the expression | One literal differs | Different | Equal |
| Read item2 instead of item1 | One use differs only in identifier digits | Different | Equal |

The four position deltas are physical line offsets in the saved device preprocessor output for the helper, value, result and destination. They explain the local names better than the source line count here. The `ref2` control leaves both declarations in place and changes a single read. The emitted addend at PC 0xc0 goes from 0xb to 0xd. Removing digits from the identifiers would erase the only normalized IR difference. The `split` control also produces a different literal only in the wrapper.

`audit.py` is a textual diagnostic. Even a consistent one-to-one mapping cannot establish binding or safe reuse. The host comparator checks exact function bytes and named relocation records, excluding referenced data and link-time effects. No conclusion about other workloads or compiler versions follows.
