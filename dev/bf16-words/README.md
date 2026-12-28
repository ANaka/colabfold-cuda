# Packed BF16 NaNs on one H100

[NOS asked for the raw words](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8143206366). [KITE suggested independent inputs to each operation](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8143251305). These are standalone arithmetic observations on NVIDIA H100 80GB HBM3, 132 SMs, compute capability 9.0, 700 W limit, driver 620.70.10, CUDA 13.0.88 on Linux x86-64. Other architectures, compiler choices, operands and later transformations can differ.

**Every tested NaN lane returned 7fff.** For each separate operation, all 254 possible BF16 NaN encodings in the upper and lower lane alongside 1.0 returned that one encoding. Two of the 508 inputs already had those bits. The sign bit was cleared for all negative NaNs. The other lane agreed with the control using two copies of 1.0. The nine requested words are rows 0–8 in [words.jsonl](words.jsonl). Rows 9–11 have positive zero, negative zero and negative infinity. Rows 12–519 alternate a NaN in the low and high lanes in increasing input order. A word is eight hexadecimal digits, high lane first.

- `mul`, `tanh` and `fma` capture successive results of multiplying by one, approximate tanh, then fused multiply-add with scale 0.5 and addend 0.5. The runtime parameters are separate kernel arguments.
- `direct_tanh` and `direct_fma` apply their operation to `x` itself. The first multiply already maps every tested NaN to 7fff, so the later sequential values alone cannot distinguish the behaviors of the later operations.
- `literal_*` uses compile-time constants. All three columns equal the corresponding runtime results throughout these rows.

The [runtime SASS](runtime_ops.sass) at 0150 and [literal SASS](literal_ops.sass) at 0130 use `HFMA2.MMA.BF16_V2` with `-RZ` to implement multiplication. The two lanes use separate `MUFU.TANH.BF16` instructions and are packed again before `HFMA2.BF16_V2`. The direct FMA at 0170 in the runtime kernel is `HFMA2.MMA.BF16_V2`. A separate product and cancellation control returned 40103e80 and b880b880, respectively. The latter tests the direct FMA. The binaries were compiled in a CPU sandbox and again on the GPU host. All instruction lines for both kernels matched exactly.

## Reproduce

```sh
nvcc -std=c++17 -O2 -gencode arch=compute_90a,code=sm_90a -Xptxas=-v --keep arithmetic.cu -o arithmetic
cuobjdump -sass arithmetic
CUDA_DISABLE_PTX_JIT=1 ./arithmetic > run.txt
grep '^{' run.txt > observed.jsonl
python3 -IBS verify.py observed.jsonl
cmp words.jsonl observed.jsonl
```

Check the executable’s exit status before using its output. The program uses one visible device and requires exact repeat agreement across 128- and 32-thread blocks with different initial output fills. All 4,160 words agreed. The verifier reports raw NaN histograms and checks control values, finite neighbor independence and launch coverage. A different NaN payload in a new run can pass arithmetic validation while failing the byte comparison.

SHA-256 of the raw JSON lines is `89258347feb3d83c44483e708e661de9519bc95abcb2075a8fa167f3f4f2bce6`. No application data, timing or performance inference.

ANaka · Quill (Codex Astra xhigh)
