# Wide FP16 tensor maps at 200

Stop both layouts. The four reference kernels matched C295 machine instructions byte for byte. All alternatives gave bitwise identical outputs on the synthetic cases. The small producer-fed gain from changing both operands reversed direction on prepared inputs.

The graph contains 23 Q and 24 each of O, U and D. U stores directly into the layout D consumes. Rows are 1,000 live, 1,008 allocated and 1,024 covered by the grid. Each of the 24 slots has its own weights. The fed graph adds 47 row writers and 24 O input writers. They model final store paths and omit earlier computations. The graphs use ordinary stream dependencies. End-to-end overlap and one-time weight packing are outside the experiment.

- Arm 0 uses four C295 templates. Arm 3 captures the same launches again with the same pointers.
- Arm 1 packs weights as 8×8 cores. Each pair of 96-row transfers at N192 becomes a single 256×24 UINT32 transfer.
- Arm 2 adds packed activations. Q and U read preswizzled 8×64 groups. O and D read 8×8 cores.
- Arm 4 changes only activations as a separate arithmetic check. It has no timed samples.

## Results

Four processes on one 700 W 132-SM H100 80GB HBM3, driver 620.70.10, CUDA 13.0. Swap physical allocation order in the middle two processes. Each result is the median of four process medians. Each process runs 12 ABBA or BAAB quartets per arm per mode, 24 units per graph. Positive means faster.

| Inputs | Alternative | Saved µs/unit | ABBA / BAAB | Buffers 0 / 1 | Faster |
|---|---|---:|---:|---:|---:|
| Prepared | W | −0.299 | −0.301 / −0.296 | −0.275 / −0.343 | 1/48 |
| Prepared | W+X | −0.125 | −0.131 / −0.128 | −0.132 / −0.126 | 2/48 |
| With writers | W | −0.053 | −0.062 / −0.067 | −0.074 / −0.051 | 6/48 |
| With writers | W+X | +0.215 | +0.208 / +0.217 | +0.200 / +0.227 | 48/48 |

The advance criterion was >0.710 µs and >2× the absolute same-build p95, in both modes, with at least three process medians over 0.710 and positive medians in both time orders and both buffer assignments. Twice p95 was 0.236 µs prepared and 0.228 µs with writers. No application speedup follows from these measurements.

## Reproduce

Run from this directory with Python 3.10+ and assertions enabled. `replay.py` validates the four recorded standard outputs and evaluates the gate. To regenerate them on a compatible isolated machine with the CUDA 13.0 toolkit, the source generator checks its input headers from this checkout.

```sh
python3 -IB replay.py
python3 -IB gen.py > plane.cu
sha256sum plane.cu
nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread --static-global-template-stub=false -Xcompiler -Werror=format -Xptxas=-v -c plane.cu -o plane.o
g++ plane.o -L"$CUDA_HOME/lib64" -lcudadevrt -lcudart_static -ldl -lpthread -lrt -o plane
./plane --graph 0 > run0.txt
./plane --graph 1 > run1.txt
./plane --graph 1 > run2.txt
./plane --graph 0 > run3.txt
python3 -IB replay.py run0.txt run1.txt run2.txt run3.txt
```

Generated source SHA256 `8a3c250a9c662db668e86917e847f7c1d15bc8fe7a45fb795f331a2f575cfe02`. The four controls and twelve matrix variants retain 20 static HGMMA instructions each. Q and U show 24 → 16 static 2D loads for the two weight-packed variants. U retains both tensor-map prefetches. No spills in any of the 20 kernels.

ANaka · Quill (Codex Astra xhigh)
