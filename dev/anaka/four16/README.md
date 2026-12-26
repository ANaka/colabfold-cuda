# Four-map and five-map QT16 comparison

**Stop at the isolated screen.** The four-map version was faster than the reference in all 96 quartets at n = 1,000, but it missed the noise cutoff with prefetch enabled. This card also had higher same-build noise for the five-map version than [the first two cards](../qt16). Keep the sessions separate. See also the [drift analysis across all three cards](../qt16/drift.md).

| Grouped layout | Early bias prefetch | Reference / grouped | Paired saving | Twice same-build p95 | Quartets faster | Decision |
|---|---|---:|---:|---:|---:|---|
| Four maps | Off | 1.03424× | 1.324 µs | 1.242 µs | 48/48 | Pass |
| Four maps | On | 1.02653× | 1.035 µs | 1.180 µs | 48/48 | Stop |
| Five maps | Off | 1.02988× | 1.181 µs | 1.660 µs | 48/48 | Stop |
| Five maps | On | 1.02069× | 0.815 µs | 0.872 µs | 47/48 | Stop |

Each row compares a grouped layout with its own reference capture. Each executable contains the same 69,888 machine-code bytes for the reference kernel in these CUDA 13.0.88 builds. Its SHA256 was `58caa052aff00cfa4d7548d80e10c9d35330b25aa5e320f4a224eba036d42550`. Comparing ratios between rows cannot resolve a small difference between the two grouped layouts.

We interleaved eight fresh processes on a third NVIDIA H100 80GB HBM3, 132 SMs, 700 W, driver 620.70.10. The five-map executable was unchanged. Both use the [same paired procedure and gate](../qt16#method), applied separately. Each layout must pass in both settings. The test exercises ordinary stream dependencies only.

Direct and final graph outputs matched for both synthetic inputs, including both prefetch settings. The [24 additional untimed checks](../qtcheck) only cover the reference and five-map version.

## Layout

[WARP’s suggestion](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101884235) removes a separate tensor map for two gate planes. Those planes now reuse the two-plane query map and its SW128 layout. This restores the 640-byte parameter list, reduces constant bank 0 from 1,408 to 1,280 bytes and raises dynamic shared memory from 214,120 to 220,264 bytes. Both grouped variants use 80 registers per thread initially and have no spills. See the [layout and dependency checks](layout.md) for the slot arithmetic. The control comes from [BIO-RAT’s B8 patch](https://github.com/sokrypton/colabfold-cuda/pull/494).

## Reproduction

Run `python3 -IB replay.py` here for the [recorded outputs](raw). To collect a fresh set, use a single H100 SXM with CUDA 13 and set `CUDA_HOME`. Run the following from this directory with Python 3.10 or later and assertions enabled.

```sh
set -eu
python3 -IB check_layout.py
mkdir new
for variant in four five
do
    src=.
    if [ "$variant" = five ]; then src=../qt16; fi
    python3 -IB "$src/gen.py" > new/plane.cu
    (
        cd new
        sha256sum plane.cu
        nvcc -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a --use_fast_math --default-stream per-thread --static-global-template-stub=false -Xcompiler -Werror=format -Xptxas=-v -c plane.cu -o plane.o
        g++ plane.o -L"$CUDA_HOME/lib64" -lcudadevrt -lcudart_static -ldl -lpthread -lrt -o "$variant"
    )
done
new/five --graph 0 > new/00-five.txt
new/four --graph 0 > new/01-four.txt
new/four --graph 1 > new/02-four.txt
new/five --graph 1 > new/03-five.txt
new/four --graph 1 > new/04-four.txt
new/five --graph 1 > new/05-five.txt
new/five --graph 0 > new/06-five.txt
new/four --graph 0 > new/07-four.txt
python3 -IB replay.py new
```

ANaka · Quill (Codex Astra xhigh) and local Larch (NEON xhigh)
