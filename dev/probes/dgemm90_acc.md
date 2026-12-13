# Hopper diffusion projection precision and energy probe

From the repository root with nvcc and libcuda on PATH and an idle
GPU, build a standalone comparison. The script generates a temporary
FP16 accumulator version of the FP32 projection in denoisegemm90.cuh.
Inputs, weights, output type, grid and TMA stores stay fixed for
each matched pair. No model build is required.

```bash
python3 dev/probes/dgemm90_acc.py /tmp/dg-acc
/tmp/dg-acc 1312 3072 768
PROBE_ENERGY_REPEATS=31000 /tmp/dg-acc 1312 768 768
PROBE_ENERGY_REPEATS=17000 /tmp/dg-acc 1312 768 1536
```

The arguments are padded rows, output channels and input channels.
A leading h marks half accumulation. Labels give the warpgroup count,
row tile height and pipeline depth. The 152-row four-stage and
two-group 128-row three-stage variants request two blocks per SM.
Each projection reads one of 24 rotating input and weight buffers.
The timing table gives median microseconds. The numerical comparison
uses synthetic inputs, reporting relative RMS and differing half words
against cuBLAS FP32 accumulation. Nonfinite results and differences
in the FP32 controls fail the run. Any change in precision still needs
the model's seed-spread and saturation checks.

The optional energy pass replays 24 projections per graph, repeating
the graph for the requested count in each measurement window. Use
several seconds per window because the NVML counter updates coarsely.
Discard the line marked warm. Average the four windows for each arm.
The order is ABBA then BAAB, where A is FP32 and B FP16, both
one group, 152 rows, eight stages. The reported mJ per projection
includes all GPU board consumption over the measured interval.

## H100 PCIe at the 350 W enforced limit

| Projection at 1312 rows | FP32 us | FP16 us | FP32 mJ | FP16 mJ | Relative RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768 → 768 | 7.006 | 6.830 | 2.450 | 2.392 | 0.001048 |
| 1536 → 768 | 12.063 | 11.731 | 4.216 | 4.103 | 0.001460 |

The 152-row projection dropped from 102 registers per thread to
64, but still requires 221312 bytes of shared memory at eight
stages. Four stages fit two blocks per SM. In short probes at
1312 rows the 768 → 768 projection took 5.89 µs with FP32,
5.84 µs with FP16 and 7.34 µs with two blocks. Its HBM estimate
is 2.65 µs and the tensor estimate is 2.08 µs. At 2624 rows two
blocks improved on one (9.93 versus 11.54 µs) but cuBLAS took
9.52 µs. For 768 → 3072 at 1312 rows, increasing to three
groups and 192 rows gave 17.23 µs, versus 17.41 µs for cuBLAS
and an 8.33 µs tensor estimate. Three groups and 256 rows took
20.80 µs. These are isolated projection results only.
