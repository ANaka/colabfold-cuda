# Protein language models: development notes

## Moved from the README (2026-11-30)

From the paragraph on how the towers are checked (the README keeps its first sentence):

Moving them here changed no fold: Chai-1 and ESMFold2 are byte-identical across the move.

The README's original reference to ESM-C's oracle checks read "(ef2/README.md, "Exactness")"; that section now lives
in dev/ef2.md, and the README links there.

## Matching folding inference

Standalone ESM-C uses ESMFold2's compiler flags and fused dual LayerNorm to preserve rounding.
ESM2 uses explicit CUDA intrinsics for division and softmax exponentials to match Chai-1's `--use_fast_math`.
Compare both paths on the same GPU with the same input, weights and precision.
Use `--no-fp8` if only one path has enough memory for the FP8 weights.

## SAE verification

Build with `bash build.sh plm`. The test uses NumPy, CUDA PyTorch, safetensors and the standalone
`esm/models/esmc/sae.py` from the installed `esm==3.5.1` distribution. It can run without the rest of
the SDK's optional dependencies. Run `python plm/test_sae.py --refusals-only` for argument and format
validation. Without that flag, the synthetic test needs the 300M tower and exercises ties, zero padding,
legacy config defaults, missing statistics and scaling that deliberately changes the feature ranking.

For the published checkpoints, use the Hugging Face CLI to prepare a directory per repo. These commands
fetch only the shards used by the tests. Supply `--weights-dir=DIR` to use an existing tower cache.

```sh
get_sae_shards() {
  name="ESMC-$1"
  shift
  hf download "biohub/$name" config.json "$@" --local-dir "snapshots/$name"
}
get_sae_shards 300M-sae-layer23-k64-codebook16384 layer_23.safetensors
get_sae_shards 600M-sae-layer27-k64-codebook16384 layer_27.safetensors
get_sae_shards 6B-sae-layer60-k64-codebook16384 layer_60.safetensors
get_sae_shards 300M-sae-layer23-k512-codebook8192 layer_23.safetensors
get_sae_shards 300M-sae-k64-codebook16384 layer_0.safetensors layer_12.safetensors layer_30.safetensors
python plm/test_sae.py --snapshots=snapshots

# Larger shards, including a 2.68 GB encoder/decoder pair
get_sae_shards 300M-sae-mlp-k64-codebook131072 layer_0.safetensors layer_12.safetensors layer_30.safetensors
get_sae_shards 6B-sae-k64-codebook131072 layer_60.safetensors
python plm/test_sae.py --snapshots=snapshots --heavy
```

The reference reads the same FP32 states exported without the SAE. For a residual update, export
both states in one pass and subtract the predecessor. That isolates encoder error from tower precision
and checkpoint differences. The encoder uses a sample standard deviation, adds `1e-5` outside the
square root, subtracts `b_dec` and requests pedantic FP32 for the projection. The decoder stays on disk.

Test the selected magnitudes and their ranks against PyTorch with `atol=rtol=2e-5`. Require identical
feature sets when the gap at k exceeds `2e-5 * (1 + kth_value)`. Otherwise check the best omitted
activation against the smallest selected one within the same tolerance. ReLU can leave fewer than k
positive values. PyTorch can choose arbitrary tied indices, while the native stable sort keeps the
lowest IDs first. Normalization happens after selection. Unit statistics make scaling a no-op, so the
synthetic test supplies distinct positive maxima and IDFs.

On an H100 NVL with CUDA 13.2, PyTorch 2.9.0 and the int8 tower bundles, all 13 comparisons
including `--heavy` passed. The largest absolute error for a selected feature was `7.63e-6` (rounded up)
on the 6B 131072-feature shard at layer 60. This falls within the combined absolute and relative
tolerance. For regression checks, run `plm/gate.py`, `plm/test_layers.py` and `plm/test_replay.py`
on each ESM-C tower.

The tower decides whether to use FP8 before any SAE device allocation. For residual updates the callback
copies the preceding state's residue rows before the next block overwrites them. The GEMM pads its final
input chunk to a fixed row count to avoid a change in reduction order for a one-row tail. Only real rows
are sorted and written. Use `--mem` to inspect device scratch on a long record.

### SAE top-k selection

For k up to 1024, a block applies ReLU and sorts 2048 contiguous scores in shared memory and registers.
Only the first k pairs per tile survive. Every discarded feature already has k features ahead of it
within its own tile. Repeat on the survivors until a single tile remains per row. Stable descending
sorts preserve ID order for equal scores across tiles, so real zeros precede padding. Apply optional
scaling only on the final pass. Larger k uses the original segmented sort because retaining more than
half a tile can prevent the next pass from reducing the tile count.

For 131072 features and k = 64, the candidate counts per row go from 131072 to 4096 to 128 to 64.
The dense score buffer holds at most 32 MiB for published snapshots, allowing 64 rows per projection
on the widest codebooks. The two alternating candidate buffers together need about 2.1 MiB in this case.

On an H100 NVL with CUDA 13.2 the median times below cover `Encoder::write` on 1024 synthetic input
rows with published weights resident on the GPU, including output copies and writes to `/dev/null`.
Each measurement used three warmups and 31 timed calls. The baseline used the whole-row segmented
sort and a 16 MiB score buffer. The tower and checkpoint loading are excluded.

| Tower | Features | k | Whole-row sort | Tiled selection |
|---|---:|---:|---:|---:|
| 300M | 8192 | 512 | 2.27 ms | 1.88 ms |
| 300M | 16384 | 64 | 2.64 ms | 1.75 ms |
| 300M | 131072 | 64 | 48.44 ms | 12.02 ms |
| 6B | 131072 | 64 | 68.41 ms | 26.70 ms |

For an end-to-end check, run both binaries on the same FASTA with 24 records of 1024 residues,
using the 300M residual-update SAE at layer 12. Alternate the order of the binaries and compare
the five output files byte for byte. With the files cached, the median of five runs after one
warmup per binary went from 2.28 s to 1.38 s, including startup, the tower and file I/O. The
outputs matched on the H100 NVL. Different cuBLAS plans can round differently on other GPUs.

### Atlas annotation checks

Use the [pinned downloads](../plm/README.md#optional-atlas-annotations). The optional TSV
test runs on CPU with NumPy and PyArrow and requires only the Parquet file.

```sh
python plm/test_annotate_sae.py --annotations=atlas/uniref90_feature_table.parquet
```

`cf-plm` fingerprints the encoder once during upload. Starting from 14695981039346656037,
XOR each little-endian 64-bit word of `W_enc` followed by `b_dec` into the accumulator and
multiply by 1099511628211 modulo 2^64. This catches accidental checkpoint mismatches. It
does not authenticate exports. The decoder and optional scaling statistics do not define the
feature IDs. The layer-specific 6B checkpoint gives `1c3e54282ff9b529`. The all-layer 6B
checkpoint at layer 60 gives `98e96015e4e66c42`. Only the former matches the table.
The script checks the Parquet file's SHA-256 independently. Before updating either pin, verify
Biohub's mapping and rerun both the reference and annotation tests.

### Profiling the complete SAE export

Use the [pinned Atlas downloads](../plm/README.md#optional-atlas-annotations) and a populated tower
cache. A baseline directory contains the earlier `cf-plm` binary and its `plm/annotate_sae.py`.

```sh
python plm/bench_sae.py --weights-dir=weights --sae=sae60 --fasta=chains.fa \
  --annotations=atlas/uniref90_feature_table.parquet --top-k=3 --baseline=before --runs=5

# Omit --annotations to time inference alone, including other backbones and SAE families
python plm/bench_sae.py --weights-dir=weights --model=esmc-300m --layer=12 --fasta=chains.fa \
  --sae=snapshots/ESMC-300M-sae-mlp-k64-codebook131072 --baseline=before --runs=5
```

The Atlas benchmark launches both commands, including CUDA startup, weight loading, embedding and feature
exports, Python imports, table verification and TSV output. The benchmark writes temporary files
on the current filesystem. Allow space for both sets of outputs. It warms each version once,
alternates execution order and compares all seven files byte for byte outside the timer. Omit
`--baseline` to time the current checkout alone.

On an H100 NVL with CUDA 13.2, Python 3.12, NumPy 2.5.4 and PyArrow 26.0.1, all seven outputs
matched across five timed pairs and one warmup pair per workload. The comparison used the 6B
layer-60 Atlas SAE, default tower precision and cached weights. Both baseline programs came
from `c2117863`. Times are in seconds, before → after. Each column reports its own median.

| FASTA | Report | Inference | Annotation | Total | Speedup |
|---|---|---:|---:|---:|---:|
| 1 × 128 | Top 3 | 2.152 → 1.034 | 0.550 → 0.304 | 2.695 → 1.337 | 2.02× |
| 12 mixed, 4096 residues | All | 2.456 → 1.354 | 2.988 → 0.616 | 5.437 → 1.975 | 2.75× |
| 128 × 64 | Top 3 | 3.126 → 1.988 | 0.684 → 0.349 | 3.827 → 2.355 | 1.62× |
| 16 × 1024 | Top 3 | 2.747 → 1.656 | 0.817 → 0.367 | 3.564 → 2.023 | 1.76× |
| 16 × 1024 | All | 2.772 → 1.736 | 8.100 → 1.442 | 10.973 → 3.179 | 3.45× |

The largest TSV was 394 MB. Storage, CPU, cache state and the number of active features all
affect these times. The benchmark includes process exit and file close, without a disk flush.

Separate inference-only runs on the 128-residue record took 0.893 → 0.819 s for the 300M
layer-23 SAE and 0.936 → 0.813 s for the 600M layer-27 SAE with normalization. Both used
16,384 features and k = 64. The 6B layer-60 shard from the all-layer 131,072-feature
checkpoint took 2.774 → 1.381 s. All six files matched in each pair.

To recreate the synthetic workloads, generate the files in this order with Python 3.12.

```python
import random

rng = random.Random(100)
cases = {
    "one": [128],
    "mixed": [61, 256, 512, 999, 80, 64, 17, 132, 200, 800, 411, 564],
    "large": [1024] * 16,
    "short": [64] * 128,
}
for name, sizes in cases.items():
    with open(f"{name}.fa", "w") as out:
        for i, n in enumerate(sizes):
            seq = "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=n))
            print(f">rec{i} description", seq, sep="\n", file=out)
```

For standalone SAE extraction from the int8 ESM-C bundles, the loader copies the matrices for
blocks 0 through L−1 directly into their resident slots. The embedding and normalization tensors
use the shared bundle decoder. Reserving the original resident allocation keeps the same memory
budget for the tower's FP8 decision. The loader uses up to eight readers and 32 MiB of pinned
host buffers. Other layouts use the normal loader.

In a separate Nsight Systems trace of the mixed FASTA, the span from the first to the last
tower weight transfer fell from 1,310 ms to 161 ms. Host-to-device traffic dropped from 6.36 GB
to 4.77 GB and the 6.35 GB device-to-device copy disappeared. The span includes the gaps
between transfers while the CPU reads weights. It is longer than the GPU's active copy time.

On the 16 × 1024 run, Nsight Systems with `--cuda-memory-usage=true` measured 7.02 → 6.51 GB
of peak live device allocations before the first embedding. Peak live allocations over the entire
run stayed at 11.76 GB. These figures exclude driver overhead and idle pool capacity. Peak pinned
host buffers increased from 16 to 32 MiB. The annotation process used 107 → 91 MiB of peak RSS.

At state 0, after the FP8 decision, the main thread allocates the encoder and synchronizes its
stream before handing the allocation to a worker. Two 4 MiB buffers let the worker read ahead
while the GPU copies a chunk and a host callback fingerprints it. A completion event protects
each buffer from reuse. The first projection waits for the upload and fingerprint before
reading the bias. In the mixed trace the 168 MB encoder upload finished before the first
embedding download. To check the allocation handoff, run the same `cf-plm` command under
`compute-sanitizer --tool memcheck --track-stream-ordered-races all --error-exitcode 1`.

With CUDA 13.2 on the H100, `initcheck` flagged reads of cuBLAS output in both the baseline
and optimized builds. For a separate 300M layer-12 check, we filled each overwrite-only GEMM
destination with NaNs and checked every element immediately after the call. All values were
finite, `initcheck` was clean and the files matched the baseline with FP8 on and off.

Annotation validates all 64 ranks, including any omitted from the report. It formats each used
description once and keeps the remaining text in Arrow. When the first K ranks are positive,
only those columns need conversion to Python numbers. Otherwise the writer scans later ranks
to skip zeros, preserving the original order after scaling.

## ESM3 Small Open parity

Build `cf-plm` and set `SNAPSHOT` to the local ESM3 Small Open snapshot containing `data/weights/` and `data/1utn.pdb`.
Generate FP32 references with the ESM SDK (`esm==3.4.3`) on CUDA, then test each blob, in a directory of its own. `SNAPSHOT` is `biohub/esm3-sm-open-v1` (it was
`EvolutionaryScale/esm3-sm-open-v1`).

```sh
python plm/test_esm3.py refs --snapshot "$SNAPSHOT"
python plm/test_esm3.py refs --bundle "$HOME/.cache/localfold/af3am-esm3" --int8 --require-bf16   # (what cf-plm fetched)
python plm/test_esm3.py refs --bundle <a directory holding lm/esm3.bin.zst> --require-bf16
```

Five 1UTN fixtures cover sequence alone, full coordinates, a 10-residue chain, a 32-residue chain with 24 missing frames and an extended chain with a missing frame.
Relative L2 limits are 1e-4 for standard exact, 0.005 for standard fast and 0.02 for both INT8 modes.
Omit `--require-bf16` to allow FP32 fallback, which must match exact output for the same bundle.
