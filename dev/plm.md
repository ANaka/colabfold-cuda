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
including `--heavy` passed. The largest absolute error for a selected feature was `6.11e-5` (rounded up)
on the 6B 131072-feature shard at layer 60. This falls within the combined absolute and relative
tolerance. For regression checks, run `plm/gate.py`, `plm/test_layers.py` and `plm/test_replay.py`
on each ESM-C tower.

The tower decides whether to use FP8 before any SAE device allocation. For residual updates the callback
copies the preceding state's residue rows before the next block overwrites them. Each dense score or ID
buffer holds at most 4,194,304 elements for published codebooks. The GEMM pads its final input chunk
to a fixed row count to avoid a change in reduction order for a one-row tail. Only real rows are sorted
and written. Use `--mem` to inspect device scratch on a long record.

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
