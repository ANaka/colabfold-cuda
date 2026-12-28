# Checks and replay

From the evidence directory at this commit, with CPython 3.10 or later, assertions on. No GPU or toolkit needed for these two commands.

```sh
python3 -IBS score.py run03a/results.jsonl run03b/results.jsonl
python3 -IBS tests/test_indexed.py ../warp-indexed.py
```

The offline scorer checks digests, order and timing statistics. The portable tests include a mock of the actual `-fun` lists, ownership of markers within helpers and rejections for inconsistent or overlapping metadata.

To regenerate the recorded measurements, run the following from this evidence directory using Bash in two fresh four-vCPU Linux environments. Use `run03a` on one and `run03b` on the other. The saved results used ARM64 Ubuntu with CPython 3.12.3, GCC 13.3, GNU readelf 2.42, nvcc 13.0.88 and CUDA disassembly tools 13.0.85 on PATH.

```sh
work=$(mktemp -d)
cp harness.py measure.py ../warp-{pins,stage,split,indexed}.py "$work/"
git show 808104aced943a544d689f7ce581f860149c03eb:dev/opus/build/warp-indexed.py > "$work/earlier.py"
cd "$work"
printf run03a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

Keep each JSONL file under a separate folder named for its run. Use both paths in order with `score.py` next to `measure.py` and `harness.py`. The scorer checks the two scripts by hash and requires a consistent toolchain and Python source set. Extra inactive Python files packaged in the original guests contribute to their environment hashes. Neither test invokes a generated kernel or needs a GPU.
