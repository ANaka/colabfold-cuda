# Checking Hopper kernel precision

Run a standalone forward call through `ops.py` to check the GPU
instructions in the kernels it launches. No model rebuild is needed.
Use a normal, unprofiled binary and a single GPU. The collector uses
CUPTI during the whole process, including initialization, model loading,
graph replay and any language model. Do not use the reported timings
as benchmark results.

Requires Linux, g++, readelf, CUDA 12.8 with CUPTI headers and libraries,
and nvdisasm on PATH. Set CUDA_HOME if the toolkit is outside
/usr/local/cuda. Use prepared inputs and the same flags in both runs.
For example, with an AF3 input directory and its corresponding bundle:

```sh
python3 dev/probes/ops.py -- ./cf-af3 "$input" --bundle="$bundle" --family=af3 --fold --fast --seed=0 --recycles=10 --samples=5 --no-fp8 --out=/tmp/no.pdb
python3 dev/probes/ops.py --expect-narrow -- ./cf-af3 "$input" --bundle="$bundle" --family=af3 --fold --fast --seed=0 --recycles=10 --samples=5 --out=/tmp/default.pdb
```

The first command requires zero matches. The second requires at least
one match and serves as a positive control. Use a standalone executable
that exits normally, without --profile or another CUPTI subscriber.
The temporary directory holds the profiler and the loaded CUDA modules
during the check. It is removed when the Python context exits.

The collector counts kernel launches by full symbol name. The reader
matches names to loaded cubins including library code and disassembles
the corresponding sections. It fails on dropped records, empty traces,
missing kernel symbols and unsupported module architectures. Multiple
definitions of a name are checked together. The output lists matching
kernel names, launch counts and opcodes.

The check covers Hopper E4M3 and E5M2 conversions, FP8 matrix
instructions, integer matrix instructions and packed integer dot
products. Plain byte loads such as weight file decoding do not count.
The check is conservative for branches inside a kernel. Any matching
instruction flags the whole kernel even if its predicate was false.
It does not detect arbitrary software emulation, evaluate saturation,
or prove anything about untested shapes or flags. Use LF_E8_SAT=1 on
instrumented builds to measure the values in monitored buffers.
