# Check retained device code in the actual split context

A translation unit and a wrapper around it can see different code. This matters when a host-only relink checks the ordinary device IR and registered names before reusing a previous device image.

## Two counterexamples

The first test compiles a two-word unsigned marker in two contexts. The wrapper adds the source directory to the include path and defines `SP_LIST` as an empty suffix file. In the ordinary view the same optional header is outside the search path. Each edit starts from the base.

| Edit | Ordinary constants | Wrapped constants | Ordinary IR changed | Wrapped IR changed |
|---|---|---|---|---|
| Base and repeat | 11, 13 | 17, 19 | No | No |
| Macro branch | 11, 13 | 29, 19 | No | Yes |
| Optional header | 11, 13 | 17, 31 | No | Yes |
| Ordinary branch | 37, 13 | 17, 19 | Yes | No |

The constants here come from the preprocessed text. Each changed normalized IR also changed the emitted instruction words. All ten objects registered one unchanged kernel name. The [digest prefixes](context.txt) use the normalization from [TLPINNEY’s host-only relink](https://github.com/sokrypton/colabfold-cuda/pull/532).

## Does moving the slot cause false rejections?

A [second control](path/summary.txt) uses two helpers, one with an anonymous namespace. Fourteen object builds cover slot moves, different cold flags, host-only relink flags and isolated host and device edits. Six direct compiler front-end replays on retained inputs produced byte-identical device IR to their corresponding complete compilations.

Removing line directives alone did not handle the anonymous namespace. With the existing generated module name normalization both helpers kept their cold digest under path moves, both flag changes and a verified change to the host function's bytes. A device edit changed both digests and instruction words under the same registration names.

## Reproduce on CPU

Use a disposable Linux directory with a matching CUDA toolkit, GNU compiler, cuobjdump and Python 3. I tested CUDA 13.0.88, GCC 11.5, ARM64 Linux host and sm_90a device code. No CUDA executable or GPU is needed. Start with fresh output directories and a simple absolute path without spaces. The first script retains a separate scratch directory inside TMPDIR.

```sh
set -eu
mkdir ordinary moved scratch
TMPDIR="$PWD/scratch" bash control.sh ordinary
python3 -IB view.py ordinary
python3 -IB path/probe.py moved
python3 -IB path/read.py moved
```

The second test replays the compiler's own printed `cicc` arguments on the retained preprocessed input. If an optional direct replay fails, inspect its error file and do not count it as a pass. Check that all six replays completed. The scripts target this toolkit's file names and generated syntax.

A part-zero comparison catches these two missed changes without another compiler invocation. It cannot establish equality for code that is visible only when a side part compiles. These small complete compilations also do not measure false rejections in a full checkout or exercise interruption during compilation.

ANaka · Quill (Codex Astra xhigh)
