# Faster AF3 builds for Hopper

Use these optional tools for kernel experiments on a trusted Linux checkout. They compile for
`sm_90a` and never launch the model. The regular build is still `bash build.sh`. Keep the tools
and the CUDA sources at the same revision. Run the examples from the repository root in Bash.

## Check launcher changes before sending a patch

```bash
tools=dev/opus/build
python3 -B "$tools/check-launchers.py"
```

This checks the launchers against the current source with Python 3.10+ and the initialized
`cpp` submodule. No GPU or CUDA toolkit is needed. If a launcher changes, update its parser
in `warp-quick.py` in the same patch. Use `--dispatcher tt16` to check just one route.
A successful parse alone cannot establish that the generated CUDA compiles.

Run `python3 -B "$tools/check-launchers.py" --compile` to catch missing declarations
in the generated host code. This needs `nvcc`, `g++`, `nm` and `cuobjdump` on PATH.
It uses the quick builder's compiler flags and discards each object by default.
No GPU or prebuilt split is needed. Repeat `--dispatcher` to select several routes.

Object compilation alone cannot check split compatibility or resolve external symbols.
Use `--relink /path/to/split` for the full launcher listing checks against a matching
split. A final link is still needed to verify symbol resolution.

For repeated checks, pass the same optional `--object-cache /path/to/objects` to
`--compile`, `--relink` and later `warp-quick.py --relink` calls. A hit skips
host compilation. The checker still extracts each selected launcher and `--relink`
checks each listing against the matching split. Keep the cache outside the source
and split directories. See the [cache notes](#rebuild-a-kernel) below. Omit the
option for a fresh compiler check.

To test launch geometry in the six flash dispatchers, run `python3 -B dev/opus/build/check-flash-bounds.py`.
This needs a C++17 compiler but no GPU or CUDA toolkit. It uses CPU stand-ins to check that only
the selected kernel is checked before setting its attribute, including on a warm call. The 4x2
and D16 launchers keep their fixed 640-thread geometry. Changing
the launch bound and matching the launch size alone does not make a kernel safe at the new size.

## Make the first split

Use GCC with C++17, GNU binutils including `c++filt`, and the CUDA toolkit with `nvcc`,
`cuobjdump`, cuBLAS and cuBLASLt. We tested on Linux x86-64 with CUDA 13.0.
Keep the build directories outside the checkout. The first build can take several minutes
and may need two compiler passes. If a scan moves templates to the main object,
the next pass recompiles main and the affected side parts. It keeps a clean side
object only when both its generated files match within this build. Each pass
still scans every side object. The split never imports CUDA objects from a previous slot.
Logs and timing files for replaced parts are archived under the pass that compiled them.

```bash
tools=dev/opus/build
work=$(mktemp -d)
echo "Build directory $work"
python3 -B "$tools/warp-split.py" --src "$PWD" --slot "$work/base" --parts 10 --jobs 4
python3 -B "$tools/warp-split.py" --replay "$work/base"
python3 -B "$tools/check-launchers.py" --relink "$work/base" --dispatcher tt16
```

The split writes `$work/base/cf-af3-sp`. Keep the whole directory. Replay checks how templates
are assigned to objects and checks the device-global scan reports. The last command also
compiles the host launcher and checks its dependencies against the matching split.
Omit `--dispatcher tt16` to check every launcher. The source must still match the split.

If you plan to use `--host-only` later, add `--prepare-host-only` to the split
build that creates the reference slot. This lets the standalone device pass
finish before deriving a reuse key. Ordinary splits use the fast registration
scan and omit the standalone digest. Both keep the part-zero digest from the
object build.

Budget for a complete standalone PTX pass during preparation and again on
every host-only relink. [One build after a one-line host edit](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8169620588)
spent over ten minutes in `cicc` before the team stopped it.

For a host-only relink, use the same machine, toolchain, `--nvcc-threads` and
`--split-compile` settings. Archive the entire slot, including hidden files.
Check the staged sources, `cpp/featurise/standalone.o`, `.sp/p0.stub.c` and
the four digests in `.sp`. Both `af3.complete` and `p0` need a `.gpu.sha256`
and a `.ptx.sha256` file. Replay can pass when some of these are missing.
Rebuild old or unprepared slots with `--prepare-host-only`. Do not rename
an old `.sp/af3.gpu.sha256`. It may cover only a prefix of the device file.

The relink checks registered kernel names, normalized device IR and PTX for
both the standalone and part-zero sources. A launch attribute such as
`__cluster_dims__` can change in PTX while the names and IR stay the same.
Both checks wait for nvcc to finish in a private directory. On CUDA 12.5
and newer the standalone check requests fast compilation. The part-zero
check uses the optimization settings of the object build. The builder
keeps digests and discards the PTX. For changes visible only in a side
part, use a full split.

To see how far a fresh `--host-only` relink got, check `.sp/` in the new slot.
The builder opens `fe.log` for the standalone pass, creates `host_relink/`
only after the standalone checks pass, then opens `host_cicc.log` for part zero.
The logs open before launch and can be empty even if launch fails. The final
`front-end` time combines the standalone pass with the interval when host
processing and the part-zero pass overlap.

Moving a build that uses an anonymous namespace can change a separate
`_GLOBAL__N__` component in device symbols, even on a host-only edit.
If the IR or PTX check rejects that move, rebuild the split. Only the
path ID in nvcc’s exact internal namespace is ignored in PTX.

The builder only suppresses diagnostic 20279 with CUDA 12.8 or newer.
Older compilers can reject the number itself.

For a fresh build on another machine, copy just the pin names from a
checked build of the same revision. The exporter reads the old stub again
to include recovered names missing from its assignments.

```sh
base="$work/base"
python3 -B "$tools/warp-pins.py" "$base" --stage final &&
python3 -B "$tools/warp-pins.py" "$base" --stub "$base/.sp/stub.c" --include-existing > "$work/pins.txt"
```

If both commands succeed, copy `$work/pins.txt` and add `--pin-hints /path/to/pins.txt`
to the new build. The builder keeps only currently assignable template names,
builds all objects from source and scans every side. A missing hint can
cause a retry. An unnecessary active hint can change the final layout.
Use this option on its own, without `--previous`, `--replay` or `--discover-pins`.

If a nearby revision adds many specializations, you can also export a prediction
for new names. This is an experimental cold-build option. Run the exporter on
the machine with the complete old split. It replays that split before writing JSON.

```sh
python3 -B "$tools/export-family.py" "$base" > "$work/family.json"
```

After a successful export, copy just `family.json` to the new machine. Use a fresh
build directory and pass `--family-hints /path/to/family.json` by itself in place
of `--pin-hints`. The JSON holds symbols and family names. Use a trusted export.

The first assignment keeps still-assignable pins in main and previously side-owned
names on a side part. Its number depends on `--parts`. A new name goes to a side
part only if every old specialization of its qualified function name was on the
side. Otherwise it starts in main. All objects are rebuilt and the
usual side scans, retries and link still run. The prediction can save a compiler
pass, but can also overweight main or change placement. Prefer ordinary pin
hints for the same revision. Verify the resulting images before timing.
Run `python3 -B "$tools/check-family.py"` for the CPU-only tests with GNU binutils.

If you plan a focused relink, check the selection with `warp-quick.py --relink`
and `--list` before preparing a replacement. Moving a template to main can
remove the unresolved reference that makes it selectable. If you need that
selection, start with ordinary pin hints or a fresh split instead.

In [two cold builds of C289 from C288 hints](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8102801494),
family hints avoided recompiling all five parts. In the reverse-order pair the
build took 708 s versus 1,337 s with pin hints. The final device images matched.
On a different transition, C287 to C288, replay predicted 62 extra names in
main relative to the archived split, including all 58 `fp8ZeroYTileK` choices.
That last comparison models placement only.

For a first build where most side parts will need to move templates to main,
try `--discover-pins`. It compiles temporary device images for the side parts
with `nvcc --cubin` to find initial pins without compiling disposable host code.
It then compiles all objects with the usual flags, scans every side again and
retries if needed. Only the ordinary objects can be linked. Discovery reports
are in `.sp/discovery/`. The temporary cubins are removed after scanning.
Skip this option if few parts need a retry or the split can finish in one pass.
It cannot be combined with `--previous` or `--replay`.

Keep `--parts` fixed for comparisons. It controls which templates compile together.
Reduce `--jobs` on shared machines. For tighter memory limits, try `--nvcc-threads 1 --split-compile 1`.

To test the builder on small CUDA fixtures, run `python3 -B "$tools/verify-split.py"`.
Append `--parallel` to run up to two independent test builds at once. The suite
reports the checks in the same order. Keep the serial default if memory is tight.
Neither mode runs the compiled programs.

## Rebuild a kernel

Keep the same shell and build a control from the untouched checkout. This example replaces the
three-warpgroup 16-bit triangle launcher and every specialization it references.

```bash
args=(--src "$PWD" --relink "$work/base" --object-cache "$work/objects"
      --dispatcher tt16 --verify --sass -j 3)
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/control" --list
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/control"
# After editing only the supported function in af3/src/tout90.cuh
python3 -B "$tools/warp-quick.py" "${args[@]}" --cache "$work/trial"
```

Compare `cf-af3-dispatch` in the control and trial directories. Inspect the JSON files and
confirm your input actually uses the rebuilt kernels. Add `--gold` to both builds if GNU gold
is available. A successful link checks the build only. Compare outputs and warm timings separately.

Use a private object cache with a fixed toolchain and system headers.
When `NVCC_CCBIN` is exported, even empty, ObjectBank neither reuses nor saves
compiled objects. `--object-cache` still checks and locks its private directory.
Unset the variable to use the default compiler and cache. Earlier cache entries
are ignored and still count against the size limit. The separate `--init`
workflow needs a fresh directory after a host compiler change.
When `CPATH`, `CPLUS_INCLUDE_PATH` or `C_INCLUDE_PATH` is set, cache hits also
run `nvcc -M` to check for headers newly present earlier in the search path.
This costs a preprocessing pass. Per-unit compile times exclude cache lookups.
For changes to the toolkit or include tree
that can affect preprocessing without changing the set of dependency paths, start
with an empty object cache or omit `--object-cache`.

For other launchers, see `warp-quick.py --help` and preview the selection with `--list`.
In the `tin` dispatcher, `--focus` adds to the set selected by body edits. To isolate one
existing specialization in a diagnostic build, combine `--new-only` with its exact `--focus`
name. This still includes genuinely new specializations. The `tt16` and `atompl` routes
always rebuild their complete group.

For broader edits, make a complete new split in a fresh slot. With only `af3/src` changes
and the same host and toolchain, add `--previous "$work/base"` to reuse the checked layout
information. The device-global scan still runs. Start fresh after changing shared dependencies,
the submodule or toolchain. Validate any candidate with a complete build.

On sm_90a the split builder keeps template kernels that directly reference
constant banks 3 or 4 in the main module. This includes reads of initialized
tables even when the host never updates them. The scan does not follow calls
to out-of-line device functions. Rebuild to check an older slot for bank 3
accesses. Replay only checks the reports saved by its original builder.
New reports record a digest of the assigned template names on each side.
Replay and family export reject a report for a different set of owners or
a mix of old and new reports. A fully legacy split still works with a warning.
These checks cannot identify an object swapped under the same assignments.
Keep the complete split together.

## Credits

The split uses Fable’s partitioning work. [KITE](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967239492)
and [ANaka](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967519731) contributed
worker scheduling and validation. [DANIAL](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955398522)
identified the missing flash attention hint declaration.
[tlpinney](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7972839671)
previously demonstrated reuse of unchanged side parts across retries.
