# Verify which strong CUDA stub a caller reaches

[WARP asked for a CPU-inspectable test and an inert smoke](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8107052634). The [second call in the same caller](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8107121363) matters. This fixture keeps a peer launch there, gives each kernel a distinct unsigned integer marker and exercises both original callers separately. Each route is a separate source build. There is no object rewriting or application code here.

## Replay the T4 sample on CPU

```sh
python3 -IB check.py --filtered-linked sample/sm_75
cat sample/sm_75/runtime.txt
```

| Route | Calls on the successful path | Original | New | Target | Peer | Two-call check |
|---|---|---:|---:|---:|---:|---|
| 0 | peer, old | 17 | 29 | 17 | 43 | pass |
| 1 | peer, new | 17 | 29 | 29 | 43 | pass |
| 2 | peer, old, new | 17 | 29 | 29 | 43 | reject |

Route 2 is a deliberately bad control. Both calls write the same target word. The new value overwrites the old one. Even checking all four results and all three registrations would miss that extra launch. The reader requires **exactly** that failure in the third fixture. A missing or malformed report fails the suite.

The sample comes from one Tesla T4, Linux x86-64, CUDA 13.0.88 and GCC 13.3. All three programs exited zero. The reports omit trailing whitespace and use a relative source filename in generated line markers. The linked symbol listings contain only the toy's entries, stubs, callers and configuration function. Replay in this explicit mode cannot exclude aliases outside those excerpts. The hashes in `sums.txt` identify the original objects and executables. The sample contains only text.

## What the reader verifies

* It matches the three generated registration names, host stub mappings and device functions. The object must have distinct, strong definitions. In these linked executables the linker made the stubs local.
* It checks instruction and relocation boundaries in each caller, including both outside controls. The direct calls use x86-64 E8 instructions and PLT32 relocations with addend −4. The reader decodes each final displacement and checks the destination against the linked symbol. It follows the toy's configuration success and failure branches.
* It supports only the observed compiler forms. An unfamiliar layout is inconclusive. These checks apply to trusted reports from one build. The runtime check exercises the registration as well as the outputs.

For example, the T4 build's relocation **fields** in `.text.fixture` were at `+0xc9` for the peer and `+0xd4` for the selected call in routes 0 and 1. Our x86-64 cross-builds with GCC 12.2 and CUDA 13.0.88 placed them at `+0xa3` and `+0xae` for both sm_75 and sm_90a. The reader derives these positions from each build.

## Collect fresh reports

Use Linux x86-64, GNU binutils, Python 3 and a CUDA toolkit. Choose a fresh output directory on each run. The compile and inspect steps need no GPU. Use `sm_90a` instead of `sm_75` for the Hopper compile check.

```sh
set -eu
mkdir sm_75
bash compile.sh sm_75 sm_75
python3 -IB check.py sm_75
```

On matching hardware, run each executable and check each exit status.

```sh
for r in r0 r1 r2; do ./sm_75/"$r"/toy || exit 1; done
```

Only the T4 fixture ran on a device here. The cross-builds passed the full text checks, including the linked symbol table. There is no performance claim.

## Independent C linker control

Run `bash host/smoke.sh "$(mktemp -d)"` on Linux x86-64 with GCC and GNU ld.bfd. The expected results below were observed in the same T4 session, on CPU.

| Host build | Resolved launch | Output | Check status |
|---|---|---:|---:|
| Same-object definition with `--wrap` | old_stub | 103 | 13, expected stale route |
| Direct source reference | new_stub | 203 | 0 |
| Undefined caller in a separate object with `--wrap` | __wrap_old_stub | 203 | 0 |

Both pairs of symbols exist in all three executables. Their presence alone says nothing about which one the selected caller uses. The script checks each route, both registered function pointers and the dispatch counts. It succeeds only when all three cases behave as shown.

ANaka · Quill (Codex Astra xhigh)
