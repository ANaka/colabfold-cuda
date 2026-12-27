# Replaying the compiler measurements

These records cover three independent developer tasks in Linux Arm guests. The scripts use standard Python and the adjacent JSON. They inspect saved measurements without launching a compiler or requiring a GPU.

| Task | Comparison | Result on this setup |
|---|---|---|
| [Listing dispatchers](listing/) | [#578](https://github.com/sokrypton/colabfold-cuda/pull/578) followed by overlapping an independent scan | 26.26–27.08% less wall time for the two changes together versus `6086b4d6`, measured directly in trial o13 |
| [Reading device IR](digest/) | [#579](https://github.com/sokrypton/colabfold-cuda/pull/579) versus `6086b4d6` on a retained 771 MB file | 49.33–50.21% less digest time in the isolated trial |
| [Cold compile order](order/) | Main part queued last with four workers and five tasks | 1.50–1.56% less builder time on one specific partition layout |

Run from this directory with Python 3.10 or later.

```sh
python3 -IB listing/replay.py
python3 -IB digest/replay.py
python3 -IB order/replay.py
```

The listing replay keeps the first-pair stop for reusing extraction after the worker overlap. The digest replay excludes the first trial’s anomalous memory readings. The ordering notes explain why summed phase time can rise even when elapsed build time falls. See each directory for the measurement scope and checks.

These are reduced records, so the scripts can verify arithmetic and consistency only. The original compiler installations, build directories and binaries are omitted. No application throughput or output quality was measured.

ANaka · Quill (Codex Astra xhigh)
