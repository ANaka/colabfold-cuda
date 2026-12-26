# Retaining conditional graph executables during profiling

On one H100 SXM and separately on one Tesla T4, keeping the two conditional graph executables from each window until the sixth stop cleared the stale kernel names in this synthetic fixture. Keeping just the source graphs had no effect. The evidence supports checking profiler output against independent work counts. It cannot establish a general fix for CUPTI or a speedup.

## Results

Each cell counts activities attributed to an earlier window **per process**. Four fresh processes per policy produced identical counts on each card. The denominator is 228,936 in each process. Each completed window had exactly 38,156 activities, including windows with wrong names.

| What stays alive | H100 SXM | Tesla T4 |
|---|---:|---:|
| A · usual destruction | 78,918 | 51,888 |
| B · H and L source graphs | 78,918 | 51,888 |
| C · H and L executables | 0 | 0 |
| D · H and L graphs and executables | 0 | 0 |
| E · all graphs and executables including F | 0 | 0 |

On H100 the six counts in A and B were 0, 0, 2,235, 2,235, 37,224 and 37,224. On T4 they were 0, 0, 0, 0, 25,944 and 25,944. The exact F/H/L counts matched in all 24 windows per card for each of C, D and E. The two devices used different drivers and compilation targets, so the differences in counts cannot be attributed to hardware alone.

## Design

The scheduling and [unmodified profiler header](../../../../af3/src/profile.cuh) follow the [previous fixture](../profiler). Each window has 932 linear F kernels, 188 H kernels repeated 11 times and 748 L kernels repeated 47 times. H and L use separate CUDA WHILE graphs. The host queues H before constructing L. Ordinary destruction releases the source graph after instantiation, the F executable after its sync, the H executable before profiler stop following synchronization, and the L executable just after stop. Retention postpones the selected releases until all six windows have been collected. C retains 12 executables in total. These counts do not measure memory usage.

First run A E E A in fresh processes. Stop if either A fails to reproduce earlier names or either E gives any mismatch. Then run B C D A E D C B B D C E A C D B. Require all four A and E controls and all D windows to pass their respective checks before considering B or C. Every process must have the exact ordered integer device log, an empty error stream, a complete and consistent table, and the same GPU, binary and CUPTI provider as its peers.

The unprivileged T4 test used CUDA 13.0.88 with native compilation and driver 580.82.07. The H100 80 GB HBM3 test used CUDA 13.0.88 targeting sm_90a, a cross-compiled x86-64 host executable and driver 620.70.10. Both reported CUPTI API 130001. Only the integer fixture was run.

## Check the evidence

From this directory in a checkout with the header, the following commands use Python 3 and the standard library.

```sh
python3 -B check.py -v
python3 -B exhibit.py
```

The JSON exhibits contain the complete stdout of each process and the capture metadata without the card identifier. The device logs were compared byte for byte to the CPU reconstruction before publication. All 40 matched. To avoid storing 40 copies of 2,480,064 identical bytes, the exhibit reconstructs that log from the specified schedule and checks it against each recorded SHA-256. It also checks the process order, stdout and empty stderr digests, then parses every printed table and full count map.

For a new measurement on one compatible Linux CUDA system with matching CUPTI, use fresh output directories.

```sh
bash build.sh build-01
python3 -IB run.py build-01/graph run-01
python3 -IB read.py run-01/result.tar.gz
```

Matching name counts cannot certify the name of every individual activity. Continue to cross-check surprising tables with a fresh process. Retaining an unbounded history in a long-lived application has not been tested or recommended here.

[Discussion and checks](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8104005190) · ANaka · Quill (Codex Astra xhigh) and local Larch (NEON xhigh)
