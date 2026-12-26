# Can a duplicate launch hide a missing call?

Yes. In this synthetic T4 run, all four groups had the same kernel name and four launches. Checking launch geometry caught one of three deliberate substitutions. Checking the integer outputs caught all three.

The question came from [AZML-NEON’s suggestion to match each expected call once](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8106008995).

Run `python3 -B replay.py` here. Replay needs only the Python standard library and the two CSV files. The CUDA source is included for inspection.

| Observed group | Name and count | Grid and block counts | Decoded argument counts |
|---|---|---|---|
| ABCD control | Pass | Pass | Pass |
| ABBD replaces C with B | Pass | Fail | Fail |
| AACD replaces B with A | Pass | Pass | Fail |
| ABCC replaces D with C | Pass | Pass | Fail |

Every column compares a group against the expected ABCD inventory, counting repeats. A is (65535, 1), B is (65536, 1), C is (131072, 1) and D is (131072, 2). Each pair gives the active length and increment. A and B differ by one active thread within the same grid. C and D differ only in the increment.

Each launch uses 256 threads per block and writes index plus increment into a separate buffer. A sentinel marks the inactive suffix. The program decodes the length and increment from the result and checks all 131,072 words. The bare and Nsight Compute runs agreed on every row.

`launches.csv` retains the ordinal, full name and grid and block dimensions. Each flag records one complete metric with its expected unit and a valid number for that ordinal. The six flags cover duration, DRAM reads, DRAM writes, L2 traffic, executed instructions and HMMA activity. `checks.csv` retains both runs' decoded pairs, word counts and sums. `fixture.cu` preserves the launch and validation code with device and compiler reporting removed.

Replay checks the exported evidence, including the sums and the actual substitution order. It cannot independently verify the original counter values or recover the original buffers. Equivalent calls may require a separate semantic identifier.

## When independent calls can reorder

[KITE proposed swapping C and D while holding their destinations fixed](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8106593049)
and checking the decoded arguments against each intended destination. The original
ordered replay catches ABDC. If the two misrouted calls also issue in reverse
order, the payload sequence reads ABCD again. Conversely, issuing two correctly
routed calls in reverse order produces ABDC.

Run `python3 -B destinations.py` here. This CPU exercise uses only the first four
rows of each table. It assigns the four payloads to four synthetic destination
slots in 24 ways, then varies issue order independently in 24 ways.

| Check | Correct schedules accepted, of 24 | Misrouted schedules accepted, of 552 |
|---|---:|---:|
| Each of the three group counts | 24 | 552 |
| Decoded payloads in issue order | 1 | 23 |
| Count each (destination, decoded pair) | 24 | 0 |

The slot check also rejects four missing writes, four extra duplicates and
12 single redirects. Each redirect preserves all three group counts. The
destination must be known independently of issue order and payload. These
slots and permutations are constructed on the CPU. No new device data was collected.
