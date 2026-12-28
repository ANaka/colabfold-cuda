# CUDA incremental compilation with repeated edits

**Choose the grouping based on what changes together.** In this generated arithmetic fixture, a recurring edit affects two roles in each of 25 translation units. Those roles have unique symbols across units. A 151-slot host table stays fixed. All layouts require a prepared source boundary. These are CPU times to compile, link and check. No compiled output ran.

| Four workers | Mixed | One correlated file | Four correlated files |
|---|---:|---:|---:|
| Both roles across all units | 3.277 s | 0.664 s | **0.555 s** |
| Single entry within those roles | **0.500 s** | 0.663 s | 0.530 s |
| Single entry elsewhere | 0.500 s | 0.492 s | 0.493 s |

[Serial setup, checks, instructions and logs](serial) · [Four-worker follow-up, checks, instructions and logs](parallel)

The four-file layout splits the 50 recurring entries into 14/12/12/12. It wins every broad-edit comparison. Its isolated edit cost is also much smaller than with the single large group. The final row has no clear difference. Initial builds of the four-file layout cost more. Using the two guests' initial measurements and per-guest warm medians, it would recover its additional setup cost over the single-file layout after about five broad edits. Each guest has just one initial measurement per layout.

These experiments simulate correlated edits. They cannot justify coalescing local symbols, ignoring section ownership, reusing output based on a partial byte comparison, or predicting performance of another program. The compilers, linkage model, symbol inventory, resources, unchanged-identity checks, image traces and scheduling are described in the two directories.

Each scorer replays the archived timings without a CUDA toolkit. The timings and inputs are separate for the two experiments. Compare layouts **within** each experiment.
