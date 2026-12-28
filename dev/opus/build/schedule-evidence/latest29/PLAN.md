# What does the shipped optional schedule save overall?

Measure the same public regression command at [b4ca5f96](https://github.com/sokrypton/colabfold-cuda/commit/b4ca5f9667a508aa28415a9dd3a71dd15215b4f5). A uses its serial default. B adds `--parallel`. Both run the same script from Git, including both #1007 and #1021. This is a direct on/off comparison, separate from either incremental test. Run on offline Linux ARM64 with CUDA 13.0, four GiB RAM, zero network or GPU. The suite compiles and inspects generated arithmetic fixtures and never runs produced programs.

Two four-vCPU pilot guests, one per order, with complete transcript normalization and process-tree samples. No sampled command contributes to the timing study. Record peak proportional memory and sample gaps as estimates. Timed guests use four vCPUs, then eight vCPUs if four pass. One same-build quartet and one different-schedule quartet per guest, first in ABBA and BAAB guests, then in two more guests with reversed block order. Each command runs in a new interpreter and temporary tree.

Require ordered summaries, exercise counts and status to match. Stop on errors or two initial losses. All four paired quartets per CPU level must win and both order medians must save more than 5% and the worst absolute A/A. Report child CPU separately. No application performance claims or attribution outside the test runner.
