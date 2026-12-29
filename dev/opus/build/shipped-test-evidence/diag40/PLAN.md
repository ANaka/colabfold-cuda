# Reliability follow-up only

One invocation of the shipped generated test suite on a 2-vCPU local guest exited nonzero in a compiler subprocess for its cast fixture. The original timing log saved only the last 1,500 stderr bytes. Keep that series stopped and unscored on two CPUs. Do not replace any failed calls.

After a focused repeat of only that generated fixture, run a single diagnostic pilot of the whole suite with `--parallel`. Then repeat up to 20 times or two failures in a fresh guest. No timing. Inspecting a failure wraps the existing `call` function in memory to collect generated compiler logs before the test directory is deleted. The actual compiler command and arguments stay unchanged. Every successful command must retain the original test counts and final summary. Guest uses the same seven scripts, 2 vCPUs, 4 GiB and no network. Limit the inference to these generated cases. A successful retry cannot identify or resolve the original failure.
