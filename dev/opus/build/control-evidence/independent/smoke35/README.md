# Offline controls scheduler checks

Use trusted copies of the candidate and parent in that order. The test runs with the Python standard library, an actual one-worker executor, and disposable fixtures and diagnostic files under the test directory.

```sh
python3 -IBS -W error test_controls.py CANDIDATE/verify-split.py PARENT/verify-split.py
```

All eight tests passed with CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. [Results](results.log) include input hashes.

The test extracts the original command and join helpers, fixture and pool setup, edited input, control helper, hint checks, one-job checks, and cold and warm constants checks. It substitutes short synthetic responses for subprocess calls and earlier workers. It skips unrelated cases, simulating stale source text from the previous worker before the constants checks. No external program is started by the test.

* Thread events force both outcomes of the rename completion check. Compare default serial and parallel runs with the parent. Verify inputs and flags, distinct private source files, stable contents across waits, replay order, stdout and stderr.
* Require failed budget and warm control diagnostics exactly once on stdout in every schedule. Check stdout, stderr and the combined sequence against the parent. The rename warning stays on stderr until its own join. A rename error loses to an earlier budget failure.
* Exercise the output override with a 120,000-character failed status report. Verify that the cleared log can be reused with default stderr and that the previous report stays on stdout.
* Fail a foreground command or replay with another failure pending or already recorded. Simulate interruptions in the foreground and inside joins. Check that losing diagnostics stay private, workers finish before fixture deletion and diagnostic file closure, and earlier errors keep priority.
* Corrupt assignments, pin lists, serial validation and constants ownership. Require the original validation errors and reporting order.

These checks exercise the scheduler with controlled events. They cannot verify operating-system signal delivery, a stalled external child, actual tool output, the frequency of either schedule or speed.
