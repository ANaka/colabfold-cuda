# Portable scheduler and diagnostic checks

Run from a writable folder, passing trusted copies of the candidate and its parent in that order.

```sh
python3 -IBS -W error test_smoke.py CANDIDATE/verify-split.py PARENT/verify-split.py
```

The single test file uses the standard library. It extracts the CLI guard, scheduling and join blocks, both independent checks and the command helper. It omits unrelated middle and later suite checks. No compiler, inspection utility or guest is launched. Only temporary generated text, inert placeholders and diagnostic files are written under the test folder. The tests use a real one-worker executor and real file descriptors for simulated tool stderr.

All 15 checks passed on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. See [results.log](results.log) for the exact input hashes and versions.

## Coverage

* Verify default serial and explicit parallel CLI dispatch, argument rejection, preflight, command flags, private fixture copies, result order, and cleanup after the worker exits.
* Check errors at all six direct tool invocations in both phases. Warnings are delivered once at the serial join point, including when followed by an unexpected command status. No prior warning reappears when the log is reused.
* Force foreground exceptions and simulated interrupts while a second failure is pending or while the worker has completed. The earlier serial failure wins. Unreached diagnostics stay private. A failure after both joins leaves prior warnings intact.
* Require serial and foreground command failures to keep the original stdout diagnostics. Parallel worker command failures send their captured diagnostics to stderr at the join. The exception remains available to the caller.
* Simulate an interrupted wait with an unfinished result. Its log remains untouched until a successful join. Over 160 KiB of warnings are then delivered once and the file is rewound and truncated.

## Limits

The failure tests coordinate threads with events and intentionally release workers at teardown. They do not test operating-system signal delivery, cancellation of a hung external tool, output-stream errors, actual compiler validity or speed. The diagnostic file is a text stream with replacement decoding. These checks establish ordering and content for ordinary ASCII/LF output. Invalid byte sequences or platform newline conversions can change bytes.
