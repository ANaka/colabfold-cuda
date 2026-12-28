# Synthetic retry scheduler checks

Pass trusted candidate and parent scripts in that order. The script uses the Python 3.10+ standard library and writes temporary fixtures only under its own folder.

```sh
python3 -IBS -W error test_ahead.py CANDIDATE/verify-split.py PARENT/verify-split.py
```

All six tests passed on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. [Results](results.log) include the input SHA-256 digests.

The tests extract the original command helper, ordered join, pool and private input setup, overlap flags and full sequence from the new specialization through the three settled controls. The two preceding worker checks are stubs that leave a dirty fixture and a warning to test reuse. Earlier unrelated checks and the later suite are omitted. No compiler, inspection tools or child process runs.

* The successful paths compare ten build calls, their ten replays and nine listing checks against the original serial path. Compare source bytes, normalized paths, flags, validation order and success output. Only one worker task can be outstanding. The three parallel retry builds use the private source, verified separately at entry and release.
* Force captured status failures at all three joins and failed replays on all six retry and settled slots. Also corrupt each retry's rebuilt set and each settled listing. Compare detection and stopping points.
* Force a foreground interrupt or status failure while the worker is pending or has already failed. Confirm earlier errors keep priority, losing diagnostics stay private, and workers exit before temporary fixtures and logs are removed.
* With the candidate's parallel option, a retry build's captured child failure moves from stdout to stderr. This follows the existing worker protocol. It appears once, at the original reporting point. Serial and foreground status diagnostics retain stdout.

These tests use controlled thread events, real temporary files and synthetic status codes. They do not simulate OS signal delivery, hung tools or a broken output stream. They establish neither compiler behavior nor performance.
