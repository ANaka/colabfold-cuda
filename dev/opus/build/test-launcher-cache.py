#!/usr/bin/env python3
"""Check actual launcher extraction and cache handling with no CUDA tools or split."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import os
import runpy
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent


class LauncherCache(unittest.TestCase):
    def test_all_routes(self):
        main = runpy.run_path(str(HERE / "check-launchers.py"))["main"]
        q = runpy.run_path(str(HERE / "warp-quick.py"))
        routes = sorted(q["STAGE_ROUTES"])
        src = HERE.parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "objects"
            header = Path(tmp) / "stub.h"
            header.write_text("valid")
            compiled, listed = [], []

            def compiler(cmd, log=None):
                unit = Path(cmd[cmd.index("-c") + 1])
                compiled.append(unit.read_bytes())
                if log:
                    log.write_text("stub diagnostic")
                if header.read_text() != "valid":
                    raise RuntimeError("compile failed")
                if "-MF" in cmd:
                    deps = shlex.join([str(unit), str(header)])
                    Path(cmd[cmd.index("-MF") + 1]).write_text(f"qb-unit : {deps}\n")
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"\x7fELFstub")
                return 0

            def listing(cmd, **kwargs):
                self.assertIn("--list", cmd)
                self.assertEqual(cmd[cmd.index("--object-cache") + 1], str(cache))
                listed.append(cmd[cmd.index("--dispatcher") + 1])
                return subprocess.CompletedProcess(cmd, int(len(listed) == 1), "listing failed")

            def check(*args, status=0):
                output = StringIO()
                with patch.object(sys, "argv", ["check-launchers.py", *map(str, args)]), \
                        redirect_stdout(output), redirect_stderr(output):
                    self.assertEqual(main(), status, output.getvalue())
                return output.getvalue()

            tool = SimpleNamespace(nvcc="stub", flags=[], identity="test")
            q.update(capture=compiler, Toolchain=SimpleNamespace(detect=lambda: tool))
            stub = SimpleNamespace(run_path=lambda path: q)
            extract = Mock(wraps=main.__globals__["extract"])
            with patch.dict(os.environ, {}, clear=True), \
                    patch.dict(main.__globals__, runpy=stub, extract=extract), \
                    patch.dict(q["ObjectBank"].compile.__globals__, call=compiler), \
                    patch.object(subprocess, "run", listing):
                check("--compile")
                self.assertEqual(len(compiled), len(routes))
                expected = set(compiled)
                compiled.clear()
                opts = ["--object-cache", cache]
                check("--compile", *opts)
                self.assertCountEqual(compiled, expected)
                compiled.clear()
                extract.reset_mock()
                self.assertIn(f"Reused {len(routes)} of {len(routes)}", check("--compile", *opts))
                self.assertEqual([call.args[-1] for call in extract.call_args_list], routes)
                self.assertFalse(compiled)
                header.write_text("invalid")
                unit = ["--compile", "--dispatcher", routes[0], *opts]
                self.assertIn("stub diagnostic", check(*unit, status=1))
                self.assertIn("stub diagnostic", check(*unit, status=1))
                self.assertEqual(len(compiled), 2)
                header.write_text("valid")
                check(*unit)
                self.assertEqual(len(compiled), 2)
                self.assertIn("listing failed", check("--relink", src, *opts, status=1))
                self.assertEqual(listed, routes)
                with self.assertRaises(SystemExit) as error:
                    check(*opts)
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
