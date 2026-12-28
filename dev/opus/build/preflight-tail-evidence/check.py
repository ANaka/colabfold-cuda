"""Run with python3 -IBS check.py path/to/warp-pins.py [candidate.py]."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
NAMES = "_ZA _ZB _ZC _ZD _ZE _ZF".split()


def header(names):
    return ("".join(f"void __device_stub_{k}(int);\n" for k in names)
            + "".join(f"void __device_stub_{k}(int){{__cudaLaunch(((char *)((void ( *)(int))fn{k})));}}\n"
                      for k in reversed(names)))


def reg(k):
    return f"__cudaRegisterEntry(handle, ((void ( *)(int))fn{k}), {k}, 1);\n"


def exercise(script, root, count):
    helper = runpy.run_path(str(script))
    folder = root / ".sp"
    old = folder / "stub.c"
    new = root / "current.c"
    new.write_text(header(NAMES) + "".join(map(reg, NAMES)))
    (folder / "part0.syms").write_text("_ZA")
    (folder / "part1.syms").write_text("_ZC")
    (root / ".sp-pin").write_text("_ZA _ZE")
    (folder / "newpin").write_text("")
    (root / "cf-af3-sp").write_text("placeholder")
    base = header(NAMES[:-1]) + reg("_ZA") + reg("_ZB")
    suffix = "".join(map(reg, NAMES[2:-1]))

    def cli(include=False, fail=None):
        out, err = io.StringIO(), io.StringIO()
        args = ["warp-pins.py", str(root), "--stub", str(new)]
        if include:
            args.append("--include-existing")
        with (patch.object(sys, "argv", args), contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(err),
              patch.dict(helper["main"].__globals__, entries=record)):
            parsed.clear()
            rc = helper["main"]()
        if fail:
            assert (rc, out.getvalue()) == (1, "") and fail in err.getvalue(), err.getvalue()
        else:
            assert rc == 0 and parsed == [old, new] + [old] * (count - 1), (parsed, err.getvalue())
        return rc, out.getvalue(), err.getvalue(), tuple(parsed)

    parsed = []

    def record(path):
        parsed.append(path)
        return helper["entries"](path)

    cases = []
    for cut in range(len(suffix) + 1):
        tail = suffix[:cut]
        old.write_text(base + tail)
        assert helper["inventory"](root) == (folder, [{"_ZA"}, {"_ZC"}], {"_ZA", "_ZC"},
                                             set(NAMES[:-1]), {"_ZA", "_ZE"})
        for include in (False, True):
            # _ZC is assigned even when buffered. _ZD is unassigned unless fully registered.
            expected = {"_ZF"} | ({"_ZA", "_ZE"} if include else set())
            if reg("_ZD").rstrip() not in tail:
                expected.add("_ZD")
            result = cli(include)
            assert result[1].splitlines() == sorted(expected), (cut, result)
            cases.append(result[:3])
    new.write_text("bad new stub")
    (folder / "newpin").write_text("_ZC")
    old.write_text(base + "__cudaRegisterEntry(;")
    cases.append(cli(fail="Malformed registration"))
    (folder / "part1.syms").write_text("_ZA")
    cases.append(cli(fail="Template assigned to multiple parts"))
    (folder / "part1.syms").write_text("_ZC")
    old.write_text(base)
    cases.append(cli(fail="reference split has unresolved pins"))
    (folder / "newpin").write_text("")
    cases.append(cli(fail="Unsupported registration list"))
    print(f"{script.name}: {len(suffix)+1} truncations × 2 include modes, 4 error cases passed")
    return cases


if __name__ == "__main__":
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        (root / ".sp").mkdir()
        before = exercise(Path(sys.argv[1]), root, 2)
        if len(sys.argv) > 2:
            after = exercise(Path(sys.argv[2]), root, 1)
            assert before == after
            print("Return codes, stdout, stderr and error-path parse order match.")
