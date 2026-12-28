"""Local Python stand-ins. No compiler, binary inputs or network access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

here = Path(__file__).resolve().parent
tempfile.tempdir = str(here)
reader = runpy.run_path(sys.argv[1])
read_group = reader["read_group"]
target = b".target sm_90a\n"
section = b'.section .text.test,"ax",@progbits\n'
word = b"/*0000*/ FADD R1, c[0x3][0x0]; /* 0x0123456789abcdef */\n"
other = b"/* 0x123456789abcdef0 */\n"
valid = target + section + word + other
part = {"test": (1, 16)}
stall = "time.sleep(3)"
children = []
popen = subprocess.Popen
before = set(threading.enumerate())


def watch(cmd, **kw):
    p = popen(cmd, **kw)
    children.append((p, kw["stderr"]))
    return p


def check_clean():
    assert all(p.returncode is not None and p.stdout.closed and log.closed
               for p, log in children)
    assert set(threading.enumerate()) == before


def call(data, action, timeout):
    script = f"import os,time;os.write(1,{data!r});{action}"
    return read_group([sys.executable, "-IBS", "-c", script], None, part, timeout)


def case(name, data=b"", action=stall, timeout=.25, error=ValueError):
    start = time.monotonic()
    try:
        result = call(data, action, timeout)
    except Exception as exc:
        assert error and isinstance(exc, error), repr(exc)
        status = type(exc).__name__ + " " + str(exc)
    else:
        assert error is None and result == {"test"}
        status = "accepted"
    duration = time.monotonic() - start
    assert duration < 1.8, (name, duration)
    check_clean()
    print(name, status)


with patch.object(subprocess, "Popen", watch):
    case("success", valid, "pass", 2, None)
    case("silent")
    case("partial-line", target[:-1])
    case("missing-second", target + section + word)
    case("complete-no-eof", valid)
    case("eof-no-exit", valid, "os.close(1);" + stall)
    case("invalid-live", b"bad\n", timeout=2)
    case("nonzero", valid, "os._exit(7)", 2)
    case("stderr", valid, "os.write(2,b'warning')", 2)
    case("short-input", target, "pass", 2)
    case("stream", valid, "os.write(1,b'// ok\\n'*100000)", 2, None)
    with patch.object(threading.Timer, "start", side_effect=RuntimeError("start")):
        case("thread-start-failure", timeout=2)

    def slow_parse(lines, expected):
        saved = reader["parse"](lines, expected)
        time.sleep(.45)
        return saved
    with patch.dict(read_group.__globals__, parse=slow_parse):
        case("deadline-after-success", valid, "pass")
        assert children[-1][0].returncode == 0

    start = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            parts = [(valid, "pass", 2), (b"bad\n", stall, .25),
                     (valid, "os.close(1);" + stall, .25)]
            set.union(*pool.map(lambda x: call(*x), parts))
    except ValueError:
        check_clean()
    else:
        raise AssertionError("partial pool result escaped")
    assert time.monotonic() - start < 1.8
    print("pool error discarded all groups")
print(len(children), "children reaped, pipes and temporary logs closed, no timer or pool threads left")
