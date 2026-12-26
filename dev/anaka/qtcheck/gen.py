"""Generate the QT16 supplemental direct checks without changing device code."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent / "qt16"
PREFIX_SHA = "ae00021da840fd8ee8a755d07d9b2da8fd2949d685096c06d5d478b2c99d4a54"


def sources():
    if not __debug__:
        raise RuntimeError("Run without -O")
    original = runpy.run_path(str(PAIRED / "gen.py"))["sources"]()["plane.cu"]
    host = (PAIRED / "host.inc").read_bytes()
    tail = host + b"\n" + (PAIRED / "main.inc").read_bytes()
    assert original.endswith(tail)
    prefix = original[:-len(tail)]
    assert prefix.endswith(b"} // namespace tk90\n") and sha256(prefix).hexdigest() == PREFIX_SHA
    # Give the new host routines access to the existing guarded inputs.
    anchor = b"\nprivate:\n    bool ready = false;"
    assert host.count(anchor) == 1
    host = host.replace(anchor, b"\n    friend struct Extra;" + anchor)
    data = prefix + host + b"\n" + (HERE / "main.inc").read_bytes()
    assert data.count(b"cudaGetSymbolAddress(&flags[") == 3
    assert data.count(b"int main(") == 1 and data.count(b"{") == data.count(b"}")
    assert b"cudaGraph" not in data and b"cudaEvent" not in data
    return {"plane.cu": data}


if __name__ == "__main__":
    print(sources()["plane.cu"].decode(), end="")
