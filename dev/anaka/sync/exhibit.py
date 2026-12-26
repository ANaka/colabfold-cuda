"""Replay the archived raw stdout on the CPU, one device at a time."""
import argparse
import gzip
import hashlib
import io
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import CONFIG, LIMIT, check, replay


def checksum(device, raw):
    return f"{hashlib.sha256(raw).hexdigest()}  {device}.txt\n".encode("ascii")


def encode(device, raw):
    replay(raw, device)  # Reject extra lines or fields before packaging.
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as out:
        out.write(raw)
    return buf.getvalue(), checksum(device, raw)


def decode(device, data, digest):
    check(len(data) <= LIMIT, "oversized receipt")
    check(data[:8] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00", "unexpected gzip metadata")
    stream = zlib.decompressobj(31)
    raw = stream.decompress(data, LIMIT + 1)
    check(len(raw) <= LIMIT and stream.eof and not stream.unused_data, "bad archive length")
    check(checksum(device, raw) == digest, "stdout checksum mismatch")
    return replay(raw, device)


def paths(device):
    return (HERE / "raw" / f"{device}.txt.gz", HERE / "raw" / f"{device}.txt.sha256")


def read(device):
    archive, digest = paths(device)
    check(archive.is_file() and digest.is_file(), f"missing {device} receipt")
    check(archive.stat().st_size <= LIMIT and digest.stat().st_size < 100, "invalid receipt size")
    return decode(device, archive.read_bytes(), digest.read_bytes())


def pack(device):
    data, digest = encode(device, sys.stdin.buffer.read(LIMIT + 1))
    files = paths(device)
    check(not any(p.exists() for p in files), f"{device} receipt already exists")
    for target, content in zip(files, [data, digest]):
        with target.open("xb") as f:
            f.write(content)
    return read(device)


def table(result):
    lines = [f"## {result['gpu']} ({result['scope']})",
             f"{result['sms']} SMs. CUDA runtime {result['runtime']}, driver API {result['driver']}.",
             f"{sum(result['no_common_window_by_cell'].values())} of 1024 launches lacked a common window.",
             "", "| Unit | C12 | C16 | C16/C12 | D | p95 abs A/A of D | 5 vs 2 group change |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for unit, key in [("cycles", "clock_cycles"), ("ns", "event_ns")]:
        stat = result[key]
        numbers = [stat["C12"]["median"], stat["C16"]["median"], stat["ratio_of_medians"],
                   stat["D"]["median"], stat["D"]["p95_abs_aa"], stat["group_change"]["median"]]
        lines.append(f"| {unit} | " + " | ".join(f"{x:.5f}" if x is not None else "n/a"
                                                 for x in numbers) + " |")
    lines.extend(["", f"The timing rule gives a **{result['conditional_width_direction']}** width contrast. Check SASS separately."])
    for unit, key in [("cycles", "clock_cycles"), ("ns", "event_ns")]:
        d = result[key]["D"]
        for name, label in [("batches", "four batches"), ("first_12_then_first_16", "12 first / 16 first"),
                            ("halves", "forward / reverse")]:
            lines.append(f"- D in {unit}, {label} " + ", ".join(f"{v:.5f}" for v in d[name]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="require T4 only")
    mode.add_argument("--pack", choices=sorted(CONFIG), help="archive a fresh receipt from stdin")
    args = parser.parse_args()
    try:
        if args.pack:
            results = [pack(args.pack)]
        else:
            results = [read(d) for d in (("T4",) if args.preflight else ("H100", "T4"))]
    except (ValueError, zlib.error, OSError) as exc:
        sys.exit(f"Receipt error: {exc}")
    print("\n\n".join(map(table, results)))


if __name__ == "__main__":
    main()
