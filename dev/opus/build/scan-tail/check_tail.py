"""Validate WARP_SCAN_TAIL rows from one compiler invocation using only the log."""
import argparse
from collections import Counter
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def integer(value):
    return type(value) is int and value >= 0


def intervals(raw, lower, upper):
    require(type(raw) is dict and raw, "missing event table")
    result = {}
    for key, item in raw.items():
        require(key.isascii() and key.isdecimal() and key == str(int(key)), "noncanonical part id")
        require(type(item) is list and len(item) == 2 and all(map(integer, item)), "invalid timestamp pair")
        require(lower <= item[0] <= item[1] <= upper, f"out of bounds event for {key}")
        result[int(key)] = item
    return result


def tail(scans, anchor):
    # Sweep endpoints, counting each covered nanosecond once regardless of concurrency.
    changes = Counter()
    for start, end in scans.values():
        if end > anchor:
            changes[max(start, anchor)] += 1
            changes[end] -= 1
    previous = anchor
    live = active = peak = 0
    for t in sorted(changes):
        if live:
            active += t - previous
        live += changes[t]
        peak = max(peak, live)
        previous = t
    elapsed = max(0, max(b for a, b in scans.values()) - anchor)
    return dict(elapsed_ns=elapsed, active_ns=active, gap_ns=elapsed-active, peak_scans=peak)


def check(lines, sides=None, barrier=False, off=False):
    previous = 0
    output = []
    for line in lines:
        if not line.startswith("WARP_SCAN_TAIL"):
            continue
        require(not off, "timing enabled in control")
        require(line.startswith("WARP_SCAN_TAIL "), "malformed timing prefix")
        row = json.loads(line[len("WARP_SCAN_TAIL "):], object_pairs_hook=unique)
        require(type(row) is dict, "invalid record")
        attempt = row.get("attempt")
        require(integer(attempt) and attempt == len(output) + 1 <= 3, "unexpected attempt")
        require(not output or output[-1]["new_pins"] > 0, "record after convergence")
        ready = row.get("ready")
        require(type(ready) is bool and (attempt == 1 or not ready), "invalid provisional reuse")
        require(integer(row.get("new_pins")), "invalid new_pins")
        joined = row.get("joined_ns")
        require(integer(joined) and joined >= previous, "invalid join time")
        builds = intervals(row.get("compile_ns"), previous, joined)
        scans = intervals(row.get("scan_ns"), previous, joined)
        if sides is None:
            sides = len(scans)
        require(1 <= sides <= 64 and set(scans) == set(range(1, sides+1)), "incomplete side scans")
        parts = set(scans) | {0}
        require(0 in builds and builds.keys() <= parts, "missing main or unknown producer")
        require(attempt > 1 or builds.keys() == parts, "incomplete first attempt")
        returned = max(t[0] for t in builds.values())
        done = max(t[1] for t in builds.values())
        for i, (start, _) in scans.items():
            require(i not in builds or start >= builds[i][1], f"side {i} started before build completion")
            if barrier or ready:
                require(start >= done, "scan before required barrier")
        observed = tail(scans, returned)
        require(type(row.get("tail_ms")) in (int, float)
                and row["tail_ms"] == observed["elapsed_ns"] / 1_000_000, "tail_ms mismatch")
        output.append(dict(attempt=attempt, ready=ready, new_pins=row["new_pins"],
                           producer_ids=sorted(builds), reused_sides=sorted(scans.keys() - builds.keys()),
                           after_compiler_wrapper=observed, after_compile_callback=tail(scans, done),
                           join_residual_ns=joined - max(done, max(t[1] for t in scans.values()))))
        previous = joined
    if not off:
        require(output and output[-1]["new_pins"] == 0, "missing or unsettled timing sequence")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path, help="text log containing one build")
    cli.add_argument("--sides", type=int, help="expected number of side parts")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--barrier", action="store_true", help="also require scans after all builds")
    mode.add_argument("--off", action="store_true", help="require no timing lines")
    args = cli.parse_args()
    try:
        with args.log.open() as stream:
            records = check(stream, args.sides, args.barrier, args.off)
    except (OSError, ValueError) as ex:
        cli.error(str(ex))
    print(json.dumps(records, indent=2))
