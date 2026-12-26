"""Strict replay of barrier.cu v1. A separate native SASS audit is required."""
import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median


LIMIT = 8_000_000
CONFIG = {
    "H100": (132, 90, 131072, {"NVIDIA H100 80GB HBM3", "NVIDIA H100 SXM5 80GB"}),
    "T4": (40, 75, 49152, {"Tesla T4"}),
}
HEADER = re.compile(
    r"BARRIER v=1 device=(H100|T4) sms=(\d+) cc=(\d+) smem=(\d+) per_sm=(\d+) "
    r"runtime=(\d+) driver=(\d+) gpu=(.+)")
RESOURCE = re.compile(
    r"KERNEL b=(2|5) w=(12|16) binary=(\d+) regs=(\d+) local=0 resident=1")
RUN = re.compile(
    r"RUN i=(\d+) batch=(\d+) round=(\d+) step=(\d+) b=(2|5) w=(12|16) n=(256|2048) "
    r"ns=(\d+) unique=(\d+) foreign=0 moved=0 invalid=0 common=(-?\d+) sm=(.+)")
TUPLE = re.compile(r"(\d+):(\d+):(\d+):(\d+)")
# Independently list the rank offset chosen for each position in the mirrored cycle.
WILLIAMS = (0, 1, 7, 2, 6, 3, 5, 4, 4, 5, 3, 6, 2, 7, 1, 0)


def check(good, reason):
    if not good:
        raise ValueError(reason)


def cell_at(batch, cycle, step):
    cell = ((cycle + WILLIAMS[step]) * (batch * 2 + 1) + batch) % 8
    return (16 if cell & 4 else 12, 5 if cell & 2 else 2, 2048 if cell & 1 else 256)


def estimate(rows, clock):
    """Rows map (warps, barriers, trips) to (event_ns, list of rank-aligned spans)."""
    result = {}
    for w in (12, 16):
        t = {}
        for b in (2, 5):
            lo, hi = rows[w, b, 256], rows[w, b, 2048]
            elapsed = median([y - x for x, y in zip(lo[1], hi[1])]) if clock else hi[0] - lo[0]
            t[b] = result[f"T{w}_{b}"] = elapsed / 1792
        result[f"C{w}"] = (t[5] - t[2]) / 3
    result["D"] = result["C16"] - result["C12"]
    result["group_change"] = result["T16_5"] - result["T12_2"]
    return result


def describe(pairs, widths):
    avg = [(x + y) / 2 for x, y in pairs]
    noise = sorted(abs(x - y) for x, y in pairs)[60]  # ceil(0.95 * 64) = 61
    overall = median(avg)
    batches = [median(avg[i:i + 16]) for i in range(0, 64, 16)]
    order = [median([v for v, first in zip(avg, widths) if w == first]) for w in (12, 16)]
    halves = [median(a) for a in zip(*pairs)]
    signed = all(v * overall > 0 for v in batches + order + halves)
    resolved = signed and abs(overall) > 2 * noise
    return dict(median=overall, p95_abs_aa=noise, batches=batches,
                first_12_then_first_16=order, halves=halves,
                direction=("positive" if overall > 0 else "negative") if resolved else "unresolved")


def analyze(pairs, widths):
    stats = {key: describe([(x[key], y[key]) for x, y in pairs], widths)
             for key in pairs[0][0]}
    c12, c16 = (stats[f"C{w}"]["median"] for w in (12, 16))
    stats["ratio_of_medians"] = c16 / c12 if min(c12, c16) > 0 else None
    return stats


def replay(raw, device):
    check(device in CONFIG, "unsupported device")
    check(isinstance(raw, bytes) and len(raw) <= LIMIT and raw.endswith(b"\n"),
          "expected complete capture <=8 MB")
    lines = raw.decode("ascii").split("\n")
    check(len(lines) == 1031 and lines[-1] == "", "line count")
    h = HEADER.fullmatch(lines[0])
    check(h and h[1] == device, "device class or header")
    sms, cc, dyn, names = CONFIG[device]
    per_sm, runtime, driver = map(int, h.groups()[4:7])
    check(tuple(map(int, h.groups()[1:4])) == (sms, cc, dyn) and h[8] in names, "device mismatch")
    check(dyn <= per_sm < 2 * dyn and runtime >= 11000 and driver >= 11000, "resource/toolchain")
    regs = {}
    for i, (b, w) in enumerate([(2, 12), (2, 16), (5, 12), (5, 16)], 1):
        m = RESOURCE.fullmatch(lines[i])
        check(m and tuple(map(int, m.groups()[:3])) == (b, w, cc), f"kernel {i}")
        reg = int(m[4])
        check(0 < reg <= 128 and regs.setdefault(b, reg) == reg, f"register count {i}")
    missing = {cell_at(0, 0, s): 0 for s in range(8)}
    widths, cycles, events = [], [], []
    for i, line in enumerate(lines[5:-2]):
        batch, cycle, step = i // 256, i // 16 % 16, i % 16
        w, b, n = cell = cell_at(batch, cycle, step)
        row = RUN.fullmatch(line)
        check(row and tuple(map(int, row.groups()[:7])) == (i, batch, cycle, step, b, w, n),
              f"schedule or mixed warp stamps in row {i}")
        ns, unique, common = map(int, row.groups()[7:10])
        check(unique == sms and 0 < ns <= 45_000_000_000, f"event or SM count in row {i}")
        ranks = row[11].split(",")
        check(len(ranks) == sms, f"rank count in row {i}")
        entered, exited, spans = 0, ns + 2048, []
        for rank, item in enumerate(ranks):
            stamp = TUPLE.fullmatch(item)
            check(stamp, f"stamp format in row {i}, rank {rank}")
            sm, span, begin, end = map(int, stamp.groups())
            check(sm == rank and 0 < span <= 150_000_000_000 and begin < end <= ns + 2048,
                  f"rank or stamp in row {i}, rank {rank}")
            entered = max(entered, begin)
            exited = min(exited, end)
            spans.append(span)
        check(common == exited - entered, f"window mismatch in row {i}")
        missing[cell] += int(common <= 0)
        if step == 0:
            widths.append(w)
            halves = [{}, {}]
        halves[step // 8][cell] = (ns, spans)
        if step == 15:
            cycles.append([estimate(a, True) for a in halves])
            events.append([estimate(a, False) for a in halves])
    count = sum(missing.values())
    check(lines[-2] == f"END runs=1024 mixed=0 no_overlap={count}", "footer")
    overlap = {f"w{w}_b{b}_n{n}": miss for (w, b, n), miss in sorted(missing.items())}
    check(all(m * 100 <= 128 * 5 for m in missing.values()), f"insufficient common coverage {overlap}")
    clock = analyze(cycles, widths)
    event = analyze(events, widths)
    positive = all(data[k]["direction"] == "positive"
                   for data in (clock, event) for k in ("C12", "C16"))
    direction = clock["D"]["direction"]
    if not positive or direction != event["D"]["direction"]:
        direction = "unresolved"
    return dict(device=device, gpu=h[8], sms=sms, runtime=runtime, driver=driver,
                scope="T4 preflight only" if device == "T4" else "H100 SXM empty barriers only",
                manual_sass_audit_required=True, registers=regs, no_common_window_by_cell=overlap,
                clock_cycles=clock, event_ns=event, conditional_width_direction=direction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=sorted(CONFIG))
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    try:
        with args.raw.open("rb") as f:
            result = replay(f.read(LIMIT + 1), args.device)
    except (OSError, ValueError) as e:
        sys.exit(f"Invalid capture: {e}")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
