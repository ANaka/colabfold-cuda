"""Replay the synthetic --joint reports and paired CLI measurements offline."""
import csv
from hashlib import sha256
from pathlib import Path


# SHA256 of 54 expanded CSV rows (no header), including driver, database and report.
RECORDS = "dd34b3e12ba3fc16fcbfe66a2bcaaa9d8b27b04aaaf5bb939b8a3965d199b0eb"
DRIVERS = {
    "A":   "babc5c63d5d37a0c39c5bc552808666a43cd39c1d319254bfda439dfe2f53e4a",
    "o30": "6f4a6ccc7062578c23343b2e617aef1c0c064a58a715beb8fa47bc68cc411974",
    "o31": "24cd1479588961cabed5eb97af892f1501bdb8cb02a4e3695d30f72c56cf1327",
}
# Per set, the input SQLite file and the full two-line output, including final LF.
HASHES = {
    "dense": ("376e98f4d3ff7254948f50dac7bbaaab4aa9c51bdd0ec5bf923584474cd72f3e",
              "e8c2cc0fc83a7ec81feeb74550dad5ed6817745eb2be0611a9a288db602ad0b4"),
    "sparse": ("74db6a9c6e9d07e76c71a8da71456b08be09de381c5c46d47da21358a68597c4",
               "94c891b8e667daa1af005c1f74bb6f2b7ebce7554e171800669e84f101aecf96"),
    "unequal": ("acf56ef368fbc840c70aab5a0776d91ed8db0e869f6ff0aa56723b145000d92a",
                "eb913d9a6c8dfeadfa29e1e7a6b8df0181c6348b9401e7c4fc6e20a561e955f9"),
}
LO, HI = 520_000_000_000, 520_800_000_000


def intervals(tag, blocks=100_000):
    """Generate the eight integer columns in SQLite insertion order."""
    common = ((0, 1500, 3), (0, 5500, 3), (2000, 7000, 5), (5400, 8000, 5))
    unequal = (
        ((0, 8000, 3), (0, 8000, 5), (0, 8000, 3), (2500, 4500, 3)),
        ((0, 2400, 3), (0, 8000, 3), (2600, 5200, 5), (7200, 7600, 3)),
        ((0, 2000, 3), (1000, 1000, 3), (2000, 4000, 3), (6200, 8000, 3)),
        ((0, 4000, 3), (3700, 5300, 3), (5300, 8000, 5), (6000, 7000, 3)),
    )
    for block in range(blocks):
        t = LO + block * 8000
        for k, (left, right, key) in enumerate(unequal[block % 4] if tag == "unequal" else common):
            j = 4 * block + k
            if tag == "sparse" and block % 32:
                key = 8 + (37*j) % 56
            if block == 0 and left == 0:
                left -= 51
            if block == blocks - 1 and right == 8000:
                right += 99
            yield t+left, t+right, key, 128+(j*19) % 2048, 1+j % 4, 1, 0, 2**53 + 5


def report(tag):
    # After clipping, the coverage pattern repeats every 32 blocks. Use one
    # byte per ns to count both names independently of the measured algorithms.
    mask = bytearray(32 * 8000)
    repeats = (HI - LO) // len(mask)
    counts = {3: 0, 5: 0}
    total = 0
    for start, end, key, *_ in intervals(tag, 32):
        left, right = max(0, start - LO), min(len(mask), end - LO)
        total += (right - left) * repeats
        if key in counts:
            counts[key] += repeats
            for i in range(left, right):
                mask[i] |= 1 if key == 3 else 2
    a, b, both = (mask.count(i) * repeats for i in (1, 2, 3))
    return (f"window: span 800.0 ms, kernel sum {total/1e6:.1f} ms "
            f"(clipped to {LO}..{HI} ns, kernel range [{LO}, {HI}) ns, "
            f"A='example_operation_000003_variant' x {counts[3]}, B='example_operation_000005_variant' x {counts[5]})\n"
            f"joint ns: A={a+both} B={b+both} overlap={both} union={a+b+both}\n").encode()


def score(samples):
    control, candidate = ([r for r in samples if r[0] == key] for key in "AB")
    a, b = ([r[1] for r in arm] for arm in (control, candidate))
    delta = [x-y for x, y in zip(a, b)]
    spread = max(max(v)-min(v) for v in (a, b))
    saved = [100*d/x for d, x in zip(delta, a)]
    if len(delta) == 1:
        verdict = "stopped"
    elif min(delta) > spread and all(100*d >= x for d, x in zip(delta, a)):
        verdict = "faster"
    elif -max(delta) > spread and all(-100*d > x for d, x in zip(delta, a)):
        verdict = "slower"
    else:
        verdict = "inconclusive"
    low_rss = len(delta) == 4 and all(100*y[2] <= 85*x[2] for x, y in zip(control, candidate))
    return f"{verdict:12} wall saved (%) {', '.join(f'{p:.3f}' for p in saved)}   RSS gate {low_rss}"


def main():
    raw = Path(__file__).with_name("rows.csv").read_text(encoding="ascii")
    reader = csv.reader(raw.splitlines())
    if next(reader) != "trial fixture run arm wall_ns peak_kib rc".split():
        raise ValueError("invalid header")
    for tag, (_, digest) in HASHES.items():
        if sha256(report(tag)).hexdigest() != digest:
            raise ValueError("unexpected joint result for " + tag)
    expanded = sha256()
    results = []
    for trial in ("o30", "o31"):
        for tag in HASHES:
            samples = []
            for i, arm in enumerate("AB" + "ABBABAAB"):
                row = next(reader, [])
                if len(row) != 7 or row[:4] != [trial, tag, str(i), arm] or row[6] != "0":
                    raise ValueError(f"bad record at {trial} {tag} {i}")
                ns, peak = map(int, row[4:6])
                if min(ns, peak) <= 0:
                    raise ValueError("invalid elapsed time or RSS")
                driver = DRIVERS["A" if arm == "A" else trial]
                expanded.update((",".join([*row, driver, *HASHES[tag]]) + "\n").encode())
                samples.append((arm, ns, peak))
                if i == 3 and 100*ns > 99*samples[2][1]:
                    break
            results.append(f"{trial} {tag:7} {score(samples[2:])}")
    if next(reader, None) is not None or expanded.hexdigest() != RECORDS:
        raise ValueError("unexpected extra rows or receipt mismatch")
    print(*results, sep="\n")


if __name__ == "__main__":
    main()
