#!/usr/bin/env python3
"""The seed-spread acceptance test: is a faster build's output inside the reference build's own seed-to-seed spread?

The other group's rule for an approximate mode (bioRxiv 2026.11.29.770035, e.g. S1.3): its predictions' CA RMSD to the
reference's seed-42 structure must fall, AS A WHOLE, inside the spread the reference itself shows across seeds. Here:

  anchor   the reference binary's structure at --anchor (42)
  ref      the reference binary at each of --seeds: CA RMSD to the anchor   (the model's own spread)
  new      the candidate binary at the same seeds:  CA RMSD to the anchor

and the candidate PASSES when all applicable checks hold:
  1. a one-sided Mann-Whitney test does not find new's distances larger than ref's (p >= 0.05);
  2. new's median distance is no more than ref's 90th percentile;
  3. for several chains, repeat checks 1 and 2 with each chain superposed alone. A homomer's arrangement
     can vary by 10+ A across seeds and hide a change to the fold itself.

Mean pLDDT and its shift are reported for every run. Only an explicit --plddt-drop=N adds a maximum allowed
drop of N points. Non-finite scores and coordinates are always invalid. The shift is also printed paired by seed
(each seed's mean over its samples, new - ref), with the median and MAD of those and the seeds that moved unlike
the rest set aside as possible basin flips: read these before the mean, which a few such seeds move by tenths.

  python3 dev/seedspread.py --ref=<main cf-af3> --new=./cf-af3 --input=<batch file> [--seeds=1-12] [--anchor=42]
                            [--ref-args="..."] [--new-args="..."] -- --model=boltz2 --recycles=10 --samples=5

Use main for the accuracy comparison. Keep 28175e1 for speed comparisons.
With --keep=<dir> the reference folds are cached by command, job, seeds and executable contents. Use a fresh
directory after changing inputs or weights in place, or changing environment flags. For a quick screen use --seeds=1-4 at one size.
Run the full test before a push that changes the arithmetic. For byte-identical changes compare checksums.
--input is a --batch file; its LAST line's input flags are the job (its output path is replaced). Everything after
`--` goes to both binaries. cf-ef2: a structure a seed. cf-af3: one job over all the seeds, every sample of every seed a
structure (--samples=5 and --seeds=1-4 are twenty), the anchor seed 42's sample 0. Equal-length chains
(a homomer of 2-4) are matched to the anchor's in the order that fits best. Exit status 0 = pass, 1 = fail,
2 = a run that did not produce its structures. Run it at 261 AND at 500+ tokens: 8-bit forms have failed only at length.
"""
import math, os, shlex, subprocess, sys, tempfile


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def read_ca(path):
    xyz, b, ch = [], [], []
    for l in open(path):
        if l.startswith("ATOM") and l[12:16] == " CA ":
            xyz.append((float(l[30:38]), float(l[38:46]), float(l[46:54]))); b.append(float(l[60:66])); ch.append(l[21])
    if not xyz or not all(math.isfinite(v) for row in xyz for v in row) or not all(map(math.isfinite, b)):
        raise SystemExit(f"Missing CA atoms or non-finite coordinates or pLDDT in {path}")
    return Structure(xyz, b, ch)


class Structure(tuple):
    """(xyz, pLDDT); .chains = each chain's slice of them, in file order"""
    def __new__(cls, xyz, b, ch):
        self = tuple.__new__(cls, (xyz, b)); self.chains = []
        for i, c in enumerate(ch):
            if i == 0 or c != ch[i - 1]: self.chains.append([i, i + 1])
            else: self.chains[-1][1] = i + 1
        return self


def distance(new, anchor):
    """CA RMSD to the anchor; equal-length chains (2-4 of them: a homomer) in the order that fits best"""
    import itertools
    xyz, cs = new[0], new.chains
    if not (2 <= len(cs) <= 4) or len({b - a for a, b in cs}) != 1: return rmsd(xyz, anchor[0])
    return min(rmsd([p for k in perm for p in xyz[cs[k][0]:cs[k][1]]], anchor[0]) for perm in itertools.permutations(range(len(cs))))


def rmsd(a, b):
    import numpy as np
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape or not len(a): raise SystemExit("structures of different sizes")
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return math.sqrt(max(0.0, ((a ** 2).sum() + (b ** 2).sum() - 2 * (s[0] + s[1] + d * s[2])) / len(a)))


def chain_distance(new, anchor):
    """each chain superposed on the anchor's same chain alone, the mean: the fold without the chains' arrangement"""
    cs = new.chains
    return sum(rmsd(new[0][a:b], anchor[0][a:b]) for a, b in cs) / len(cs)


def mann_whitney_greater(x, y):
    """P(the ranks of x are this much above y's by chance): normal approximation, ties and continuity corrected."""
    allv = sorted([(v, 0) for v in x] + [(v, 1) for v in y])
    ranks, i, tie = [0.0] * len(allv), 0, 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        t = j - i + 1; tie += t ** 3 - t; i = j + 1
    n1, n2 = len(x), len(y); n = n1 + n2
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0: return 1.0
    z = (u - n1 * n2 / 2 - 0.5) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2))


def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def run(binary, extra, shared, job, seeds, tag, work):
    """every structure of every seed, as {seed: [Structure, ...]} - cf-ef2: a batch line a seed (its line takes --seed), one
    structure each; any other binary (cf-af3): ONE job with --seeds=..., whose every sample is written as
    <out>_seed<N>_sample<k>.pdb (so --samples=5 gives five structures a seed for one trunk each)"""
    import glob, hashlib, shutil
    ef2 = "ef2" in os.path.basename(binary)
    batch = os.path.join(work, tag + ".txt")
    base = os.path.join(work, tag)
    args = shared + extra + shlex.split(job)
    count = next((int(a.split("=", 1)[1]) for a in reversed(args) if a.startswith("--samples=")), None)
    def files(sd):
        if ef2:
            return [os.path.join(work, "%s-seed%d.pdb" % (tag, sd))]
        stem = base + ("_seed%d" % sd if len(seeds) > 1 else "")
        if count is not None:
            if len(seeds) == count == 1:
                return [base + ".pdb"]
            return ["%s_sample%d.pdb" % (stem, i) for i in range(count)]
        found = sorted(glob.glob(glob.escape(stem) + "_sample*.pdb"))
        return found or ([base + ".pdb"] if len(seeds) == 1 else [])
    with open(batch, "w") as f:
        if ef2:
            for sd in seeds: f.write("%s %s --seed=%d\n" % (files(sd)[0], job, sd))
        else: f.write("%s.pdb %s\n" % (base, job))
    cmd = [binary] + shared + extra + ([] if ef2 else ["--seeds=" + ",".join(map(str, seeds))]) + ["--batch=" + batch]
    # the reference's folds do not change: kept in --keep, they are read back when the same command made them
    stamp = os.path.join(work, tag + ".cmd")
    key = repr((cmd, job, seeds, os.getcwd()))
    if tag == "ref":
        # A rebuilt executable at the same path must invalidate the cache.
        with open(shutil.which(binary) or binary, "rb") as f:
            key += hashlib.sha256(f.read()).hexdigest()
    def have():
        return all(paths and all(os.path.isfile(o) and os.path.getsize(o) for o in paths)
                   for paths in map(files, seeds))
    if not (tag == "ref" and os.path.exists(stamp) and open(stamp).read() == key and have()):
        if os.path.exists(stamp):
            os.remove(stamp)
        for sd in seeds:
            for o in files(sd):
                if os.path.exists(o): os.remove(o)
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        open(os.path.join(work, tag + ".log"), "w").write(r.stdout)
        if r.returncode or not have():
            sys.stderr.write("%s: exit %d, structures missing; log %s\n" % (" ".join(cmd), r.returncode, os.path.join(work, tag + ".log")))
            sys.exit(2)
        open(stamp, "w").write(key)
    return {sd: [read_ca(o) for o in files(sd)] for sd in seeds}


def main():
    argv = sys.argv[1:]
    shared = []
    if "--" in argv: k = argv.index("--"); shared = argv[k + 1:]; argv = argv[:k]
    opt = {"seeds": "1-12", "anchor": "42", "ref-args": "", "new-args": "", "keep": "", "plddt-drop": ""}
    for a in argv:
        if not a.startswith("--") or "=" not in a: raise SystemExit(__doc__)
        k, v = a[2:].split("=", 1); opt[k] = v
    for need in ("ref", "new", "input"):
        if need not in opt: raise SystemExit(__doc__)
    try:
        import numpy  # Check the scoring dependency before running either model.
    except ImportError:
        raise SystemExit("seedspread requires numpy for RMSD scoring") from None
    limit = float(opt["plddt-drop"]) if opt["plddt-drop"] else None
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        raise SystemExit("--plddt-drop must be finite and nonnegative")
    seeds = parse_seeds(opt["seeds"]); anchor = int(opt["anchor"])
    if anchor in seeds: raise SystemExit("--anchor must not be one of --seeds")
    lines = [l for l in open(opt["input"]).read().split("\n") if l.strip()]
    job = lines[-1].split(" ", 1)[1]
    work = opt["keep"] or tempfile.mkdtemp(prefix="seedspread-")
    os.makedirs(work, exist_ok=True)
    ref = run(opt["ref"], shlex.split(opt["ref-args"]), shared, job, [anchor] + seeds, "ref", work)
    new = run(opt["new"], shlex.split(opt["new-args"]), shared, job, seeds, "new", work)
    score(ref, new, seeds, anchor, work, limit)


def paired_plddt(ref, new, seeds):
    """Mean pLDDT paired by seed: (deltas new - ref in seed order, median and MAD without the flips, the flips).

    A 12-seed mean hides what a seed-by-seed view shows. An input can have confidence basins a point apart, and which
    one a seed falls into is chaotic: three seeds changing basin moved the mean by 0.2 where nine agreed to 0.02
    (1,400 tokens, 2026-12-16). A seed is set aside as a POSSIBLE flip when its delta is more than four spreads from
    the median, the spread the larger of the deltas' MAD and the standard error a paired delta has from its samples
    alone: that says its confidence moved unlike the others', not why."""
    mean = lambda v: sum(v) / len(v)
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2
    pl = lambda runs: [sum(b) / len(b) for _, b in runs]
    delta = {sd: mean(pl(new[sd])) - mean(pl(ref[sd])) for sd in seeds}
    within = []      # each side's variance of a seed's mean, from its samples (none where a seed has one structure)
    for runs in (ref, new):
        v = [sum((x - mean(pl(runs[sd]))) ** 2 for x in pl(runs[sd])) / (len(runs[sd]) - 1) / len(runs[sd])
             for sd in seeds if len(runs[sd]) > 1]
        within.append(mean(v) if v else 0.0)
    se = math.sqrt(sum(within))
    m = med(list(delta.values())); mad = med([abs(d - m) for d in delta.values()])
    spread = max(mad, se)      # (0 with one structure a seed and deltas that agree: then nothing is set aside)
    flips = [sd for sd in seeds if spread > 0 and abs(delta[sd] - m) > 4 * spread]
    kept = [delta[sd] for sd in seeds if sd not in flips] or list(delta.values())
    m = med(kept); mad = med([abs(d - m) for d in kept])
    return delta, m, mad, flips


def score(ref, new, seeds, anchor, work, limit=None):
    """Score loaded predictions so reporting changes can reuse saved folds."""
    delta, pair_med, pair_mad, flips = paired_plddt(ref, new, seeds)
    anchor_s = ref[anchor][0]; a_xyz = anchor_s[0]
    ref = [anchor_s] + [x for sd in seeds for x in ref[sd]]
    new = [x for sd in seeds for x in new[sd]]
    d_ref = [distance(x, ref[0]) for x in ref[1:]]
    d_new = [distance(x, ref[0]) for x in new]
    pl_ref = [sum(b) / len(b) for _, b in ref[1:]]
    pl_new = [sum(b) / len(b) for _, b in new]
    n = len(d_new)
    mean = lambda v: sum(v) / len(v)
    sd = lambda v: math.sqrt(sum((x - mean(v)) ** 2 for x in v) / max(1, len(v) - 1))
    p = mann_whitney_greater(d_new, d_ref)
    dpl = mean(pl_new) - mean(pl_ref)
    se = math.sqrt(sd(pl_new) ** 2 / n + sd(pl_ref) ** 2 / len(d_ref))
    c1 = p >= 0.05
    c2 = pct(d_new, 0.5) <= pct(d_ref, 0.9)
    multi = len(ref[0].chains) > 1
    if multi:
        k_ref = [chain_distance(x, ref[0]) for x in ref[1:]]; k_new = [chain_distance(x, ref[0]) for x in new]
        pk = mann_whitney_greater(k_new, k_ref)
        c3 = pk >= 0.05 and pct(k_new, 0.5) <= pct(k_ref, 0.9)
    print("seed-spread test: %d tokens' CA atoms, %d seeds, %d structures, anchor seed %d (%s)" % (len(a_xyz), len(seeds), n, anchor, work))
    for name, d, pl in (("ref", d_ref, pl_ref), ("new", d_new, pl_new)):
        print("  %s  CA RMSD to anchor: median %.3f  mean %.3f  p10 %.3f  p90 %.3f  max %.3f A   mean pLDDT %.2f (sd %.2f)"
              % (name, pct(d, 0.5), mean(d), pct(d, 0.1), pct(d, 0.9), max(d), mean(pl), sd(pl)))
    print("  1. new not farther than ref (Mann-Whitney, one-sided p = %.3f, needs >= 0.05): %s" % (p, "ok" if c1 else "FAIL"))
    print("  2. new's median %.3f <= ref's 90th percentile %.3f: %s" % (pct(d_new, 0.5), pct(d_ref, 0.9), "ok" if c2 else "FAIL"))
    ok = c1 and c2
    if multi:
        print("  3. each chain alone (%d chains): ref median %.3f p90 %.3f, new median %.3f p90 %.3f A, p = %.3f: %s"
              % (len(ref[0].chains), pct(k_ref, 0.5), pct(k_ref, 0.9), pct(k_new, 0.5), pct(k_new, 0.9), pk, "ok" if c3 else "FAIL"))
        ok = ok and c3
    print("  mean pLDDT new - ref = %+.2f (2 SE %.2f)" % (dpl, 2 * se))
    # (after the lines older logs have, which stay as they were)
    print("  paired by seed, new - ref (seeds %s): %s" % (",".join(map(str, seeds)), " ".join("%+.2f" % delta[sd] for sd in seeds)))
    print("  paired median %+.2f (MAD %.2f) over %d seeds%s" % (pair_med, pair_mad, len(seeds) - len(flips),
          "; %d set aside as possible basin flips: %s" % (len(flips), ", ".join("seed %d %+.2f" % (sd, delta[sd]) for sd in flips)) if flips else "; none set aside"))
    if limit is not None:
        print("  optional pLDDT drop limit %.2f: %s" % (limit, "ok" if dpl >= -limit else "FAIL"))
        ok = ok and dpl >= -limit
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
