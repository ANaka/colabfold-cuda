#!/usr/bin/env python3
"""The accuracy rule for a named 8-bit or approximate mode: pooled over models, the paired change in the share of
acceptable interfaces (top-ranked sample, DockQ >= 0.23) must have its whole 95% interval above -2 points.

  python3 bench/foldbench/pool.py <default run>:<mode run> [<default run>:<mode run> ...]

One pair of scored run folders (score.py's) per model; a model run at several seeds, one folder a seed, is
<default>,<default>:<mode>,<mode>, its seeds' interfaces counted together and resampled with their target. The interval is a paired percentile bootstrap: 20,000 resamples
of the targets within each model, both runs of a pair on the same targets, the models then pooled over interfaces."""
import csv, math, os, sys
import numpy as np

FILES = ("interface_protein_protein_ost.csv", "interface_antibody_antigen_ost.csv", "interface_protein_peptide_ost.csv",
         "interface_protein_dna_dockqv2.csv", "interface_protein_rna_dockqv2.csv")
CUT, MARGIN, DRAWS = 0.23, -2.0, 20000


def _score_key(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return math.inf
    return -v if math.isfinite(v) else math.inf


def top(run):
    """(target, chain, chain) -> DockQ in the one sample the model ranks first of the target (ties: the lowest seed, then
    sample); an interface that sample has no score for is reported, never taken from another sample"""
    best, out, seen = {}, {}, set()
    with open(os.path.join(run, "eval/run/prediction_reference.csv")) as fp:
        for r in csv.DictReader(fp):
            rank = (_score_key(r["ranking_score"]), int(float(r["seed"])), int(float(r["sample"])))
            if r["pdb_id"] not in best or rank < best[r["pdb_id"]]: best[r["pdb_id"]] = rank
    for f in FILES:
        p = os.path.join(run, "eval/run/raw", f)
        if not os.path.exists(p): continue
        with open(p) as fp:
            for r in csv.DictReader(fp):
                k = (r["pdb_id"], r["interface_chain_id_1"], r["interface_chain_id_2"])
                seen.add(k)
                if k[0] not in best or (int(float(r["seed"])), int(float(r["sample"]))) != best[k[0]][1:]: continue
                if r["dockq_score"]:
                    v = float(r["dockq_score"])
                    if math.isfinite(v) and 0 <= v <= 1: out[k] = v
    if seen - out.keys(): print(f"  {os.path.basename(os.path.normpath(run))}: no DockQ in the top sample for {len(seen - out.keys())} interfaces: {sorted(seen - out.keys())[:4]}")
    return out


def main(pairs):
    rng, models = np.random.default_rng(0), []
    for p in pairs:
        a, b = p.split(":")
        a, b = a.split(","), b.split(",")
        if len(a) != len(b): sys.exit(f"{p}: as many default runs as mode runs")
        A, B = ({k + (i,): v for i, r in enumerate(rs) for k, v in top(r).items()} for rs in (a, b))
        b = os.path.normpath(b[0])
        keys = sorted(A.keys() | B.keys())
        if not A.keys() & B.keys(): sys.exit(f"{p}: no interface scored in both")
        if len(keys) != len(A.keys() & B.keys()):         # (an unscored one is no acceptable one: dropping it would hide a loss)
            print(f"  {os.path.basename(b)}: {len(keys) - len(A.keys() & B.keys())} interfaces scored in one run only, counted as not acceptable in the other")
        targets = sorted({k[0] for k in keys}); at = {t: i for i, t in enumerate(targets)}
        x = np.zeros((len(targets), 3))                       # interfaces, acceptable by default, acceptable in the mode
        for k in keys: x[at[k[0]]] += (1, A.get(k, 0) >= CUT, B.get(k, 0) >= CUT)
        s = np.stack([x[rng.integers(len(x), size=(1000, len(x)))].sum(1) for _ in range(DRAWS // 1000)]).reshape(-1, 3)
        models.append((os.path.basename(b), x.sum(0), s))
    def line(name, t, s):
        d = 100 * (s[:, 2] - s[:, 1]) / s[:, 0]; lo, hi = np.percentile(d, (2.5, 97.5))
        print(f"{name:32s} {int(t[0]):5d} interfaces  {100*t[1]/t[0]:5.1f}% -> {100*t[2]/t[0]:5.1f}%  {100*(t[2]-t[1])/t[0]:+5.2f} points  [{lo:+.2f}, {hi:+.2f}]")
        return lo
    for m in models: line(*m)
    lo = line("pooled", sum(m[1] for m in models), sum(m[2] for m in models))
    print("PASS" if lo > MARGIN else "FAIL", f"(the interval's low end must be above {MARGIN:g} points)")
    return 0 if lo > MARGIN else 1


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
