"""CPU checks for the optional Atlas TSV export against the published table."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as parquet

from annotate_sae import CODEBOOK


def check(work, table):
    script = Path(__file__).with_name("annotate_sae.py").resolve()
    cmd = [sys.executable, script, "--prefix=p", f"--annotations={table}"]
    report = work / "p_features.tsv"
    metadata = work / "p_sae.json"

    def reject(message, *args):
        before = report.read_bytes() if report.exists() else None
        run = subprocess.run([*cmd, *args], cwd=work, text=True, capture_output=True)
        assert run.returncode == 2 and message in run.stderr, run.stderr
        assert (report.read_bytes() if report.exists() else None) == before

    reject("rerun cf-plm")
    meta = dict(CODEBOOK, normalized=True, fasta=True, residues=3)
    for field, value in [("encoder_fingerprint", "98e96015e4e66c42"), ("layer", 59), ("residual_update", True)]:
        metadata.write_text(json.dumps({**meta, field: value}))
        reject("applies only")

    columns = parquet.read_table(table, columns=["feature_id", "summary", "category"]).to_pylist()
    null = next(row for row in columns if row["category"] is None)
    multi = next(row for row in columns if "\n" in row["summary"] and row["category"])
    ids = np.tile(np.arange(64, dtype=np.int32), (3, 1))
    ids[:, 0] = null["feature_id"]
    ids[:, 2] = multi["feature_id"]
    values = np.zeros_like(ids, dtype=np.float32)
    values[:, :3] = [0.25, 0, 4]  # scaling can change the order of nonzero scores
    metadata.write_text(json.dumps(meta))
    np.save(work / "p_sae_ids.npy", ids)
    np.save(work / "p_sae_values.npy", values)
    (work / "p_ids.txt").write_text("first\nsecond\n")
    np.save(work / "p_offsets.npy", np.array([0, 2, 3], dtype=np.int64))
    subprocess.run(cmd, cwd=work, check=True)
    with report.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [(r["record_id"], r["residue"]) for r in rows] == [
        (name, n) for name, n in [("first", "1"), ("first", "2"), ("second", "1")] for _ in range(2)]
    for row, ref, value in zip(rows, [null, multi] * 3, [0.25, 4] * 3):
        assert int(row["feature_id"]) == ref["feature_id"] and float(row["activation"]) == value
        assert row["category"] == (ref["category"] or "")
        assert row["summary"] == " ".join(ref["summary"].splitlines())

    reject("overwrite", "--out=p_sae_ids.npy")
    reject("official", "--annotations=p_ids.txt")
    np.save(work / "p_offsets.npy", np.array([0, 2, 4], dtype=np.int64))
    reject("offsets")
    # A new --sequence export can share a prefix with stale FASTA side files.
    metadata.write_text(json.dumps({**meta, "fasta": False}))
    subprocess.run([*cmd, "--top-k=1", "--out=solo.tsv"], cwd=work, check=True)
    with (work / "solo.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [r["record_id"] for r in rows] == ["sequence"] * 3
    assert all(float(r["activation"]) == 0.25 for r in rows)
    ids[-1, -1] = 16384
    np.save(work / "p_sae_ids.npy", ids)
    reject("outside")
    np.save(work / "p_sae_ids.npy", ids.astype(np.int64))
    reject("int32")
    print("PASS Atlas annotations, sequence and FASTA positions, scaling order and refusals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        check(Path(tmp), args.annotations.resolve())
