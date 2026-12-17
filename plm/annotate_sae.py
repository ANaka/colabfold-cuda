"""Join cf-plm's sparse outputs to Biohub's ESM Atlas feature descriptions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


# Only the spotlight SAE has these feature meanings. Even layer 60 of the
# all-layer release has different weights. See plm/README.md for the pinned downloads.
MODEL = "biohub/ESMC-6B-sae-layer60-k64-codebook16384"
CODEBOOK = dict(model="esmc-6b", layer=60, codebook_dim=16384, k=64,
                residual_update=False, encoder_fingerprint="1c3e54282ff9b529")
TABLE_SHA256 = "71cecaacc171ad6f17e8e5385403e4467ea6861668b5d596b5da728b1be07b8b"


def read_table(path):
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        raise ValueError("install pyarrow to read the annotation table") from None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != TABLE_SHA256:
            raise ValueError("expected the official biohub/ESMC-SAE-Features Parquet file (see plm/README.md)")
        f.seek(0)
        table = parquet.ParquetFile(f).read(columns=["feature_id", "category", "summary"])
    # Index by feature_id, never by physical Parquet row. Some categories are null.
    return {row["feature_id"]: (row["category"] or "", " ".join(row["summary"].splitlines()))
            for row in table.to_pylist()}


def load_array(path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"expected a single NumPy array in {path}")
    return array


def read_export(prefix):
    metadata = Path(f"{prefix}_sae.json")
    if not metadata.is_file():
        raise ValueError(f"missing {metadata}, rerun cf-plm with --sae to record the encoder fingerprint")
    meta = json.loads(metadata.read_text())
    if not isinstance(meta, dict) or any(meta.get(key) != value for key, value in CODEBOOK.items()):
        raise ValueError(f"the annotation table applies only to {MODEL}, check the checkpoint and layer")
    n = meta.get("residues")
    if type(n) is not int or n < 1 or type(meta.get("fasta")) is not bool or type(meta.get("normalized")) is not bool:
        raise ValueError(f"invalid export metadata in {metadata}")
    ids = load_array(f"{prefix}_sae_ids.npy")
    values = load_array(f"{prefix}_sae_values.npy")
    if (ids.shape != (n, CODEBOOK["k"]) or values.shape != ids.shape
            or ids.dtype != np.int32 or values.dtype != np.float32):
        raise ValueError(f"expected int32 IDs and float32 values with shape ({n}, 64)")
    if meta["fasta"]:
        names = Path(f"{prefix}_ids.txt").read_text(encoding="utf-8").splitlines()
        offsets = load_array(f"{prefix}_offsets.npy")
        if (not names or not all(names) or offsets.dtype != np.int64 or offsets.shape != (len(names) + 1,)
                or offsets[0] != 0 or offsets[-1] != n or np.any(offsets[1:] <= offsets[:-1])):
            raise ValueError("invalid FASTA record IDs or offsets")
    else:
        names, offsets = ["sequence"], [0, n]
    return ids, values, names, offsets


def write_rows(output, export, descriptions, top_k):
    ids, values, names, offsets = export
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(("record_id", "residue", "feature_id", "activation", "category", "summary"))
    for name, start, end in zip(names, offsets, offsets[1:]):
        for pos in range(start, end, 4096):
            stop = min(end, pos + 4096)
            features, scores = ids[pos:stop], values[pos:stop]
            if np.any(features < 0) or np.any(features >= CODEBOOK["codebook_dim"]):
                raise ValueError("feature ID outside the Atlas codebook")
            if not np.isfinite(scores).all() or np.any(scores < 0):
                raise ValueError("expected finite, nonnegative activations")
            for residue, (row, activations) in enumerate(zip(features, scores), pos - start + 1):
                # Keep the original raw ranking even for --sae-normalize exports.
                for j in np.flatnonzero(activations)[:top_k]:
                    feature = int(row[j])
                    writer.writerow((name, residue, feature, format(float(activations[j]), ".9g"),
                                     *descriptions[feature]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, help="the --out prefix used by cf-plm")
    parser.add_argument("--annotations", type=Path, required=True, help="Biohub uniref90_feature_table.parquet")
    parser.add_argument("--out", type=Path, help="output TSV (default PREFIX_features.tsv)")
    parser.add_argument("--top-k", type=int, default=64, help="first K positive features per residue in export order")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 64:
        parser.error("--top-k must be between 1 and 64")
    out = args.out or Path(f"{args.prefix}_features.tsv")
    try:
        inputs = [args.annotations] + [Path(args.prefix + suffix) for suffix in
                  ("_sae.json", "_sae_ids.npy", "_sae_values.npy", "_embeddings.npy", "_ids.txt", "_offsets.npy")]
        if out.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("--out would overwrite an input file")
        export = read_export(args.prefix)
        descriptions = read_table(args.annotations)
        # A malformed late record must not leave a plausible partial report.
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            report = Path(tmp) / "features.tsv"
            with report.open("w", encoding="utf-8", newline="") as f:
                write_rows(f, export, descriptions, args.top_k)
            report.replace(out)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
