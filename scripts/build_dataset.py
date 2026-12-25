#!/usr/bin/env python3
"""Turn the raw AlphaGenome scoring output into the one table every experiment reads.

The raw files are batches of JSON written by the scoring jobs, one record per variant.
This script merges a run, drops records missing any of the five scores, derives the
annotation-only columns, and writes a single compressed CSV together with a provenance
note recording where every number came from.

    python scripts/build_dataset.py --source run_5k

Writing the table once, instead of re-parsing JSON in every script, means the row count
quoted in the README and the row count a model trains on cannot drift apart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from agpatho.data import DEFAULT_SOURCE, SOURCES, load_source  # noqa: E402
from agpatho.features import add_positional_features  # noqa: E402

DEFAULT_RAW = REPO / "data" / "raw"
DEFAULT_OUT = REPO / "data" / "processed"


def file_digest(path: Path) -> str:
    """A short content hash, so a rebuilt table can be matched to its inputs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE, choices=sorted(SOURCES))
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw JSON root")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args()

    if not args.raw.is_dir():
        print(f"raw data not found: {args.raw}", file=sys.stderr)
        print("See data/README.md for how to obtain it.", file=sys.stderr)
        return 1

    data, report = load_source(args.raw, args.source)
    if data.empty:
        print(f"no usable rows for source {args.source!r}", file=sys.stderr)
        return 1
    data = add_positional_features(data)

    args.out.mkdir(parents=True, exist_ok=True)
    table_path = args.out / f"{args.source}.csv.gz"
    data.to_csv(table_path, index=False, compression="gzip")

    inputs = {}
    for paths in SOURCES[args.source].values():
        for rel in paths:
            path = args.raw / rel
            if path.exists():
                inputs[rel] = {"bytes": path.stat().st_size, "sha256_16": file_digest(path)}

    provenance = {
        "source": args.source,
        "built_on": date.today().isoformat(),
        "rows": int(len(data)),
        "benign": int((data.label == 0).sum()),
        "pathogenic": int((data.label == 1).sum()),
        "distinct_nearest_genes": int(data.nearest_gene.nunique()),
        "dropped_incomplete_by_feature": report.incomplete_by_feature,
        "inputs": inputs,
    }
    (args.out / f"{args.source}.provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    print("\n".join(report.as_lines()))
    print(f"\nwrote {table_path} ({table_path.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {args.out / f'{args.source}.provenance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
