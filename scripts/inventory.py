#!/usr/bin/env python3
"""Survey every AlphaGenome feature file produced in 2025 and report what each holds.

Prints counts only: no variant coordinates, no per-record values. The point is to
establish which source backs which number in the 2025 README, before anything is
rebuilt on top of it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FEATURES = ["center_mask_atac", "H3K4me3", "H3K27ac", "gene_lfc", "splice"]

# Every place 2025 wrote AlphaGenome variant scores to, labelled by what it looks like.
SOURCES = {
    "json  (run 1)": ["json/alphagenome_ctl_results.json", "json/alphagenome_pos_results.json"],
    "json2 (run 2)": ["json2/alphagenome_ctl_results.json", "json2/alphagenome_pos_results.json"],
    "json3 (run 3)": [
        "json3/alphagenome_ctl_results_0k_3k.json",
        "json3/alphagenome_pos_results_0k_3k.json",
    ],
    "hpc (run 4)": sorted(
        [f"hpc_run/alphagenome_ctl_results_part{i}.json" for i in range(1, 11)]
        + [f"hpc_run/alphagenome_pos_results_part{i}.json" for i in range(1, 6)]
    ),
}


def load_lenient(path: Path) -> dict:
    """Parse JSON that may carry bare NaN/Infinity tokens, as the 2025 writer emitted."""
    text = path.read_text()
    try:
        return json.loads(text)
    except ValueError:
        text = re.sub(r"\bNaN\b", "null", text)
        text = re.sub(r"-?\bInfinity\b", "null", text)
        return json.loads(text)


def collect(root: Path, rel_paths: list[str]) -> tuple[dict, dict, list[str]]:
    """Merge the files of one source into {id: record}, split by label, noting gaps."""
    control: dict[str, dict] = {}
    pathogenic: dict[str, dict] = {}
    missing: list[str] = []
    for rel in rel_paths:
        path = root / rel
        if not path.exists():
            missing.append(rel)
            continue
        target = control if "ctl" in path.name else pathogenic
        for vid, record in load_lenient(path).items():
            target[vid] = record
    return control, pathogenic, missing


def feature_gaps(records: dict) -> dict[str, int]:
    """How many records lack a usable value for each of the five features."""
    return {
        name: sum(
            1
            for rec in records.values()
            if rec.get(name) is None or rec.get(name) != rec.get(name)  # None or NaN
        )
        for name in FEATURES
    }


def complete_rows(records: dict) -> int:
    """Records that survive the 2025 dropna rule: all five features present."""
    return sum(
        1
        for rec in records.values()
        if all(rec.get(n) is not None and rec.get(n) == rec.get(n) for n in FEATURES)
    )


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "alphagenome_project/hg38")
    if not root.is_dir():
        print(f"feature root not found: {root}", file=sys.stderr)
        return 1

    print(f"feature root: {root}\n")
    surveyed: dict[str, tuple[dict, dict]] = {}

    for label, rel_paths in SOURCES.items():
        control, pathogenic, missing = collect(root, rel_paths)
        if not control and not pathogenic:
            print(f"{label}: no files found\n")
            continue
        surveyed[label] = (control, pathogenic)

        print(f"{label}")
        if missing:
            print(f"  missing files: {len(missing)}")
        for name, records in (("benign/control", control), ("pathogenic", pathogenic)):
            usable = complete_rows(records)
            gaps = {k: v for k, v in feature_gaps(records).items() if v}
            gap_note = f"  gaps: {gaps}" if gaps else ""
            print(f"  {name:16s} scored={len(records):5d}  all-5-features={usable:5d}{gap_note}")
        print(f"  combined usable rows: {complete_rows(control) + complete_rows(pathogenic)}")
        print()

    # Which sources are subsets of which? That tells us whether the runs are
    # independent samples or one growing sample.
    print("overlap between sources, by variant id")
    labels = list(surveyed)
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            for arm, idx in (("control", 0), ("pathogenic", 1)):
                ids_a = set(surveyed[a][idx])
                ids_b = set(surveyed[b][idx])
                if not ids_a or not ids_b:
                    continue
                shared = len(ids_a & ids_b)
                smaller = min(len(ids_a), len(ids_b))
                verdict = "subset" if shared == smaller else "partial" if shared else "disjoint"
                print(
                    f"  {a:14s} vs {b:14s} {arm:11s} shared={shared:5d} "
                    f"of {len(ids_a):5d}/{len(ids_b):5d}  {verdict}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
