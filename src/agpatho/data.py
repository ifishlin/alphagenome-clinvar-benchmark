"""Load the AlphaGenome feature files into a labelled table, counting every drop.

A 2025 run scored ClinVar variants with AlphaGenome and wrote the scores to JSON in
batches. Four partial runs survive on disk. This module turns any one of them into a
single table and reports how many records were lost at each step, so a sample count in
a report can always be traced back to the file it came from.

Each record also carries the gene nearest to the variant. That field is what makes a
gene-grouped split possible, and a gene-grouped split is what tells us whether the
classifier has learned about variants or only about genes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

#: The five AlphaGenome-derived features the 2025 classifier used.
FEATURES: tuple[str, ...] = ("center_mask_atac", "H3K4me3", "H3K27ac", "gene_lfc", "splice")

#: Fields copied out of each record's ``_meta`` block.
META_FIELDS: tuple[str, ...] = (
    "chrom",
    "pos",
    "ref",
    "alt",
    "nearest_gene",
    "nearest_gene_id",
    "gene_type",
    "distance_bp",
)

BENIGN, PATHOGENIC = 0, 1

#: Each scoring run that survives on disk, as {name: {label: [relative paths]}}.
#: run_1k ⊂ run_3k ⊂ run_5k: one sample of 5,000 per class, saved in growing batches.
#: "early" is a separate, earlier sample that only partly overlaps the others.
SOURCES: dict[str, dict[int, list[str]]] = {
    "early": {
        BENIGN: ["json/alphagenome_ctl_results.json"],
        PATHOGENIC: ["json/alphagenome_pos_results.json"],
    },
    "run_1k": {
        BENIGN: ["json2/alphagenome_ctl_results.json"],
        PATHOGENIC: ["json2/alphagenome_pos_results.json"],
    },
    "run_3k": {
        BENIGN: ["json3/alphagenome_ctl_results_0k_3k.json"],
        PATHOGENIC: ["json3/alphagenome_pos_results_0k_3k.json"],
    },
    "run_5k": {
        BENIGN: [f"hpc_run/alphagenome_ctl_results_part{i}.json" for i in range(1, 11)],
        PATHOGENIC: [f"hpc_run/alphagenome_pos_results_part{i}.json" for i in range(1, 6)],
    },
}

#: The run used for every headline result, unless a script says otherwise.
DEFAULT_SOURCE = "run_5k"


@dataclass
class LoadReport:
    """How a source went from raw records to usable rows, class by class."""

    source: str
    files_read: int = 0
    files_missing: list[str] = field(default_factory=list)
    scored: dict[int, int] = field(default_factory=dict)
    after_dedup: dict[int, int] = field(default_factory=dict)
    after_dropna: dict[int, int] = field(default_factory=dict)
    incomplete_by_feature: dict[str, int] = field(default_factory=dict)
    without_gene: int = 0

    def as_lines(self) -> list[str]:
        names = {BENIGN: "benign", PATHOGENIC: "pathogenic"}
        lines = [f"source {self.source}: {self.files_read} file(s) read"]
        if self.files_missing:
            lines.append(f"  missing: {', '.join(self.files_missing)}")
        for label in (BENIGN, PATHOGENIC):
            lines.append(
                f"  {names[label]:10s} scored {self.scored.get(label, 0):5d}"
                f" -> deduped {self.after_dedup.get(label, 0):5d}"
                f" -> usable {self.after_dropna.get(label, 0):5d}"
            )
        gaps = {k: v for k, v in self.incomplete_by_feature.items() if v}
        if gaps:
            lines.append(f"  records missing a feature: {gaps}")
        if self.without_gene:
            lines.append(f"  usable rows with no nearest gene: {self.without_gene}")
        lines.append(f"  usable total: {sum(self.after_dropna.values())}")
        return lines

    def as_markdown(self) -> str:
        """The data-flow table, so a sample count in the README has a source."""
        names = {BENIGN: "benign", PATHOGENIC: "pathogenic"}
        rows = [
            "| class | scored | after dedup | after dropping incomplete rows |",
            "| --- | ---: | ---: | ---: |",
        ]
        for label in (BENIGN, PATHOGENIC):
            rows.append(
                f"| {names[label]} | {self.scored.get(label, 0):,} |"
                f" {self.after_dedup.get(label, 0):,} | {self.after_dropna.get(label, 0):,} |"
            )
        rows.append(
            f"| **total** | **{sum(self.scored.values()):,}** |"
            f" **{sum(self.after_dedup.values()):,}** | **{sum(self.after_dropna.values()):,}** |"
        )
        return "\n".join(rows)


def _load_lenient(path: Path) -> dict:
    """Parse JSON that may carry bare NaN or Infinity tokens, as the 2025 writer emitted."""
    text = path.read_text()
    try:
        return json.loads(text)
    except ValueError:
        text = re.sub(r"\bNaN\b", "null", text)
        text = re.sub(r"-?\bInfinity\b", "null", text)
        return json.loads(text)


def _is_usable(value: object) -> bool:
    """A feature value counts only if it is present and not NaN."""
    return value is not None and value == value


def load_source(root: Path, source: str = DEFAULT_SOURCE) -> tuple[pd.DataFrame, LoadReport]:
    """Read one scoring run into a table of id, label, gene metadata and the five features.

    Returns the usable rows and a report of what was dropped on the way. Rows keep their
    variant id and nearest gene so that a later split can hold out whole genes.
    """
    if source not in SOURCES:
        raise KeyError(f"unknown source {source!r}; known: {sorted(SOURCES)}")

    report = LoadReport(source=source)
    incomplete = dict.fromkeys(FEATURES, 0)
    frames = []

    for label, rel_paths in SOURCES[source].items():
        records: dict[str, dict] = {}
        raw_count = 0
        for rel in rel_paths:
            path = root / rel
            if not path.exists():
                report.files_missing.append(rel)
                continue
            report.files_read += 1
            batch = _load_lenient(path)
            raw_count += len(batch)
            records.update(batch)  # later batches win; ids are unique per run

        report.scored[label] = raw_count
        report.after_dedup[label] = len(records)

        rows = []
        for vid, record in records.items():
            for name in FEATURES:
                if not _is_usable(record.get(name)):
                    incomplete[name] += 1
            if not all(_is_usable(record.get(name)) for name in FEATURES):
                continue
            meta = record.get("_meta") or {}
            rows.append(
                {
                    "id": str(vid),
                    "label": label,
                    **{k: meta.get(k) for k in META_FIELDS},
                    **{n: float(record[n]) for n in FEATURES},
                }
            )

        report.after_dropna[label] = len(rows)
        if rows:
            frames.append(pd.DataFrame(rows))

    report.incomplete_by_feature = incomplete
    columns = ["id", "label", *META_FIELDS, *FEATURES]
    if not frames:
        return pd.DataFrame(columns=columns), report

    data = pd.concat(frames, ignore_index=True)[columns]
    report.without_gene = int(data["nearest_gene"].isna().sum())
    return data, report


def load_processed(processed_dir: Path, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    """Read a table built by ``scripts/build_dataset.py``.

    Every experiment reads the dataset through this function rather than parsing the raw
    JSON again, so the row count in the README is the row count the models train on.
    """
    path = Path(processed_dir) / f"{source}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first:\n"
            f"    python scripts/build_dataset.py --source {source}"
        )
    data = pd.read_csv(path, dtype={"id": str, "chrom": str, "ref": str, "alt": str})
    return data


def feature_matrix(data: pd.DataFrame):
    """Split a loaded table into the feature array and the label array."""
    return data[list(FEATURES)].to_numpy(dtype=float), data["label"].to_numpy(dtype=int)


def gene_groups(data: pd.DataFrame):
    """The grouping key for a gene-held-out split.

    Rows with no nearest gene fall back to their own variant id, which keeps them in a
    group of one rather than silently pooling them together.
    """
    gene = data["nearest_gene"]
    return gene.where(gene.notna(), "__nogene_" + data["id"].astype(str)).to_numpy()
