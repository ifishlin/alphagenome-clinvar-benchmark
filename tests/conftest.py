"""Synthetic fixtures. No test in this suite reads the real dataset.

Tests that depend on real data fail for two reasons at once — a bug, or a missing file —
and the message does not say which. Everything here is generated, so a failure means the
code is wrong.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agpatho.data import FEATURES  # noqa: E402


def make_records(n: int, label_seed: int, genes: list[str], rng) -> dict:
    """Records shaped like the scoring jobs' output, including the ``_meta`` block."""
    records = {}
    for i in range(n):
        gene = genes[i % len(genes)]
        records[f"v{label_seed}_{i}"] = {
            "_meta": {
                "chrom": f"chr{1 + i % 22}",
                "pos": 1_000_000 + i * 97,
                "ref": "A" if i % 3 else "AT",
                "alt": "G" if i % 3 else "A",
                "id": f"v{label_seed}_{i}",
                "nearest_gene": gene,
                "nearest_gene_id": f"ENSG{i:011d}",
                "gene_start": 999_000.0,
                "gene_end": 1_010_000.0,
                "gene_strand": "+",
                "gene_type": "protein_coding" if i % 5 else "lncRNA",
                "distance_bp": 0.0,
                "note": None,
            },
            **{name: float(rng.normal(label_seed, 1.0)) for name in FEATURES},
        }
    return records


@pytest.fixture
def synthetic_raw(tmp_path):
    """A raw-data tree with one benign and one pathogenic file under ``json2/``.

    The two classes are drawn from normal distributions one unit apart, so a classifier
    should beat chance without reaching ceiling.
    """
    rng = np.random.default_rng(0)
    root = tmp_path / "raw"
    (root / "json2").mkdir(parents=True)
    benign = make_records(60, 0, [f"GENE{i}" for i in range(12)], rng)
    patho = make_records(60, 1, [f"GENE{i}" for i in range(12, 24)], rng)
    (root / "json2" / "alphagenome_ctl_results.json").write_text(json.dumps(benign))
    (root / "json2" / "alphagenome_pos_results.json").write_text(json.dumps(patho))
    return root


@pytest.fixture
def synthetic_frame():
    """A loaded table, already carrying the derived positional columns.

    Genes repeat across rows so that a gene-held-out split has something to hold out.
    """
    rng = np.random.default_rng(1)
    n = 240
    labels = np.tile([0, 1], n // 2)
    genes = [f"GENE{i % 30}" for i in range(n)]
    frame = pd.DataFrame(
        {
            "id": [f"v{i}" for i in range(n)],
            "label": labels,
            "chrom": ["chr1"] * n,
            "pos": np.arange(n) * 100 + 1_000,
            "ref": ["A" if lab == 0 else "AGGT" for lab in labels],
            "alt": ["G"] * n,
            "nearest_gene": genes,
            "nearest_gene_id": [f"ENSG{i:011d}" for i in range(n)],
            "gene_type": ["protein_coding"] * n,
            "distance_bp": np.zeros(n),
            **{name: rng.normal(labels, 1.0) for name in FEATURES},
        }
    )
    from agpatho.features import add_positional_features

    return add_positional_features(frame)
