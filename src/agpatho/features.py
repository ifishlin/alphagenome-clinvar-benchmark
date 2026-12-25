"""Feature sets to compare, including one that uses no model output at all.

The point of this module is the baseline. AlphaGenome's five scores are only worth
something if they beat what you can read straight off the variant: how long it is,
whether it is an indel, how far it sits from the nearest gene. Those columns need no
model, no API key and no GPU, so they set the bar the scores have to clear.
"""
from __future__ import annotations

import pandas as pd

from .data import FEATURES

#: Columns derived from the variant's own coordinates, available without any model.
POSITIONAL_NUMERIC: tuple[str, ...] = ("distance_bp", "variant_length", "is_indel")
POSITIONAL_CATEGORICAL: tuple[str, ...] = ("gene_type",)


def add_positional_features(data: pd.DataFrame) -> pd.DataFrame:
    """Derive the annotation-only columns from ref/alt and the gene metadata.

    ``variant_length`` is the absolute change in allele length, so a 10 bp deletion and
    a 10 bp insertion both score 10. ``is_indel`` flags any length change at all.
    """
    out = data.copy()
    ref_len = out["ref"].fillna("").str.len()
    alt_len = out["alt"].fillna("").str.len()
    out["variant_length"] = (alt_len - ref_len).abs()
    out["is_indel"] = (ref_len != alt_len).astype(int)
    return out


#: The comparisons the benchmark runs. Each is (numeric columns, categorical columns).
FEATURE_SETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "positional": (POSITIONAL_NUMERIC, POSITIONAL_CATEGORICAL),
    "alphagenome": (FEATURES, ()),
    "combined": (tuple(FEATURES) + POSITIONAL_NUMERIC, POSITIONAL_CATEGORICAL),
    **{f"single:{name}": ((name,), ()) for name in FEATURES},
}

#: Printed names, so a results table reads as prose rather than as keys.
FEATURE_SET_LABELS: dict[str, str] = {
    "positional": "Positional annotation only (no model output)",
    "alphagenome": "AlphaGenome scores only",
    "combined": "AlphaGenome scores + positional annotation",
    **{f"single:{name}": f"Single score: {name}" for name in FEATURES},
}


def columns_for(feature_set: str) -> list[str]:
    """Every column one feature set needs, numeric and categorical together."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"unknown feature set {feature_set!r}; known: {sorted(FEATURE_SETS)}")
    numeric, categorical = FEATURE_SETS[feature_set]
    return [*numeric, *categorical]
