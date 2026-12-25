"""Variant pathogenicity classification from AlphaGenome-derived features.

A rebuild of a 2025 exploratory project, with the evaluation the original lacked.
"""

__version__ = "2.0.0"

from .data import DEFAULT_SOURCE, FEATURES, SOURCES, feature_matrix, gene_groups, load_source
from .features import FEATURE_SETS, add_positional_features, columns_for
from .models import HEADLINE_MODEL, build_models

__all__ = [
    "DEFAULT_SOURCE",
    "FEATURES",
    "FEATURE_SETS",
    "HEADLINE_MODEL",
    "SOURCES",
    "add_positional_features",
    "build_models",
    "columns_for",
    "feature_matrix",
    "gene_groups",
    "load_source",
]
