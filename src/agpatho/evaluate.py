"""Cross-validated evaluation under two splitting rules, plus the checks that keep it honest.

Two rules are offered. ``random`` is what the 2025 notebook used: shuffle the variants
and cut five folds. ``gene`` holds out whole genes, so no gene appears in both training
and test. The gap between them measures how much of a score comes from having already
seen other variants in the same gene.

Everything returns per-fold numbers rather than a single mean. A mean alone hides the
spread, and with five folds the spread is often the more honest half of the answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.metrics import confusion_matrix

from .data import gene_groups
from .models import RANDOM_STATE, build_models

N_SPLITS = 5

#: Metric name -> scikit-learn scorer. Average precision and ROC AUC are threshold-free,
#: so they say something F1 cannot: whether the ranking is informative at all.
SCORING: dict[str, str] = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
}

SPLITS: tuple[str, ...] = ("random", "gene")


def make_cv(split: str):
    """The cross-validator for one splitting rule."""
    if split == "random":
        return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    if split == "gene":
        return StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
        )
    raise KeyError(f"unknown split {split!r}; known: {SPLITS}")


def split_arguments(data: pd.DataFrame, split: str) -> dict:
    """The extra keyword a grouped split needs, and nothing for an ungrouped one."""
    return {"groups": gene_groups(data)} if split == "gene" else {}


def genes_shared_across_folds(data: pd.DataFrame, split: str) -> int:
    """How many genes appear in more than one fold.

    Zero is the only acceptable answer for a gene-held-out split. For a random split
    this is expected to be large, and that is the whole point of running both.
    """
    groups = gene_groups(data)
    y = data["label"].to_numpy()
    cv = make_cv(split)
    kwargs = split_arguments(data, split)
    fold_of = np.empty(len(y), dtype=int)
    for index, (_, test_idx) in enumerate(cv.split(data, y, **kwargs)):
        fold_of[test_idx] = index
    per_gene = pd.DataFrame({"gene": groups, "fold": fold_of})
    return int((per_gene.groupby("gene").fold.nunique() > 1).sum())


@dataclass
class EvaluationResult:
    """Per-fold scores for one model, feature set and splitting rule."""

    feature_set: str
    split: str
    model: str
    folds: pd.DataFrame  # one row per fold, one column per metric

    def summary(self) -> dict[str, float]:
        """Mean and standard deviation per metric, flattened for a results table."""
        out: dict[str, float] = {}
        for metric in SCORING:
            out[metric] = float(self.folds[metric].mean())
            out[f"{metric}_sd"] = float(self.folds[metric].std(ddof=0))
        return out


def evaluate_models(
    data: pd.DataFrame,
    feature_set: str,
    split: str,
    models: dict | None = None,
) -> list[EvaluationResult]:
    """Run every model in the zoo over one feature set under one splitting rule."""
    from .features import columns_for

    models = models if models is not None else build_models(feature_set)
    X = data[columns_for(feature_set)]
    y = data["label"].to_numpy(dtype=int)
    cv = make_cv(split)
    kwargs = split_arguments(data, split)

    results = []
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=cv, scoring=SCORING, n_jobs=-1, error_score="raise", **kwargs
        )
        folds = pd.DataFrame({m: scores[f"test_{m}"] for m in SCORING})
        folds.insert(0, "fold", range(1, len(folds) + 1))
        results.append(EvaluationResult(feature_set, split, name, folds))
    return results


def results_table(results: list[EvaluationResult]) -> pd.DataFrame:
    """Collapse evaluation results into one row per model, ready to print."""
    rows = []
    for result in results:
        rows.append(
            {
                "feature_set": result.feature_set,
                "split": result.split,
                "model": result.model,
                **result.summary(),
            }
        )
    return pd.DataFrame(rows)


def out_of_fold_predictions(
    data: pd.DataFrame, feature_set: str, split: str, model_name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted label and predicted probability for every row, from the fold it sat out.

    Out-of-fold predictions are the only ones a confusion matrix may be built from here:
    predicting rows the model was fitted on would describe memory, not performance.
    """
    from .features import columns_for

    model = build_models(feature_set)[model_name]
    X = data[columns_for(feature_set)]
    y = data["label"].to_numpy(dtype=int)
    cv = make_cv(split)
    kwargs = split_arguments(data, split)
    predicted = cross_val_predict(model, X, y, cv=cv, n_jobs=-1, **kwargs)
    probability = cross_val_predict(
        model, X, y, cv=cv, n_jobs=-1, method="predict_proba", **kwargs
    )[:, 1]
    return predicted, probability


def confusion(data: pd.DataFrame, predicted: np.ndarray) -> pd.DataFrame:
    """A labelled confusion matrix, so the rows and columns cannot be read backwards."""
    y = data["label"].to_numpy(dtype=int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual benign", "actual pathogenic"],
        columns=["predicted benign", "predicted pathogenic"],
    )
