"""The split has to do what it claims, and the preprocessing has to stay inside the fold.

These are the two ways a cross-validation score goes quietly wrong, so they get tests
rather than a comment.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from agpatho.evaluate import (
    SCORING,
    confusion,
    evaluate_models,
    genes_shared_across_folds,
    make_cv,
    out_of_fold_predictions,
    results_table,
)
from agpatho.features import FEATURE_SETS, add_positional_features, columns_for
from agpatho.models import build_models


def test_gene_split_leaks_no_gene(synthetic_frame):
    """The guarantee the whole leakage argument rests on."""
    assert genes_shared_across_folds(synthetic_frame, "gene") == 0


def test_random_split_does_share_genes(synthetic_frame):
    """If this were also zero, the comparison in the report would be meaningless."""
    assert genes_shared_across_folds(synthetic_frame, "random") > 0


def test_unknown_split_raises():
    with pytest.raises(KeyError):
        make_cv("by_chromosome")


def test_every_model_is_a_pipeline_with_preprocessing():
    """Preprocessing outside the pipeline is preprocessing fitted on the test fold."""
    for feature_set in FEATURE_SETS:
        for name, model in build_models(feature_set).items():
            assert isinstance(model, Pipeline), name
            assert model.steps[0][0] == "prep", name


def test_scaler_is_refitted_per_fold(synthetic_frame):
    """A scaler fitted on all rows would give the same transform regardless of the split."""
    from sklearn.model_selection import cross_validate

    model = build_models("alphagenome")["LogisticRegression"]
    X = synthetic_frame[columns_for("alphagenome")]
    y = synthetic_frame.label.to_numpy()
    scores = cross_validate(
        model, X, y, cv=make_cv("random"), scoring="f1", return_estimator=True
    )
    means = [est.named_steps["prep"].transformers_[0][1].mean_ for est in scores["estimator"]]
    assert not all(np.allclose(means[0], other) for other in means[1:])


def test_evaluate_returns_one_row_per_fold(synthetic_frame):
    results = evaluate_models(synthetic_frame, "alphagenome", "gene")
    assert results
    for result in results:
        assert len(result.folds) == 5
        assert set(SCORING).issubset(result.folds.columns)


def test_results_table_has_a_row_per_model(synthetic_frame):
    results = evaluate_models(synthetic_frame, "alphagenome", "gene")
    table = results_table(results)
    assert len(table) == len(results)
    assert {"f1", "f1_sd", "roc_auc"}.issubset(table.columns)


def test_informative_features_beat_the_dummy(synthetic_frame):
    """The fixture's classes are separable, so a real model must outscore the baseline."""
    table = results_table(evaluate_models(synthetic_frame, "alphagenome", "gene"))
    dummy = table[table.model == "Stratified baseline"].iloc[0].roc_auc
    best = table[table.model != "Stratified baseline"].roc_auc.max()
    assert best > dummy


def test_pure_noise_scores_near_chance(synthetic_frame):
    """A guard against a scoring bug that would flatter every result."""
    rng = np.random.default_rng(7)
    noise = synthetic_frame.copy()
    for name in columns_for("alphagenome"):
        noise[name] = rng.normal(size=len(noise))
    table = results_table(evaluate_models(noise, "alphagenome", "gene"))
    assert table.roc_auc.max() < 0.70


def test_out_of_fold_predictions_cover_every_row(synthetic_frame):
    predicted, probability = out_of_fold_predictions(
        synthetic_frame, "alphagenome", "gene", "RandomForest"
    )
    assert len(predicted) == len(synthetic_frame)
    assert set(np.unique(predicted)).issubset({0, 1})
    assert ((probability >= 0) & (probability <= 1)).all()


def test_confusion_matrix_totals_match_the_data(synthetic_frame):
    predicted, _ = out_of_fold_predictions(
        synthetic_frame, "alphagenome", "gene", "RandomForest"
    )
    matrix = confusion(synthetic_frame, predicted)
    assert matrix.to_numpy().sum() == len(synthetic_frame)
    assert matrix.loc["actual benign"].sum() == int((synthetic_frame.label == 0).sum())


def test_positional_features_are_derived_correctly():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "ref": ["A", "AGGT", "ACCCC", "A"],
            "alt": ["G", "A", "ACCCCTT", "AT"],
            "label": [0, 1, 1, 0],
        }
    )
    out = add_positional_features(frame)
    assert list(out.variant_length) == [0, 3, 2, 1]
    assert list(out.is_indel) == [0, 1, 1, 1]


def test_unknown_feature_set_raises():
    with pytest.raises(KeyError):
        columns_for("rna_only")
