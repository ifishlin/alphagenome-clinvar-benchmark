"""The classifiers under comparison, each wrapped so preprocessing stays inside the fold.

Every model is a Pipeline whose first step is a ColumnTransformer. That matters more
than the choice of classifier: fitting a scaler or an encoder on the whole dataset
before splitting leaks the test folds' distribution into training, and the resulting
score is optimistic for a reason that has nothing to do with the biology.

The 2025 notebook compared four classifiers. It had no baseline, so there was nothing
to say how much of the score was skill and how much was the class balance. The
stratified dummy is here to answer that.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import FEATURE_SETS

RANDOM_STATE = 42


def _preprocessor(feature_set: str) -> ColumnTransformer:
    """Scale the numeric columns, one-hot the categorical ones, drop nothing silently."""
    numeric, categorical = FEATURE_SETS[feature_set]
    steps: list[tuple] = [("numeric", StandardScaler(), list(numeric))]
    if categorical:
        steps.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(categorical))
        )
    return ColumnTransformer(steps)


def build_models(feature_set: str) -> dict[str, Pipeline]:
    """The model zoo for one feature set, in the order a results table should read.

    The four named classifiers are the ones the 2025 notebook used, with the same
    settings, so a reproduction run can be compared line by line. No tuning is applied
    anywhere: a tuned model and an untuned baseline are not a fair pair, and tuning
    against the same folds that report the score is how an estimate drifts upward.
    """
    classifiers = {
        "Stratified baseline": DummyClassifier(
            strategy="stratified", random_state=RANDOM_STATE
        ),
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "kNN": KNeighborsClassifier(),  # default n_neighbors=5, as in 2025
        "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    return {
        name: Pipeline([("prep", _preprocessor(feature_set)), ("clf", clf)])
        for name, clf in classifiers.items()
    }


#: The model the headline comparisons use, once the zoo has shown they agree.
HEADLINE_MODEL = "GradientBoosting"
