"""Objective functions for the feature-selection search.

Each builder takes the feature matrix and target and returns a callable that
scores a binary selection vector. Lower is better in all of them.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

Objective = Callable[[np.ndarray], float]


def mutual_information(features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Mutual information between each feature and the target."""
    scores = mutual_info_classif(features.fillna(0), target)
    return dict(zip(features.columns, scores))


def domain_cost(
    features: pd.DataFrame,
    mi: dict[str, float],
    weights: dict[str, float] | None = None,
) -> Objective:
    """Score a subset from credibility signals plus mutual information.

    Rewards subsets whose features carry information about the label, and that
    lean on trust and source reputation rather than on clickbait and
    plagiarism. Penalises large subsets.
    """
    w = weights or {
        "trust": 0.15,
        "reputation": 0.15,
        "clickbait": 0.20,
        "plagiarism": 0.20,
        "bias": 0.15,
        "size": 0.10,
        "info_gain": 0.15,
    }
    n_total = len(features.columns)

    def cost(selection: np.ndarray) -> float:
        if selection.sum() == 0:
            return float("inf")

        cols = features.columns[selection == 1]
        subset = features[cols]

        def mean_or_neutral(name: str) -> float:
            return subset[name].mean() if name in cols else 0.5

        info_gain = float(np.mean([mi[c] for c in cols if c in mi])) if len(cols) else 0.0

        return (
            w["trust"] * (1 - mean_or_neutral("trust_score"))
            + w["reputation"] * (1 - mean_or_neutral("source_reputation"))
            + w["clickbait"] * mean_or_neutral("clickbait_score")
            + w["plagiarism"] * mean_or_neutral("plagiarism_score")
            + w["bias"] * mean_or_neutral("political_bias")
            + w["size"] * (selection.sum() / n_total)
            - w["info_gain"] * info_gain
        )

    return cost


def accuracy_cost(
    features: pd.DataFrame,
    target: pd.Series,
    estimator: str = "logreg",
    cv: int = 5,
    weights: dict[str, float] | None = None,
) -> Objective:
    """Score a subset by cross-validated accuracy, redundancy and size.

    Redundancy is the mean absolute pairwise correlation inside the subset;
    sparsity is the fraction of the feature set that is switched on.
    """
    w = weights or {"accuracy": 0.7, "redundancy": 0.1, "sparsity": 0.1, "diversity": 0.1}
    n_total = len(features.columns)

    def make_model():
        if estimator == "rf":
            return RandomForestClassifier(n_estimators=100, random_state=42)
        return LogisticRegression(max_iter=5000, solver="lbfgs")

    def cost(selection: np.ndarray) -> float:
        if selection.sum() == 0:
            return float("inf")

        cols = features.columns[selection == 1]
        subset = features[cols].fillna(0)

        pipeline = Pipeline([("scaler", StandardScaler()), ("clf", make_model())])
        try:
            accuracy = cross_val_score(pipeline, subset, target, cv=cv, scoring="accuracy").mean()
        except Exception:
            return float("inf")

        if subset.shape[1] > 1:
            corr = subset.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            redundancy = float(upper.stack().mean())
        else:
            redundancy = 0.0

        sparsity = selection.sum() / n_total
        diversity = 1 - redundancy

        return (
            w["accuracy"] * (1 - accuracy)
            + w["redundancy"] * redundancy
            + w["sparsity"] * sparsity
            - w["diversity"] * diversity
        )

    return cost
