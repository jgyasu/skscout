"""What all classifiers in this package share: the definition of the task."""

from __future__ import annotations

import numpy as np
from sklearn.base import is_classifier

from skscout.core import Blueprint, TaskSpec


def _describe_classes(y: np.ndarray) -> str:
    """Summarize a target by its class proportions, without naming the classes."""
    counts = np.sort(np.unique(y, return_counts=True)[1])[::-1]
    shares = ", ".join(f"{share:.1%}" for share in counts[:20] / counts.sum())
    more = ", ..." if len(counts) > 20 else ""
    return f"{len(counts)} classes with shares {shares}{more}"


CLASSIFICATION = TaskSpec(
    estimator_type="classifier",
    accepts=is_classifier,
    default_scoring="accuracy",
    describe_target=_describe_classes,
    examples=(
        Blueprint(
            name="Scaled logistic regression",
            reason="A strong linear baseline.",
            spec=(
                "Pipeline([('impute', SimpleImputer()), ('scale', StandardScaler()), "
                "('model', LogisticRegression(C=0.5, max_iter=1000))])"
            ),
        ),
        Blueprint(
            name="Gradient boosting",
            reason="Captures interactions and handles missing values.",
            spec="HistGradientBoostingClassifier(learning_rate=0.05, random_state=0)",
        ),
    ),
)
