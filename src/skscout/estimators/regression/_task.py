"""What all regressors in this package share: the definition of the task."""

from __future__ import annotations

import numpy as np
from sklearn.base import is_regressor

from skscout.core import Blueprint, TaskSpec


def _describe_numbers(y: np.ndarray) -> str:
    """Summarize a target by its mean, standard deviation and percentiles."""
    low, median, high = np.percentile(y, [5, 50, 95])
    return (
        f"mean {np.mean(y):.4g}, std {np.std(y):.4g}, "
        f"5th percentile {low:.4g}, median {median:.4g}, 95th percentile {high:.4g}"
    )


REGRESSION = TaskSpec(
    estimator_type="regressor",
    accepts=is_regressor,
    default_scoring="r2",
    describe_target=_describe_numbers,
    examples=(
        Blueprint(
            name="Scaled ridge regression",
            reason="A strong linear baseline.",
            spec=(
                "Pipeline([('impute', SimpleImputer()), ('scale', StandardScaler()), "
                "('model', Ridge(alpha=1.0))])"
            ),
        ),
        Blueprint(
            name="Gradient boosting",
            reason="Captures interactions and handles missing values.",
            spec="HistGradientBoostingRegressor(learning_rate=0.05, random_state=0)",
        ),
    ),
)
