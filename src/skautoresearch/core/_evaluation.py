"""Construct and score blueprints."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.model_selection import check_cv, cross_val_score

from skautoresearch.core._task import TaskSpec
from skautoresearch.exceptions import SpecError
from skautoresearch.utils._builder import build


def build_for_task(spec: str, task: TaskSpec) -> Any:
    """Construct the estimator ``spec`` describes and check that it suits the task."""
    estimator = build(spec)
    if not task.accepts(estimator):
        raise SpecError(
            f"{type(estimator).__name__} is not a {task.estimator_type}, nor a "
            f"composite that ends in one."
        )
    return estimator


class CrossValidator:
    """Scores specs by cross-validation, on the same splits for every spec."""

    def __init__(
        self,
        X: Any,
        y: np.ndarray,
        *,
        task: TaskSpec,
        cv: Any,
        scorer: Callable[..., float],
        n_jobs: int | None,
    ) -> None:
        self._X = X
        self._y = y
        self._task = task
        self._scorer = scorer
        self._n_jobs = n_jobs
        splitter = check_cv(cv, y, classifier=task.estimator_type == "classifier")
        # Drawn once, as a shuffling splitter would favor blueprints by chance.
        self._splits = list(splitter.split(X, y))

    def __call__(self, spec: str) -> float:
        """Return the mean score. Raises whatever building or fitting raises."""
        estimator = build_for_task(spec, self._task)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                estimator,
                self._X,
                self._y,
                scoring=self._scorer,
                cv=self._splits,
                n_jobs=self._n_jobs,
                error_score="raise",
            )
        return float(np.mean(scores))
