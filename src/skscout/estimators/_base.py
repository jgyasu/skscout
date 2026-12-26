"""Everything the auto-research estimators have in common."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from numbers import Integral
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import get_scorer
from sklearn.utils import check_array, check_consistent_length, check_scalar
from sklearn.utils.validation import check_is_fitted, column_or_1d, validate_data

from skscout.core import (
    CrossValidator,
    ResearchPrompts,
    Search,
    TaskSpec,
    build_for_task,
    make_ask,
)
from skscout.exceptions import NoValidBlueprintError
from skscout.utils._dataset import ValueMask, describe_features


class BaseAutoResearcher(BaseEstimator):
    """Base class of the auto-research estimators.

    Subclasses set ``_task`` and add the matching scikit-learn mixin.
    """

    _task: ClassVar[TaskSpec]

    def __init__(
        self,
        llm: str | Callable[[list[dict[str, str]]], str] | None = None,
        *,
        n_iterations: int = 3,
        n_blueprints: int = 5,
        n_fix_attempts: int = 1,
        scoring: str | Callable[..., float] | None = None,
        cv: Any = 5,
        n_jobs: int | None = None,
        llm_params: dict[str, Any] | None = None,
        verbose: int = 0,
    ) -> None:
        """Store the parameters. They are checked in ``fit``, as in scikit-learn."""
        self.llm = llm
        self.n_iterations = n_iterations
        self.n_blueprints = n_blueprints
        self.n_fix_attempts = n_fix_attempts
        self.scoring = scoring
        self.cv = cv
        self.n_jobs = n_jobs
        self.llm_params = llm_params
        self.verbose = verbose

    def fit(self, X: Any, y: Any) -> BaseAutoResearcher:
        """Search for the best estimator, then fit it on all of the data.

        Parameters
        ----------
        X : DataFrame, array or sparse matrix of shape (n_samples, n_features)
            Training data. DataFrames keep their column names and types. Missing values
            are allowed, blueprints that cannot handle them fail and are not selected.
        y : array-like of shape (n_samples,)
            Target.

        Returns
        -------
        self : object
            The fitted estimator.
        """
        check_scalar(self.n_iterations, "n_iterations", Integral, min_val=1)
        check_scalar(self.n_blueprints, "n_blueprints", Integral, min_val=1)
        check_scalar(self.n_fix_attempts, "n_fix_attempts", Integral, min_val=0)
        ask = make_ask(self.llm, self.llm_params)
        scorer = get_scorer(self.scoring or self._task.default_scoring)
        X = self._check_X(X, reset=True)
        y = self._check_y(y)
        check_consistent_length(X, y)

        search = Search(
            ask=ask,
            evaluate=CrossValidator(
                X, y, task=self._task, cv=self.cv, scorer=scorer, n_jobs=self.n_jobs
            ),
            prompts=ResearchPrompts(
                task=self._task,
                data_description=(
                    f"{describe_features(X)}\nTarget: {self._task.describe_target(y)}"
                ),
                metric=self._metric_name(),
                n_blueprints=self.n_blueprints,
                mask=ValueMask(X, y),
            ),
            n_iterations=self.n_iterations,
            n_blueprints=self.n_blueprints,
            n_fix_attempts=self.n_fix_attempts,
        )
        with _log_to_stderr(self.verbose):
            search.run()

        best = search.best
        if best is None:
            errors = "\n".join(f"- {t.name}: {t.error}" for t in search.history)
            raise NoValidBlueprintError(
                "No blueprint could be evaluated successfully. Errors:\n"
                + (errors or "- the LLM never returned a readable blueprint")
            )

        self.scorer_ = scorer
        self.history_ = search.history
        self.conversation_ = search.messages
        self.best_spec_ = best.spec
        self.best_score_ = best.score
        self.best_estimator_ = build_for_task(best.spec, self._task).fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict with the best estimator.

        Parameters
        ----------
        X : DataFrame, array or sparse matrix of shape (n_samples, n_features)
            Data with the same features as in ``fit``.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted target.
        """
        return self._delegate("predict", X)

    def _delegate(self, method: str, X: Any) -> np.ndarray:
        """Check ``X`` and pass it to a method of the best estimator."""
        check_is_fitted(self)
        X = self._check_X(X, reset=False)
        return getattr(self.best_estimator_, method)(X)

    def _check_X(self, X: Any, *, reset: bool) -> Any:
        """Check the shape of ``X`` and record or compare its features.

        Values are left alone, since dealing with them is up to the blueprints.
        """
        if not hasattr(X, "iloc"):
            X = check_array(X, accept_sparse=True, dtype=None, ensure_all_finite=False)
        validate_data(self, X, reset=reset, skip_check_array=True)
        if reset and X.shape[0] < 2:
            raise ValueError(
                "Cross-validation needs at least 2 samples, "
                f"got n_samples={X.shape[0]}."
            )
        return X

    def _check_y(self, y: Any) -> np.ndarray:
        """Return ``y`` as a one-dimensional array without missing values."""
        if y is None:
            raise ValueError(
                f"{type(self).__name__} requires y to be passed, but the target y is "
                "None."
            )
        y = column_or_1d(y, warn=True)
        return check_array(y, ensure_2d=False, dtype=None, input_name="y")

    def _metric_name(self) -> str:
        """Return the name of the metric to tell the LLM."""
        scoring = self.scoring or self._task.default_scoring
        if isinstance(scoring, str):
            return scoring
        return getattr(scoring, "__name__", None) or repr(scoring)

    def __sklearn_is_fitted__(self) -> bool:
        """Tell scikit-learn whether ``fit`` has finished."""
        return hasattr(self, "best_estimator_")

    def __sklearn_tags__(self) -> Any:
        """Tell scikit-learn which kinds of input are accepted."""
        tags = super().__sklearn_tags__()
        # What the data may contain is up to the blueprints.
        tags.input_tags.sparse = True
        tags.input_tags.allow_nan = True
        tags.input_tags.string = True
        tags.input_tags.categorical = True
        return tags


@contextmanager
def _log_to_stderr(verbose: int) -> Iterator[None]:
    """Show the package's log while fitting, if ``verbose`` is set."""
    if not verbose:
        yield
        return
    logger = logging.getLogger("skscout")
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
