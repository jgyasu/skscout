"""The auto-research classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets

from skscout.estimators._base import BaseAutoResearcher
from skscout.estimators.classification._task import CLASSIFICATION


def _best_estimator_has(method: str) -> Any:
    """Return a decorator that hides a method the best estimator does not have."""
    # Before fitting, `best_estimator_` is missing, which hides the method as well.
    return available_if(lambda self: hasattr(self.best_estimator_, method))


class AutoResearchClassifier(ClassifierMixin, BaseAutoResearcher):
    """Classifier that is found by an LLM-driven search.

    An LLM proposes scikit-learn compatible classifiers, called blueprints. Each one is
    scored by cross-validation, and the results are sent back to the LLM, which proposes
    better ones. The best blueprint is finally fitted on all of the data.

    The LLM receives column names, column types and summary statistics, but no rows.

    Parameters
    ----------
    llm : str or callable
        A litellm model name such as ``"provider/model"``, which requires the ``llm``
        extra, or a function that takes a list of chat messages (dicts with "role" and
        "content") and returns the response text.
    n_iterations : int, default=3
        Number of rounds.
    n_blueprints : int, default=5
        Number of blueprints per round. Surplus blueprints are ignored.
    n_fix_attempts : int, default=1
        How often the LLM may try to repair a blueprint that failed. Each attempt is one
        more LLM call.
    scoring : str or callable, default=None
        A scikit-learn scorer or its name. Defaults to ``"accuracy"``. It selects the
        blueprint, while the ``score`` method always reports accuracy.
    cv : int, splitter or iterable, default=5
        Cross-validation strategy. All blueprints are scored on the same splits. Pass

        - an int, for the number of folds of a ``StratifiedKFold`` without shuffling,
        - a scikit-learn splitter, such as ``StratifiedKFold(5, shuffle=True)``,
          ``ShuffleSplit()`` or ``TimeSeriesSplit()``, or
        - an iterable of (train, test) index arrays.

        Splitters that need ``groups`` cannot be passed directly. Pass their splits
        instead, as in ``list(GroupKFold(5).split(X, y, groups))``.
    n_jobs : int, default=None
        Number of cross-validation folds to run in parallel.
    llm_params : dict, default=None
        More arguments for ``litellm.completion``, for example ``temperature``. Set API
        keys as environment variables instead, since parameters show up in the repr.
    verbose : int, default=0
        If positive, log progress to stderr.

    Attributes
    ----------
    best_estimator_ : estimator
        The best blueprint, fitted on all of the data.
    best_spec_ : str
        Its specification.
    best_score_ : float
        Its mean cross-validated score. Being the best of many, it is optimistic. Use
        held-out data for an honest estimate.
    history_ : list of Trial
        All evaluated blueprints. ``pandas.DataFrame(est.history_)`` makes a table.
    conversation_ : list of dict
        The messages exchanged with the LLM.
    scorer_ : callable
        The scorer that selected the blueprint, used as ``scorer_(est, X, y)``.
    classes_ : ndarray of shape (n_classes,)
        The class labels.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of str
        Names of the features, if ``X`` had string column names.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from skscout import AutoResearchClassifier
    >>> X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    >>> model = AutoResearchClassifier(
    ...     "anthropic/claude-opus-5-6", scoring="roc_auc"
    ... )
    >>> model.fit(X, y)  # doctest: +SKIP
    >>> model.best_spec_  # doctest: +SKIP
    >>> model.predict(X)  # doctest: +SKIP
    """

    _task = CLASSIFICATION

    @property
    def classes_(self) -> np.ndarray:
        """The class labels."""
        return self.best_estimator_.classes_

    @_best_estimator_has("predict_proba")
    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities, if the best estimator supports it.

        Parameters
        ----------
        X : DataFrame, array or sparse matrix of shape (n_samples, n_features)
            Data with the same features as in ``fit``.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Probabilities, with the classes in the order of ``classes_``.
        """
        return self._delegate("predict_proba", X)

    @_best_estimator_has("decision_function")
    def decision_function(self, X: Any) -> np.ndarray:
        """Return confidence scores, if the best estimator supports it.

        Parameters
        ----------
        X : DataFrame, array or sparse matrix of shape (n_samples, n_features)
            Data with the same features as in ``fit``.

        Returns
        -------
        scores : ndarray of shape (n_samples,) or (n_samples, n_classes)
            Higher means more confident. For two classes, usually one score per
            sample, which is for ``classes_[1]``.
        """
        return self._delegate("decision_function", X)

    def _check_y(self, y: Any) -> np.ndarray:
        """Check that ``y`` also contains class labels, not continuous values."""
        y = super()._check_y(y)
        check_classification_targets(y)
        return y
