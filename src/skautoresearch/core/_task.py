"""The task definition: everything that differs between kinds of estimators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from skautoresearch.core._blueprint import Blueprint


@dataclass(frozen=True)
class TaskSpec:
    """Describes a supervised learning task.

    Parameters
    ----------
    estimator_type : str
        The kind of estimator to search for, as named in the registry.
    accepts : callable
        Tells whether an estimator is of that kind.
    default_scoring : str
        The scikit-learn scorer to use unless the user sets one.
    describe_target : callable
        Summarizes the target for the LLM. Must not reveal individual labels.
    examples : tuple of Blueprint
        Valid blueprints to show to the LLM.
    """

    estimator_type: str
    accepts: Callable[[Any], bool]
    default_scoring: str
    describe_target: Callable[[np.ndarray], str]
    examples: tuple[Blueprint, ...]
