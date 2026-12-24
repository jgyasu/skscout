"""LLM-driven search for scikit-learn estimators."""

from importlib.metadata import version

from skautoresearch.core import Trial
from skautoresearch.estimators import AutoResearchClassifier, AutoResearchRegressor
from skautoresearch.exceptions import NoValidBlueprintError

__all__ = [
    "AutoResearchClassifier",
    "AutoResearchRegressor",
    "NoValidBlueprintError",
    "Trial",
]

__version__ = version("skautoresearch")
