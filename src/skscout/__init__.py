"""LLM-driven scouting for scikit-learn and compatible estimators."""

from importlib.metadata import version

from skscout.core import Trial
from skscout.estimators import AutoResearchClassifier, AutoResearchRegressor
from skscout.exceptions import NoValidBlueprintError

__all__ = [
    "AutoResearchClassifier",
    "AutoResearchRegressor",
    "NoValidBlueprintError",
    "Trial",
]

__version__ = version("skscout")
