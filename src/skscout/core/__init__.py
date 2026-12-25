"""The research engine: ask an LLM for blueprints, evaluate them, and refine."""

from skscout.core._blueprint import Blueprint, Trial
from skscout.core._evaluation import CrossValidator, build_for_task
from skscout.core._llm import make_ask
from skscout.core._prompts import ResearchPrompts
from skscout.core._search import Search
from skscout.core._task import TaskSpec

__all__ = [
    "Blueprint",
    "CrossValidator",
    "ResearchPrompts",
    "Search",
    "TaskSpec",
    "Trial",
    "build_for_task",
    "make_ask",
]
