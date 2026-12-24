"""The research engine: ask an LLM for blueprints, evaluate them, and refine."""

from skautoresearch.core._blueprint import Blueprint, Trial
from skautoresearch.core._evaluation import CrossValidator, build_for_task
from skautoresearch.core._llm import make_ask
from skautoresearch.core._prompts import ResearchPrompts
from skautoresearch.core._search import Search
from skautoresearch.core._task import TaskSpec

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
