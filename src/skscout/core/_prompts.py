"""The texts sent to the LLM."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from skscout.core._blueprint import Trial, dump_response
from skscout.core._search import Message
from skscout.core._task import TaskSpec
from skscout.exceptions import ResponseError, SpecError
from skscout.utils import _registry
from skscout.utils._builder import class_names

MAX_ERROR_LENGTH = 500


@dataclass(frozen=True)
class ResearchPrompts:
    """Writes the prompts for one search.

    Parameters
    ----------
    task : TaskSpec
        The task to solve.
    data_description : str
        Summary of the features and the target.
    metric : str
        Name of the metric, for which higher is better.
    n_blueprints : int
        How many blueprints to ask for.
    mask : callable
        ``mask(text, keep)`` hides data values in ``text`` unless they are in ``keep``.
    """

    task: TaskSpec
    data_description: str
    metric: str
    n_blueprints: int
    mask: Callable[[str, str], str]

    def opening(self) -> list[Message]:
        """Messages that ask for the first blueprints."""
        kind = self.task.estimator_type
        system = f"""\
You are an expert machine learning engineer. You propose scikit-learn compatible \
{kind}s, called blueprints, which are scored by cross-validation.

The "spec" of a blueprint is a Python expression that constructs the {kind}:
- Use only constructor calls. Arguments are numbers, strings, booleans, None, lists, \
tuples, dicts or further constructor calls. No imports, functions, lambdas or variables.
- The outermost object must be a {kind}, or a Pipeline that ends in one.
- Use only the classes listed below. Do not write module names.
- Set random_state=0 wherever it is supported.

Available {kind}s:
{", ".join(_registry.available(kind))}

Available transformers:
{", ".join(_registry.available("transformer"))}

Respond with a JSON object only, in exactly this format:
{dump_response(self.task.examples)}"""
        user = f"""\
Propose {self.n_blueprints} diverse blueprints for this dataset. The metric is \
{self.metric}, higher is better.

{self.data_description}"""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def refinement(self, history: Sequence[Trial], best: Trial | None) -> str:
        """Ask for better blueprints, given all trials so far."""
        scored = sorted(
            (trial for trial in history if trial.score is not None),
            key=lambda trial: -(trial.score or 0.0),
        )
        failed = [trial for trial in history if trial.score is None]
        lines = [
            *(f"{trial.score:.6g} | {trial.name} | {trial.spec}" for trial in scored),
            *(
                f"FAILED | {trial.name} | {trial.spec} | {self._error(trial)}"
                for trial in failed
            ),
        ]
        goal = (
            f"The best so far is {best.name!r} with a score of {best.score:.6g}. "
            "Include at least one targeted variation of it and at least one new idea."
            if best is not None
            else "Nothing has worked so far. Start from simpler blueprints."
        )
        return f"""\
All blueprints evaluated so far, best first, as score | name | spec:
{chr(10).join(lines)}

{goal}
Propose {self.n_blueprints} new blueprints in the same JSON format. Do not repeat a \
spec from the list."""

    def fix(self, trial: Trial) -> str:
        """Ask to repair one failed blueprint."""
        return f"""\
This blueprint failed:
Name: {trial.name}
Spec: {trial.spec}
Error: {self._error(trial)}

Signatures of the classes in it:
{_signatures(trial.spec)}

Repair it and stay close to its idea. Respond in the same JSON format, with exactly \
one blueprint."""

    def unreadable(self, error: ResponseError) -> str:
        """Ask again after a response that could not be read."""
        return f"""\
Your response could not be read: {error}
Propose {self.n_blueprints} blueprints. Respond with the JSON object only."""

    def _error(self, trial: Trial) -> str:
        """Return a trial's error on one line, masked and cut to a maximum length."""
        # Mask before cutting, or else a value could lose its closing quote and slip by.
        error = " ".join(self.mask(trial.error or "", trial.spec).split())
        if len(error) > MAX_ERROR_LENGTH:
            return error[:MAX_ERROR_LENGTH] + "..."
        return error


def _signatures(spec: str) -> str:
    """List the constructor signatures of the classes in ``spec``, one per line."""
    try:
        names = class_names(spec)
    except SpecError:
        return "(not available, the spec is not a valid expression)"
    lines = []
    for name in names:
        try:
            lines.append(f"{name}{inspect.signature(_registry.resolve(name))}")
        except (SpecError, ValueError, TypeError) as error:
            lines.append(f"{name}: {error}")
    return "\n".join(lines) or "(none)"
