"""The research loop: propose, evaluate, learn from the results, repeat.

This module knows nothing about scikit-learn or LLM providers. It is given one
function that answers messages, one that scores a spec, and the prompts.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

from skscout.core._blueprint import Blueprint, Trial, parse_response
from skscout.exceptions import ResponseError, SpecError
from skscout.utils._builder import normalize

logger = logging.getLogger(__name__)

Message = dict[str, str]
Ask = Callable[[list[Message]], str]
Evaluate = Callable[[str], float]


class Prompts(Protocol):
    """The texts the loop sends."""

    def opening(self) -> list[Message]:
        """Messages that ask for the first blueprints."""

    def refinement(self, history: Sequence[Trial], best: Trial | None) -> str:
        """Ask for better blueprints, given all trials so far."""

    def fix(self, trial: Trial) -> str:
        """Ask to repair one failed blueprint."""

    def unreadable(self, error: ResponseError) -> str:
        """Ask again after a response that could not be read."""


@dataclass
class Search:
    """A single run of the research loop.

    Parameters
    ----------
    ask : callable
        Sends a conversation to the LLM and returns its response.
    evaluate : callable
        Scores a spec, higher is better. May raise, which marks the trial as failed.
    prompts : Prompts
        The texts to send.
    n_iterations, n_blueprints, n_fix_attempts : int
        Limits on rounds, blueprints per round, and repairs per failed blueprint.

    Attributes
    ----------
    history : list of Trial
        All trials in the order they were run.
    messages : list of dict
        The conversation, without the side conversations that repair blueprints.
    """

    ask: Ask
    evaluate: Evaluate
    prompts: Prompts
    n_iterations: int
    n_blueprints: int
    n_fix_attempts: int
    history: list[Trial] = field(default_factory=list, init=False)
    messages: list[Message] = field(default_factory=list, init=False)
    _seen: set[str] = field(default_factory=set, init=False)

    @property
    def best(self) -> Trial | None:
        """The best trial so far; the earliest one if scores are tied."""
        scored = [trial for trial in self.history if trial.score is not None]
        return max(scored, key=lambda trial: cast(float, trial.score), default=None)

    def run(self) -> None:
        """Run all rounds.

        An exception from ``ask`` ends the search. It propagates if nothing has been
        scored yet. Otherwise it becomes a warning, to keep the results paid for.
        """
        self.messages = self.prompts.opening()
        for iteration in range(1, self.n_iterations + 1):
            logger.info("Round %d of %d", iteration, self.n_iterations)
            try:
                self._run_round(iteration)
            except _AskFailed as failure:
                if self.best is None:
                    raise failure.error from None
                warnings.warn(
                    f"The LLM call failed in round {iteration}, so the search stopped "
                    f"early: {type(failure.error).__name__}: {failure.error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return

    def _run_round(self, iteration: int) -> None:
        """Ask for blueprints, try each, and queue the request for the next round.

        An unreadable response uses up the round. The LLM is then asked again.
        """
        try:
            blueprints = self._propose(self.messages)
        except ResponseError as error:
            logger.warning("Unreadable response: %s", error)
            follow_up = self.prompts.unreadable(error)
        else:
            for blueprint in blueprints[: self.n_blueprints]:
                self._try(blueprint, iteration)
            follow_up = self.prompts.refinement(self.history, self.best)
        if iteration < self.n_iterations:
            self.messages.append({"role": "user", "content": follow_up})

    def _propose(self, messages: list[Message]) -> list[Blueprint]:
        """Ask for blueprints and add the response to ``messages``."""
        try:
            response = self.ask(messages)
        except Exception as error:
            raise _AskFailed(error) from error
        messages.append({"role": "assistant", "content": response})
        return parse_response(response)

    def _try(self, blueprint: Blueprint, iteration: int) -> None:
        """Evaluate a blueprint, and have it repaired if it fails."""
        trial = self._evaluate(blueprint, iteration)
        for _ in range(self.n_fix_attempts):
            if trial is None or trial.error is None:
                return
            request = {"role": "user", "content": self.prompts.fix(trial)}
            try:
                fixed = self._propose([*self.messages, request])[0]
            except ResponseError as error:
                logger.warning("Unreadable response to a fix request: %s", error)
                continue
            # A repair that was tried before teaches nothing: keep the last failure.
            trial = self._evaluate(fixed, iteration) or trial

    def _evaluate(self, blueprint: Blueprint, iteration: int) -> Trial | None:
        """Score a blueprint and record the trial, or return None for a repeat."""
        try:
            key = normalize(blueprint.spec)
        except SpecError:
            key = blueprint.spec
        if key in self._seen:
            logger.info("  %s: skipped, already evaluated", blueprint.name)
            return None
        self._seen.add(key)

        score: float | None = None
        error: str | None = None
        try:
            value = self.evaluate(blueprint.spec)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
        else:
            # NaN compares false with everything, so it must never be ranked.
            if math.isfinite(value):
                score = value
            else:
                error = f"The cross-validated score is not finite ({value})."

        trial = Trial(
            name=blueprint.name,
            spec=blueprint.spec,
            reason=blueprint.reason,
            iteration=iteration,
            score=score,
            error=error,
        )
        self.history.append(trial)
        logger.info("  %s: %s", trial.name, error if score is None else f"{score:.6g}")
        return trial


class _AskFailed(Exception):
    """Carries an error out of ``ask``, apart from errors in the loop itself."""

    def __init__(self, error: Exception) -> None:
        """Wrap ``error``, the exception that ``ask`` raised."""
        super().__init__(str(error))
        self.error = error
