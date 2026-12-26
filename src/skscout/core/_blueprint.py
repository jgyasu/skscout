"""Blueprints: what the LLM proposes, how it is read, and how it turned out."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from skscout.exceptions import ResponseError

logger = logging.getLogger(__name__)

#: JSON schema of a response. The single source for prompt and structured output.
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "blueprints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "reason": {"type": "string"},
                    "spec": {"type": "string"},
                },
                "required": ["name", "reason", "spec"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["blueprints"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Blueprint:
    """A proposed estimator."""

    name: str
    spec: str
    reason: str = ""


@dataclass(frozen=True)
class Trial:
    """A blueprint that was evaluated.

    Attributes
    ----------
    name : str
        A short name, given by the LLM.
    spec : str
        The estimator, as text.
    reason : str
        Why the LLM proposed it.
    iteration : int
        The round it was proposed in, starting at 1.
    score : float or None
        Mean cross-validated score, higher is better. None if evaluation failed.
    error : str or None
        Why evaluation failed. None if it succeeded.
    """

    name: str
    spec: str
    reason: str
    iteration: int
    score: float | None = None
    error: str | None = None


def dump_response(blueprints: list[Blueprint] | tuple[Blueprint, ...]) -> str:
    """Write blueprints in the format that ``parse_response`` reads."""
    items = [{"name": b.name, "reason": b.reason, "spec": b.spec} for b in blueprints]
    return json.dumps({"blueprints": items}, indent=2)


def parse_response(text: str) -> list[Blueprint]:
    """Read the blueprints in an LLM response.

    Models without structured output like to wrap JSON in a Markdown fence, which is
    tolerated. Unusable entries are skipped as long as one usable entry remains.

    Raises
    ------
    ResponseError
        If there is no usable blueprint.
    """
    fenced = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL)
    try:
        payload = json.loads(fenced.group(1) if fenced else text)
    except json.JSONDecodeError as error:
        raise ResponseError(f"Response is not valid JSON: {error}") from error

    items = payload.get("blueprints") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ResponseError('Response must be a JSON object with a "blueprints" list.')

    blueprints = []
    for item in items:
        spec = item.get("spec") if isinstance(item, dict) else None
        if not isinstance(spec, str) or not spec.strip():
            logger.warning("Skipping a blueprint without a spec: %r", item)
            continue
        name, reason = item.get("name") or "unnamed", item.get("reason") or ""
        blueprints.append(Blueprint(name=str(name), spec=spec, reason=str(reason)))
    if not blueprints:
        raise ResponseError('No blueprint in the response has a "spec" string.')
    return blueprints
