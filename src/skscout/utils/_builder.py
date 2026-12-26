"""Turn specification strings into estimators, without running arbitrary code.

A specification is a constructor call whose arguments are literals, containers of
literals, or further constructor calls::

    Pipeline([("scale", StandardScaler()), ("model", SVC(C=10.0))])

Checking and constructing it is left to the safe mode of aiondemand's ``craft``.
"""

from __future__ import annotations

import ast
from typing import Any

from skscout.exceptions import SpecError
from skscout.utils import _registry


def _parse(spec: str) -> ast.expr:
    """Parse ``spec`` into a syntax tree without running it, or raise ``SpecError``."""
    try:
        return ast.parse(spec.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise SpecError(f"Not a single Python expression: {error}") from error


def normalize(spec: str) -> str:
    """Return ``spec`` with canonical formatting, so that equal specs compare equal."""
    return ast.unparse(_parse(spec))


def class_names(spec: str) -> list[str]:
    """Return the distinct names in ``spec``, which should all be classes."""
    nodes = ast.walk(_parse(spec))
    return list(dict.fromkeys(n.id for n in nodes if isinstance(n, ast.Name)))


def build(spec: str) -> Any:
    """Construct what ``spec`` describes.

    Raises ``ValueError`` if ``spec`` is not safe, of which ``SpecError`` is a kind, or
    else whatever a constructor raises.
    """
    # aiod is slow to import, so it is loaded on first use only.
    from aiod.models._registry._craft import craft

    # craft allows arithmetic, but 10 ** 10 ** 10 would never finish.
    if any(isinstance(node, ast.BinOp) for node in ast.walk(_parse(spec))):
        raise SpecError("Arithmetic is not allowed, write the resulting number.")

    # Looked up here since craft may pick the class of another package, see _registry.
    classes = {name: _registry.resolve(name) for name in class_names(spec)}
    try:
        return craft(normalize(spec), safe=True, namespace_plugin=classes)
    except ValueError as error:
        # If a constructor failed, its own error tells the LLM what to fix.
        raise error.__cause__ or error from None
