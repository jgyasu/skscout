"""Turn specification strings into estimators, without executing them as code.

A specification is a constructor call whose arguments are literals, containers of
literals, or further constructor calls::

    Pipeline([("scale", StandardScaler()), ("model", SVC(C=10.0))])

The string is parsed and interpreted node by node. ``eval`` is never involved, so
text written by an LLM cannot reach anything except registered constructors.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from typing import Any

from skautoresearch.exceptions import SpecError
from skautoresearch.utils import _registry

Resolver = Callable[[str], Callable[..., Any]]

_SIGNS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.USub: lambda value: -value,
    ast.UAdd: lambda value: +value,
}


def _parse(spec: str) -> ast.expr:
    try:
        return ast.parse(spec.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise SpecError(f"Not a single Python expression: {error}") from error


def normalize(spec: str) -> str:
    """Return ``spec`` with canonical formatting, so that equal specs compare equal."""
    return ast.unparse(_parse(spec))


def class_names(spec: str) -> list[str]:
    """Return the distinct names of the classes constructed in ``spec``."""
    names = (
        node.func.id
        for node in ast.walk(_parse(spec))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    )
    return list(dict.fromkeys(names))


def build(spec: str, resolve: Resolver = _registry.resolve) -> Any:
    """Construct the estimator that ``spec`` describes.

    Parameters
    ----------
    spec : str
        A constructor call, see the module docstring.
    resolve : callable
        Maps a class name to the class.

    Raises
    ------
    SpecError
        If ``spec`` is anything but nested constructor calls and literals.
    """

    def interpret(node: ast.expr) -> Any:
        match node:
            case ast.Constant(value=value):
                return value
            case ast.UnaryOp(
                op=op, operand=ast.Constant(value=int() | float() as value)
            ):
                if type(op) in _SIGNS:
                    return _SIGNS[type(op)](value)
            case ast.List(elts=items):
                return [interpret(item) for item in items]
            case ast.Tuple(elts=items):
                return tuple(interpret(item) for item in items)
            case ast.Dict(keys=keys, values=values):
                # A key of None is `**mapping`, which falls through to the error.
                if all(key is not None for key in keys):
                    return {
                        interpret(key): interpret(value)  # type: ignore[arg-type]
                        for key, value in zip(keys, values, strict=True)
                    }
            case ast.Call(func=ast.Name(id=name), args=args, keywords=keywords):
                if all(keyword.arg is not None for keyword in keywords):
                    return resolve(name)(
                        *(interpret(arg) for arg in args),
                        **{str(k.arg): interpret(k.value) for k in keywords},
                    )
        raise SpecError(
            f"{ast.unparse(node)!r} is not allowed. Use only constructor calls such "
            "as SVC(C=1.0), and numbers, strings, booleans, None, lists, tuples or "
            "dicts as arguments."
        )

    root = _parse(spec)
    if not isinstance(root, ast.Call):
        raise SpecError(f"{spec!r} is not a constructor call such as SVC(C=1.0).")
    return interpret(root)
