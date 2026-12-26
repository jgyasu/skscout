"""Look up scikit-learn compatible estimator classes in the aiondemand registry.

The public ``aiod.get`` is not used:

* it has no notion of package priority, so ``ColumnTransformer`` may resolve to
  sktime's class instead of scikit-learn's;
* it cannot list what is registered;
* it replaces classes that fail to import by mock objects, which hides the reason.

Instead, names, import locations and types are read from aiod's index itself. This needs
the private ``aiod.models._registry`` lookup. The assumptions made about it are pinned
down in ``tests/integration/test_aiod_contract.py``.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from sklearn.base import ClassifierMixin, RegressorMixin, TransformerMixin

from skscout.exceptions import UnknownEstimatorError

#: PyPI names of the packages searched, highest priority first.
PACKAGE_PRIORITY = (
    "scikit-learn",
    "imbalanced-learn",
    "lightgbm",
    "catboost",
    "xgboost",
    "feature-engine",
    "mlxtend",
    "scikit-lego",
)

_MIXINS = {
    "classifier": ClassifierMixin,
    "regressor": RegressorMixin,
    "transformer": TransformerMixin,
}


def _pypi_name(package: Any) -> str:
    """Return a package's PyPI name, spelled as in PACKAGE_PRIORITY."""
    return str(package.get_class_tag("pkg_pypi_name")).replace("_", "-").lower()


@cache
def _packages() -> tuple[Any, ...]:
    """Return aiod's package descriptors for the supported packages, by priority."""
    # aiod is slow to import, so it is loaded on first use only.
    from aiod.models._registry._cls_lookup import _all_objects

    supported = [p for p in _all_objects() if _pypi_name(p) in PACKAGE_PRIORITY]
    return tuple(sorted(supported, key=lambda p: PACKAGE_PRIORITY.index(_pypi_name(p))))


@cache
def _is_installed(pypi_name: str) -> bool:
    """Whether a package is installed, without importing it."""
    try:
        version(pypi_name)
    except PackageNotFoundError:
        return False
    return True


@cache
def resolve(name: str) -> type:
    """Return the estimator class registered as ``name``.

    Raises
    ------
    UnknownEstimatorError
        If no supported, installed package provides a class of that name.
    """
    missing = []
    for package in _packages():
        if name not in package.contained_ids():
            continue
        pypi_name = _pypi_name(package)
        if not _is_installed(pypi_name):
            missing.append(pypi_name)
            continue
        module, _, attribute = package(name)._obj.rpartition(".")
        try:
            return getattr(import_module(module), attribute)
        except Exception as error:
            # Not only ImportError: the class may be gone from the installed version,
            # or a shared library may be missing, which is an OSError.
            raise UnknownEstimatorError(
                f"{name!r} could not be imported from {pypi_name}: {error}"
            ) from error
    if missing:
        raise UnknownEstimatorError(
            f"{name!r} requires a package that is not installed: {', '.join(missing)}."
        )
    raise UnknownEstimatorError(f"{name!r} is not a known estimator.")


def _has_type(package: Any, name: str, cls: type, estimator_type: str) -> bool:
    """Whether a class is of a type, by aiod's index or else by its base classes."""
    indexed = getattr(package, "_type_of_objs", {}).get(name)
    if indexed is None:
        mixin = _MIXINS.get(estimator_type)
        return mixin is not None and issubclass(cls, mixin)
    return estimator_type in ([indexed] if isinstance(indexed, str) else indexed)


@cache
def available(estimator_type: str) -> tuple[str, ...]:
    """Return the sorted names of all usable estimators of a type.

    Parameters
    ----------
    estimator_type : str
        For example ``"classifier"``, ``"regressor"`` or ``"transformer"``.
    """
    names: set[str] = set()
    seen: set[str] = set()
    for package in _packages():
        if not _is_installed(_pypi_name(package)):
            continue
        # A name belongs to the first package that has it, just as in `resolve`.
        for name in set(package.contained_ids()) - seen:
            seen.add(name)
            try:
                cls = resolve(name)
            except UnknownEstimatorError:
                continue
            if _has_type(package, name, cls, estimator_type):
                names.add(name)
    return tuple(sorted(names))
