"""Pins down what `_registry` assumes about aiod's private interface.

If one of these fails after an update of aiondemand, adapt `_registry`.
"""

import pytest
from sklearn.utils import all_estimators

from skautoresearch.exceptions import UnknownEstimatorError
from skautoresearch.utils import _registry


def test_every_supported_package_is_found_in_order_of_priority():
    names = [_registry._pypi_name(package) for package in _registry._packages()]
    assert names == list(_registry.PACKAGE_PRIORITY)


def test_scikit_learn_names_resolve_to_scikit_learn():
    """Names that clash with other packages are the reason `aiod.get` is not used."""
    package = _registry._packages()[0]
    resolved = {}
    for name in package.contained_ids():
        try:
            resolved[name] = _registry.resolve(name)
        except UnknownEstimatorError:
            continue  # not in the installed version
    assert len(resolved) > 200
    assert all(cls.__module__.startswith("sklearn.") for cls in resolved.values())


@pytest.mark.parametrize("kind", ["classifier", "regressor", "transformer"])
def test_scikit_learn_is_covered(kind):
    """Allows for a few new classes that the index does not have yet."""
    expected = {name for name, _ in all_estimators(type_filter=kind)}
    missing = expected - set(_registry.available(kind))
    assert len(missing) <= 0.1 * len(expected), missing


def test_every_registered_name_has_an_import_location():
    for package in _registry._packages():
        for name in package.contained_ids():
            assert "." in package(name)._obj
