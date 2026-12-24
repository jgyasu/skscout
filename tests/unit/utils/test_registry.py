"""Resolution rules, tested on fake packages to not depend on what is installed."""

import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from skautoresearch.exceptions import UnknownEstimatorError
from skautoresearch.utils import _registry

SVC_PATH = "sklearn.svm.SVC"
NAIVE_BAYES_PATH = "sklearn.naive_bayes.GaussianNB"


def fake_package(pypi_name, paths, types=None):
    class Package:
        _type_of_objs = types or {}

        def __init__(self, name):
            self._obj = paths[name]

        @staticmethod
        def get_class_tag(tag):
            return {"pkg_pypi_name": pypi_name}[tag]

        @staticmethod
        def contained_ids():
            return list(paths)

    return Package


@pytest.fixture
def use_packages(monkeypatch):
    """Replace the registry's packages, given as (package, is installed) pairs."""

    def use(*packages):
        installed = {_registry._pypi_name(p): is_there for p, is_there in packages}
        monkeypatch.setattr(_registry, "_packages", lambda: [p for p, _ in packages])
        monkeypatch.setattr(_registry, "_is_installed", installed.__getitem__)

    def clear():
        _registry.resolve.cache_clear()
        _registry.available.cache_clear()

    clear()
    yield use
    clear()


def test_name_clash_goes_to_the_first_package(use_packages):
    use_packages(
        (fake_package("scikit-learn", {"Same": SVC_PATH}), True),
        (fake_package("mlxtend", {"Same": NAIVE_BAYES_PATH}), True),
    )
    assert _registry.resolve("Same") is SVC


def test_name_clash_falls_through_to_an_installed_package(use_packages):
    use_packages(
        (fake_package("lightgbm", {"Same": SVC_PATH}), False),
        (fake_package("mlxtend", {"Same": NAIVE_BAYES_PATH}), True),
    )
    assert _registry.resolve("Same") is GaussianNB


def test_missing_package_is_named_and_not_offered(use_packages):
    use_packages((fake_package("lightgbm", {"LGBM": SVC_PATH}), False))
    with pytest.raises(UnknownEstimatorError, match=r"not installed: lightgbm"):
        _registry.resolve("LGBM")
    assert _registry.available("classifier") == ()


@pytest.mark.parametrize("path", ["sklearn.svm.Gone", "sklearn.gone.Gone"])
def test_class_removed_from_its_package_is_not_offered(use_packages, path):
    package = fake_package(
        "scikit-learn", {"Gone": path, "SVC": SVC_PATH}, {"Gone": "classifier"}
    )
    use_packages((package, True))
    with pytest.raises(UnknownEstimatorError, match="could not be imported"):
        _registry.resolve("Gone")
    assert _registry.available("classifier") == ("SVC",)


def test_types_come_from_the_index_and_else_from_the_base_class(use_packages):
    no_mixin = "sklearn.model_selection.KFold"
    package = fake_package(
        "catboost",
        {"Indexed": no_mixin, "Both": no_mixin, "ByMixin": SVC_PATH},
        {"Indexed": "classifier", "Both": ["classifier", "regressor"]},
    )
    use_packages((package, True))
    assert _registry.available("classifier") == ("Both", "ByMixin", "Indexed")
    assert _registry.available("regressor") == ("Both",)
