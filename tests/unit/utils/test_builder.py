"""The builder must accept what LLMs legitimately write, and run nothing else.

Most of this is up to aiondemand's ``craft``, and must stay true when it is updated.
"""

import pytest
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC

from skscout.exceptions import SpecError
from skscout.utils._builder import build, class_names, normalize


def test_builds_nested_estimator_with_all_literal_kinds():
    model = build(
        """
        Pipeline([
            ("prepare", ColumnTransformer([("fill", SimpleImputer(
                strategy="constant", fill_value="Missing"), ["Age", "Home Town"])])),
            ("model", SVC(C=1e3, class_weight={0: 1, 1: 2.5}, tol=+0.1, max_iter=-1,
                          probability=False, random_state=None)),
        ])
        """
    )

    prepare, svc = model.named_steps["prepare"], model.named_steps["model"]
    # aiod's own lookup fails on both of these: the class name clashes with sktime's,
    # and capitalized words inside of strings are mistaken for class names.
    assert type(prepare) is ColumnTransformer
    assert prepare.transformers[0][2] == ["Age", "Home Town"]
    assert prepare.transformers[0][1].fill_value == "Missing"
    assert type(svc) is SVC
    assert (svc.C, svc.class_weight, svc.max_iter) == (1000.0, {0: 1, 1: 2.5}, -1)


@pytest.mark.parametrize(
    "spec",
    [
        "__import__('os').system('true')",
        "SVC(C=__import__('os').getpid())",
        "SVC().__class__",
        "SVC.__init__.__globals__",
        "(lambda: SVC())()",
        "[SVC() for _ in range(3)]",
        "SVC(**{'C': 1.0})",
        "Pipeline(*[[]])",
        "SVC(kernel=f'{1}')",
        "SVC(C=10 ** 10 ** 10)",
        "(x := SVC())",
        "import os",
        "SVC(); SVC()",
    ],
)
def test_rejects_everything_but_constructor_calls_and_literals(spec):
    with pytest.raises(
        ValueError, match=r"not allowed|not a known|unsafe|Not a single"
    ):
        build(spec)


@pytest.mark.parametrize("name", ["eval", "exec", "open", "print", "Popen", "NoSuch"])
def test_only_registered_names_can_be_called(name):
    with pytest.raises(SpecError, match="not a known estimator"):
        build(f"{name}('1')")


@pytest.mark.parametrize("spec", ["", "SVC(", "(" * 10_000])
def test_malformed_spec_is_a_spec_error(spec):
    with pytest.raises(SpecError):
        build(spec)


def test_constructor_errors_keep_their_type_for_the_llm_to_learn_from():
    with pytest.raises(TypeError, match="bogus"):
        build("SVC(bogus=1)")


def test_normalize_ignores_formatting_but_not_meaning():
    assert normalize("SVC( C = 1.0,kernel='rbf' )") == normalize(
        'SVC(C=1., kernel="rbf")'
    )
    assert normalize("SVC(C=1.0)") != normalize("SVC(C=2.0)")


def test_class_names_ignores_capitalized_strings():
    spec = "Pipeline([('Scale', StandardScaler()), ('M', SVC()), ('N', SVC())])"
    assert class_names(spec) == ["Pipeline", "StandardScaler", "SVC"]
