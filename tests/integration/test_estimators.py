"""The estimators from end to end, with only the LLM replaced."""

import inspect
import logging
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from skscout import (
    AutoResearchClassifier,
    AutoResearchRegressor,
    NoValidBlueprintError,
)
from skscout.core._blueprint import Blueprint, dump_response


# The checks include data with missing values, hence the imputers.
def propose_simple_classifier(messages):
    spec = "Pipeline([('fill', SimpleImputer()), ('model', LogisticRegression())])"
    return dump_response([Blueprint("simple", spec)])


def propose_simple_regressor(messages):
    spec = "Pipeline([('fill', SimpleImputer()), ('model', Ridge())])"
    return dump_response([Blueprint("simple", spec)])


@parametrize_with_checks(
    [
        AutoResearchClassifier(propose_simple_classifier, n_iterations=1, cv=2),
        AutoResearchRegressor(propose_simple_regressor, n_iterations=1, cv=2),
    ]
)
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


@pytest.mark.parametrize("cls", [AutoResearchClassifier, AutoResearchRegressor])
def test_docstring_covers_exactly_the_parameters(cls):
    """The parameters are inherited, so the docstrings could easily fall behind."""
    section = cls.__doc__.split("Parameters\n")[1].split("Attributes\n")[0]
    documented = re.findall(r"^ *(\w+) : ", section, flags=re.MULTILINE)
    assert documented == list(inspect.signature(cls).parameters)


@pytest.fixture
def people():
    """A mixed-type table with missing values, and labels that depend on it."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"Age": rng.normal(40, 10, 120), "Town": rng.choice(["Aachen", "Bonn"], 120)}
    )
    y = np.where((X["Age"] > 40) ^ (X["Town"] == "Bonn"), "yes", "no")
    X.loc[::10, "Age"] = np.nan
    return X, y


PEOPLE_SPEC = """Pipeline([
    ("prepare", ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), ["Age"]),
        ("strings", OneHotEncoder(handle_unknown="ignore"), ["Town"]),
    ])),
    ("model", RandomForestClassifier(n_estimators=20, random_state=0)),
])"""


def test_research_on_mixed_data_learns_from_failures(scripted_llm, people):
    X, y = people
    llm = scripted_llm(
        ["LogisticRegression()", "DummyClassifier()"],  # the first fails on strings
        [PEOPLE_SPEC],
    )
    model = AutoResearchClassifier(llm, n_iterations=2, n_fix_attempts=0).fit(X, y)

    assert model.best_spec_ == PEOPLE_SPEC
    assert model.best_score_ > 0.8
    assert [t.score is None for t in model.history_] == [True, False, False]
    assert set(model.predict(X)) == {"yes", "no"}
    assert list(model.feature_names_in_) == ["Age", "Town"]

    feedback = llm.sent(1)
    assert "The best so far is 'DummyClassifier()'" in feedback
    assert "FAILED | LogisticRegression()" in feedback
    assert "could not convert string to float" in feedback

    sent = "\n".join(message["content"] for call in llm.calls for message in call)
    assert "'Town'" in sent
    assert "'Aachen'" not in sent
    assert "'Bonn'" not in sent


def test_failed_blueprint_is_repaired_with_the_signature_at_hand(scripted_llm):
    llm = scripted_llm(["Ridge(alhpa=2.0)"], ["Ridge(alpha=2.0)"])
    X, y = load_diabetes(return_X_y=True)
    model = AutoResearchRegressor(llm, n_iterations=1).fit(X, y)
    assert model.best_estimator_.alpha == 2.0
    assert "unexpected keyword argument 'alhpa'" in llm.sent(1)
    assert "Ridge(alpha=1.0, *, fit_intercept=True" in llm.sent(1)


def test_opening_offers_only_estimators_of_the_right_kind(scripted_llm):
    llm = scripted_llm(["Ridge()"])
    AutoResearchRegressor(llm, n_iterations=1).fit(*load_diabetes(return_X_y=True))
    system, user = (message["content"] for message in llm.calls[0])
    assert "RandomForestRegressor" in system
    assert "StandardScaler" in system
    assert "RandomForestClassifier" not in system
    assert "The metric is r2" in user


def test_wrong_kind_of_estimator_is_not_accepted(scripted_llm):
    # It would fit without any error, since the iris classes are numbers.
    llm = scripted_llm(["LinearRegression()", "DummyClassifier()"])
    model = AutoResearchClassifier(llm, n_iterations=1, n_fix_attempts=0)
    model.fit(*load_iris(return_X_y=True))
    assert "not a classifier" in model.history_[0].error


def test_specs_that_are_no_estimator_fail_like_any_other(scripted_llm):
    # They are safe, so they are constructed, and must be sorted out afterwards.
    wrong = ["42", "SVC", "[SVC()]", "Pipeline([('model', SVC)])"]
    llm = scripted_llm([*wrong, "DummyClassifier()"])
    model = AutoResearchClassifier(llm, n_iterations=1, n_fix_attempts=0)
    model.fit(*load_iris(return_X_y=True))
    assert [trial.spec for trial in model.history_ if trial.error] == wrong
    assert model.best_spec_ == "DummyClassifier()"


def test_scoring_selects_the_blueprint(scripted_llm):
    # On imbalanced data, always predicting the majority has the best accuracy here.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 1))
    y = (X[:, 0] + rng.normal(size=300) > 2.2).astype(int)
    informed = "LogisticRegression(class_weight='balanced')"
    llm = scripted_llm(["DummyClassifier()", informed])

    def best(scoring):
        model = AutoResearchClassifier(llm, n_iterations=1, scoring=scoring)
        return model.fit(X, y)

    assert best(None).best_spec_ == "DummyClassifier()"
    model = best("roc_auc")
    assert model.best_spec_ == informed
    expected = roc_auc_score(y, model.predict_proba(X)[:, 1])
    assert model.scorer_(model, X, y) == pytest.approx(expected)


def test_all_blueprints_are_scored_on_the_same_splits(scripted_llm):
    # Equivalent models can only tie if an unseeded splitter is drawn just once.
    llm = scripted_llm(["Ridge(alpha=1.0)", "Ridge(alpha=1.0, copy_X=True)"])
    model = AutoResearchRegressor(llm, n_iterations=1, cv=ShuffleSplit(3))
    model.fit(*load_diabetes(return_X_y=True))
    assert model.history_[0].score == model.history_[1].score


def test_optional_methods_mirror_the_best_estimator(scripted_llm):
    X, y = load_iris(return_X_y=True)

    def fit(spec):
        return AutoResearchClassifier(scripted_llm([spec]), n_iterations=1).fit(X, y)

    forest = fit("RandomForestClassifier(n_estimators=5)")
    assert forest.predict_proba(X).shape == (150, 3)
    assert not hasattr(forest, "decision_function")
    svm = fit("LinearSVC()")
    assert svm.decision_function(X).shape == (150, 3)
    assert not hasattr(svm, "predict_proba")


def test_works_inside_of_scikit_learn_tools(scripted_llm):
    X, y = load_iris(return_X_y=True)
    llm = scripted_llm(["LogisticRegression(max_iter=1000)"])
    model = AutoResearchClassifier(llm, n_iterations=1, cv=3)
    assert is_classifier(model)
    assert is_regressor(clone(AutoResearchRegressor(llm)))

    pipeline = make_pipeline(StandardScaler(), model)
    assert cross_val_score(pipeline, X, y, cv=3, error_score="raise").mean() > 0.9
    grid = {"autoresearchclassifier__scoring": ["accuracy", "neg_log_loss"]}
    GridSearchCV(pipeline, grid, cv=2, error_score="raise").fit(X, y)


def test_failure_of_all_blueprints_lists_the_reasons(scripted_llm):
    llm = scripted_llm(["NoSuchModel()"])
    model = AutoResearchClassifier(llm, n_iterations=1, n_fix_attempts=0)
    with pytest.raises(
        NoValidBlueprintError, match=r"NoSuchModel.*not a known estimator"
    ):
        model.fit(*load_iris(return_X_y=True))


@pytest.mark.parametrize("name", ["n_iterations", "n_blueprints", "n_fix_attempts"])
def test_invalid_limits_are_rejected_before_calling_the_llm(scripted_llm, name):
    llm = scripted_llm(["LogisticRegression()"])
    model = AutoResearchClassifier(llm, **{name: -1})
    with pytest.raises(ValueError, match=name):
        model.fit(*load_iris(return_X_y=True))
    assert llm.calls == []


def test_verbose_shows_progress_and_leaves_logging_as_it_was(scripted_llm, capsys):
    logger = logging.getLogger("skscout")
    before = (logger.level, list(logger.handlers))
    llm = scripted_llm(["DummyClassifier()"])
    model = AutoResearchClassifier(llm, n_iterations=1, verbose=1)
    model.fit(*load_iris(return_X_y=True))
    assert "DummyClassifier(): 0.333333" in capsys.readouterr().err
    assert (logger.level, logger.handlers) == before
