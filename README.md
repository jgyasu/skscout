# skscout

LLM-driven scouting for scikit-learn compatible estimators.

A blueprint is a complete model, such as a pipeline with all of its settings. An LLM
scouts for promising ones, each is cross-validated on your data, and the results go back
to the LLM so that it can find better ones. You get the best blueprint, fitted, as an
ordinary scikit-learn estimator.

Inspired by sktime's `AutoResearchForecaster` and Karpathy's autoresearch.

## Installation

```bash
pip install "skscout[llm]"
```

The `llm` extra installs [litellm](https://docs.litellm.ai), which connects to most LLM
providers. Leave it out if you bring your own LLM function.

## Usage

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from skscout import AutoResearchClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# Any litellm model name. The API key is read from the environment.
clf = AutoResearchClassifier("anthropic/claude-opus-5-6", scoring="roc_auc", verbose=1)
clf.fit(X_train, y_train)

clf.predict(X_test)
clf.best_spec_  # the winning pipeline, as text
clf.best_estimator_  # the same, fitted
pd.DataFrame(clf.history_)  # everything that was tried
```

`AutoResearchRegressor` works the same way.

To use any other LLM, pass a function from chat messages to the response text:

```python
def my_llm(messages: list[dict[str, str]]) -> str: ...


clf = AutoResearchClassifier(my_llm)
```

A fit makes at most `n_iterations * (1 + n_blueprints * n_fix_attempts)` LLM calls, which
is 18 by default, and 3 if nothing needs fixing.

## Which models can be proposed

Everything from scikit-learn, and if installed, from imbalanced-learn (classifiers only),
LightGBM, CatBoost, XGBoost (classifier only), feature-engine, mlxtend and scikit-lego. The
names come from the registry of
[aiondemand](https://pypi.org/project/aiondemand/). If several packages have a class of
the same name, scikit-learn's is used.

## Good to know

- **Your data.** The LLM receives column names, column types, summary statistics
  (including minimum and maximum), class proportions, scores and error messages. It does
  not receive rows. Text values that an error message quotes are masked, numbers are not.
- **Safety.** Responses are only accepted in a restricted form: they can construct
  registered estimators from literal arguments, and nothing else. This is not a sandbox,
  though: the estimators run with your permissions, and some have parameters that read or
  write files.
- **Scores.** `best_score_` is the best of many tries, so it is optimistic. Use held-out
  data for an honest estimate.
- **Run time.** There is no time limit per blueprint. Try a sample first if your dataset is
  large.
- **Reproducibility.** LLMs do not answer the same way twice. To reproduce a result, keep
  `best_spec_` or `best_estimator_`.
- **Not supported yet.** Sample weights, grouped cross-validation, multi-output targets.

## Development

```bash
uv sync --all-groups --extra llm
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

The tests replay scripted LLM responses and need no API key. To also test a real LLM, set
`SKSCOUT_LIVE_MODEL` to a litellm model name and run `uv run pytest -m live`.

The code is in three layers, each of which only imports from those below it:

- `estimators`: the public classes, in one subpackage per kind of estimator
- `core`: the research loop, prompts, evaluation and access to the LLM
- `utils`: the estimator registry, the spec parser and the dataset description

To support another kind of estimator, add a subpackage to `estimators` with a `TaskSpec`
and a class, like `regression`. Tasks without a target also need their own evaluation in
`core/_evaluation.py`.

To add another search method for an existing kind, add a file to its subpackage. Name the
class after the method, followed by the kind (`<Method>Classifier`), and the file after the
method (`_<method>.py`). Variations of the same method are parameters, not classes.

To release, set the version in `pyproject.toml`, update `CHANGELOG.md` and publish a
GitHub release. The `publish` workflow uploads it by
[trusted publishing](https://docs.pypi.org/trusted-publishers/), which has to be set up
on PyPI once, for the workflow `publish.yml` and the environment `pypi`.

## License

BSD-3-Clause
