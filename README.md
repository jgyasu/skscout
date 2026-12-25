# skscout

LLM-driven scouting for scikit-learn and compatible estimators.

skscout finds estimators for your data. You call `fit` on an skscout estimator, and a language model does what you would otherwise do by hand: it proposes a few models, looks at how they score, and uses the results to propose better ones. What you get back is the best model it found as a scikit-learn compatible estimator or a pipeline.

skscout is inspired by sktime's
[`AutoResearchForecaster`](https://www.sktime.net/docs/api-reference/sktimeforecastingagenticautoresearchforecaster/)
and Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch).

## How it works

Unlike in a grid search, you do not choose the models or the settings to try. The LLM does,
and it learns from each iteration:

1. **Describe:** The LLM is told what your data looks like, the data description is built into the prompt from column names, types and summary statistics. LLM never sees the rows themselves.
2. **Propose:** It answers with a few *blueprints*. A blueprint is a complete model description, it might be a single estimator or a pipeline including preprocessing steps, written as text. For example,

   ```txt
   "Pipeline([('impute', SimpleImputer()), ('scale', StandardScaler()), ('model', Ridge(alpha=1.0))])"
   ```

3. **Test:** skscout builds each blueprint as live instances and cross-validates it on your data. If one fails, the LLM sees the error and can repair it.
4. **Refine:** The LLM is fed with the scores after cross-validation of all the proposed blueprints and then it proposes the next blueprints to try out.

After the last iteration, the best blueprint is fitted on all of your data. Based on your time and compute budget, change `n_iterations` (default 3) and `n_blueprints` (default 5).

## Installation

```bash
pip install "skscout[llm]"
```

The `llm` extra installs [litellm](https://docs.litellm.ai), which connects to most LLM
providers. You can choose to not use it if you write your own LLM function.

## Usage

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from skscout import AutoResearchClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# The example uses OpenRouter's API and the key is read from the environment.
# You can choose to use any model provider. The calls in this example are
# routed via litellm.
clf = AutoResearchClassifier(
    llm="openrouter/deepseek/deepseek-v4-flash-0731",
    scoring="roc_auc",
    verbose=1,
)
clf.fit(X_train, y_train)  # runs the search, then fits the winning model

clf.predict(X_test)
clf.best_spec_  # the winning model, as text
clf.best_estimator_  # the same, fitted
pd.DataFrame(clf.history_)  # everything that was tried, along with scores and reasoning
```

`AutoResearchRegressor` works the same way.

If you don't want to use litellm, pass a function defined from chat messages to the response text:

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
