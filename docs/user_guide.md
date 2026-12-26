# User guide

## How the search works

Unlike in a grid search, you do not choose the models or the settings to try. The LLM does,
and it learns from each iteration:

1. **Describe.** The LLM is told what your data looks like: column names, types and summary
   statistics. It never sees the rows themselves.
2. **Propose.** It answers with a few *blueprints*. A blueprint is a complete model written
   as text, either a single estimator or a pipeline with preprocessing steps:

   ```text
   Pipeline([
       ('impute', SimpleImputer()),
       ('scale', StandardScaler()),
       ('model', Ridge(alpha=1.0)),
   ])
   ```

3. **Test.** skscout builds each blueprint and cross-validates it on your data. If one
   fails, the LLM sees the error and can repair it.
4. **Refine.** The LLM sees all scores and errors, and proposes the next blueprints.

After the last iteration, the best blueprint is fitted on all of your data.

## Choosing an LLM

### With litellm

The `llm` extra installs [litellm](https://docs.litellm.ai), which connects to most
providers. Pass the name of a model as litellm spells it:

```python
clf = AutoResearchClassifier("openrouter/deepseek/deepseek-v4-flash-0731")
```

litellm reads the API key from an environment variable that depends on the provider, for
example `OPENROUTER_API_KEY` or `ANTHROPIC_API_KEY`.

```{warning}
Do not pass the key in `llm_params`. Parameters are shown when the estimator is printed,
and saved when it is pickled.
```

`llm_params` is for everything else that `litellm.completion` accepts, such as
`llm_params={"temperature": 0.2}`.

Models that run on your own machine work too, for example through
[Ollama](https://docs.litellm.ai/docs/providers/ollama) with a name like
`ollama_chat/<model>`. Set `llm_params={"num_ctx": 16384}` as well, because Ollama may
otherwise cut off long conversations.

There are example notebooks for
[a hosted model from OpenRouter](https://github.com/jgyasu/skscout/blob/main/examples/01_skscout_with_hosted_llm.ipynb) and
[a local model from Ollama](https://github.com/jgyasu/skscout/blob/main/examples/00_skscout_with_local_llm.ipynb).

### With your own function

Any function that takes the chat messages and returns the response text works as well, and
does not need litellm:

```python
def my_llm(messages: list[dict[str, str]]) -> str: ...


clf = AutoResearchClassifier(my_llm)
```

Each message is a dict with the keys `"role"` and `"content"`. The conversation starts with
a `"system"` message, which describes the JSON format that the response must have.

## Controlling cost and run time

Each iteration makes one LLM call to propose blueprints, plus one for each repair attempt
if a blueprint fails. With the default settings, a fit makes 3 calls if nothing fails, and
18 at most.

| Parameter | Default | Effect |
|---|---|---|
| `n_iterations` | 3 | How often the LLM can learn from results |
| `n_blueprints` | 5 | How many blueprints are tested per iteration |
| `n_fix_attempts` | 1 | How often a failed blueprint may be repaired, 0 turns repairs off |
| `n_jobs` | `None` | How many cross-validation folds run in parallel |

Testing blueprints makes no LLM calls, but takes time on your machine. There is no time
limit per blueprint, so try a sample first if your dataset is large. Set `verbose=1` to
follow the progress.

If an LLM call fails after something has been scored, the search stops with a warning and
keeps the best blueprint so far.

## Choosing how blueprints are scored

### Metric

`scoring` accepts the name of any scikit-learn metric, or a scorer. The default is accuracy
for classification and R² for regression.

```python
clf = AutoResearchClassifier(my_llm, scoring="roc_auc")
```

It decides which blueprint wins. The `score` method still reports accuracy or R², as for
any other scikit-learn estimator.

### Cross-validation

`cv` accepts the same values as in scikit-learn: a number of folds, a splitter, or your own
list of splits.

```python
from sklearn.model_selection import StratifiedKFold

splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
clf = AutoResearchClassifier(my_llm, cv=splitter)
```

The splits are drawn once per fit, so all blueprints are scored on the same ones. A plain
number does not shuffle the data. If your rows are sorted, pass a splitter that does.

Splitters that need groups cannot be passed directly, but their splits can:

```python
from sklearn.model_selection import GroupKFold

splits = list(GroupKFold(n_splits=5).split(X, y, groups))
clf = AutoResearchClassifier(my_llm, cv=splits)
```

## Looking at the results

A fitted estimator predicts like any other. It also tells you what was found, and how:

```python
clf.best_spec_  # the winning blueprint, as text
clf.best_estimator_  # the same, fitted
clf.best_score_  # its mean cross-validated score
pd.DataFrame(clf.history_)  # everything that was tried, with scores, errors and reasons
```

```{note}
`best_score_` is the best of many tries, so it is optimistic. Use held-out data for an
honest estimate.
```

LLMs do not answer the same way twice, so another fit may find a different model.

## Which models can be proposed

The LLM can choose from the classifiers, regressors and transformers of scikit-learn, and
of these packages if they are installed in your environment:

- imbalanced-learn (classifiers only)
- LightGBM
- CatBoost
- XGBoost (classifier only)
- feature-engine
- mlxtend
- scikit-lego

The estimator context come from the registry of
[aiondemand](https://aiondemand.github.io/aiondemand/). If several packages have a class of
the same name, scikit-learn's is used.
