# skscout

LLM-driven scouting for scikit-learn and compatible estimators.

skscout finds estimators for your data. You call fit on an skscout estimator, and a language model does what you would otherwise do by hand: it proposes a few models, looks at how they score, and uses the results to propose better ones. What you get back is the best model it found as a scikit-learn compatible estimator or a pipeline.

```bash
pip install "skscout[llm]"
```

```python
from sklearn.datasets import load_breast_cancer

from skscout import AutoResearchClassifier

X, y = load_breast_cancer(return_X_y=True, as_frame=True)

clf = AutoResearchClassifier("openrouter/deepseek/deepseek-v4-flash-0731")
clf.fit(X, y)
clf.best_spec_
```

## Where to go next

- [](user_guide.md) explains how the search works and how to control it.
- [](examples.md) show full searches with a hosted and a local LLM.
- [](privacy_and_safety.md) lists what the LLM gets to see, and what its answers can do.
- [](api.md) describes every parameter and attribute.

```{toctree}
:hidden:

user_guide
examples
privacy_and_safety
api
```

```{toctree}
:hidden:
:caption: Project

GitHub <https://github.com/jgyasu/skscout>
Changelog <https://github.com/jgyasu/skscout/blob/main/CHANGELOG.md>
```
