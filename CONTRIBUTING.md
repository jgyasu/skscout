# Contributing

## Setup

You need [uv](https://docs.astral.sh/uv/). This installs everything for development:

```bash
uv sync --all-groups --extra llm
```

These are the checks that also run in CI:

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run sphinx-build -W --keep-going docs docs/_build/html
```

`uv run ruff format .` fixes the formatting, including that of code examples in Markdown
files. To read the documentation you built, open `docs/_build/html/index.html`.

The tests replay scripted LLM responses and need no API key. To also test a real LLM, set
`SKSCOUT_LIVE_MODEL` to a litellm model name and run `uv run pytest -m live`.

## Code structure

The code is in three layers, each of which only imports from those below it:

- `estimators`: the public classes, in one subpackage per kind of estimator
- `core`: the research loop, prompts, evaluation and access to the LLM
- `utils`: the estimator registry, the spec parser and the dataset description

## Adding estimators

To support another kind of estimator, add a subpackage to `estimators` with a `TaskSpec`
and a class, like `regression`. Tasks without a target also need their own evaluation in
`core/_evaluation.py`.

To add another search method for an existing kind, add a file to its subpackage. Name the
class after the method, followed by the kind (`<Method>Classifier`), and the file after the
method (`_<method>.py`). Variations of the same method are parameters, not classes.

## Releasing

To release, set the version in `pyproject.toml`, update `CHANGELOG.md` and publish a
GitHub release. The `publish` workflow uploads it by
[trusted publishing](https://docs.pypi.org/trusted-publishers/), which has to be set up
on PyPI once, for the workflow `publish.yml` and the environment `pypi`.
