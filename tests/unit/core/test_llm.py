"""Configuration of the LLM. Actual calls are covered by the integration tests."""

import sys

import pytest

from skautoresearch.core._llm import make_ask


def test_missing_llm_tells_what_to_pass():
    with pytest.raises(ValueError, match="'llm' is not set"):
        make_ask(None, None)


def test_params_that_would_be_ignored_are_rejected():
    with pytest.raises(ValueError, match="llm_params"):
        make_ask(lambda messages: "", {"temperature": 0})


def test_missing_litellm_tells_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(ImportError, match=r"skautoresearch\[llm\]"):
        make_ask("provider/model", None)
