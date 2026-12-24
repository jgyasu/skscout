"""The litellm adapter, against the real library."""

import json
import os

import pytest
from sklearn.datasets import load_iris

from skautoresearch import AutoResearchClassifier
from skautoresearch.core._blueprint import Blueprint, dump_response

pytest.importorskip("litellm")


def test_response_is_read_through_litellm():
    """litellm's own mock replaces the network, but not its handling of arguments."""
    response = dump_response([Blueprint("a", "LogisticRegression(max_iter=1000)")])
    model = AutoResearchClassifier(
        "openai/gpt-4o-mini",
        n_iterations=1,
        llm_params={"mock_response": response, "api_key": "unused"},
    )
    model.fit(*load_iris(return_X_y=True))
    assert model.best_score_ > 0.9
    assert json.loads(model.conversation_[-1]["content"]) == json.loads(response)


@pytest.mark.live
@pytest.mark.skipif(
    "SKAUTORESEARCH_LIVE_MODEL" not in os.environ,
    reason="set SKAUTORESEARCH_LIVE_MODEL to a litellm model name to run",
)
def test_real_llm_finds_a_model():
    model = AutoResearchClassifier(
        os.environ["SKAUTORESEARCH_LIVE_MODEL"], n_iterations=2, n_blueprints=2
    )
    model.fit(*load_iris(return_X_y=True))
    assert model.best_score_ > 0.9
