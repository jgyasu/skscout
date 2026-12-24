"""Shared fixtures. No test here needs an API key or network access."""

import pytest

from skautoresearch.core._blueprint import Blueprint, dump_response


class ScriptedLLM:
    """Stands in for an LLM: replays responses and records what it was sent.

    A response is a list of specs, raw text, or an exception to raise. The last one is
    repeated if there are more calls than responses.
    """

    def __init__(self, *responses):
        self.responses = responses
        self.calls = []

    def __deepcopy__(self, memo):
        # `clone` copies parameters, but tests need to see the calls made by clones.
        return self

    def __call__(self, messages):
        response = self.responses[min(len(self.calls), len(self.responses) - 1)]
        self.calls.append([dict(message) for message in messages])
        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            return response
        return dump_response([Blueprint(name=spec, spec=spec) for spec in response])

    def sent(self, call):
        """Return the text of the last message of a call."""
        return self.calls[call][-1]["content"]


@pytest.fixture
def scripted_llm():
    return ScriptedLLM
