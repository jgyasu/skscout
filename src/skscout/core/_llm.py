"""Access to LLMs. This is the only module that touches ``litellm``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from skscout.core._blueprint import RESPONSE_SCHEMA
from skscout.core._search import Ask, Message

_DEFAULTS: dict[str, Any] = {
    "num_retries": 3,
    # Providers without structured output ignore response_format instead of failing.
    "drop_params": True,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "blueprints",
            "schema": RESPONSE_SCHEMA,
            "strict": True,
        },
    },
}


def make_ask(
    llm: str | Callable[[list[Message]], str] | None,
    llm_params: dict[str, Any] | None,
) -> Ask:
    """Return the function that sends messages to the LLM the user configured."""
    if llm is None:
        raise ValueError(
            "Parameter 'llm' is not set. Pass a litellm model name such as "
            "'provider/model', or a callable that maps messages to a response."
        )
    if callable(llm):
        if llm_params:
            raise ValueError("'llm_params' only applies if 'llm' is a model name.")
        return llm
    if not isinstance(llm, str):
        raise TypeError(f"'llm' must be a string or a callable, got {llm!r}.")

    try:
        import litellm
    except ImportError as error:
        raise ImportError(
            f"llm={llm!r} requires litellm: pip install 'skscout[llm]'. "
            "Alternatively, pass a callable as 'llm'."
        ) from error

    params = {**_DEFAULTS, **(llm_params or {})}

    def ask(messages: list[Message]) -> str:
        """Send the conversation through litellm and return the response text."""
        response = litellm.completion(model=llm, messages=messages, **params)
        return response.choices[0].message.content or ""

    return ask
