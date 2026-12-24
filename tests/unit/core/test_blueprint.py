"""Reading responses: tolerate harmless deviations, report the rest."""

import pytest

from skautoresearch.core._blueprint import Blueprint, dump_response, parse_response
from skautoresearch.exceptions import ResponseError

BLUEPRINT = Blueprint(name="a", spec="SVC()", reason="because")


def test_the_documented_format_can_be_read():
    assert parse_response(dump_response([BLUEPRINT])) == [BLUEPRINT]


def test_markdown_fence_and_surrounding_prose_are_tolerated():
    text = f"Here you go:\n```json\n{dump_response([BLUEPRINT])}\n```\nGood luck!"
    assert parse_response(text) == [BLUEPRINT]


def test_one_bad_entry_does_not_discard_the_good_ones():
    text = '{"blueprints": [{"name": "no spec"}, "nonsense", {"spec": "SVC()"}]}'
    assert parse_response(text) == [Blueprint(name="unnamed", spec="SVC()")]


@pytest.mark.parametrize(
    "text",
    ["", "I cannot help.", "[]", "{}", '{"blueprints": []}', '{"blueprints": [{}]}'],
)
def test_response_without_usable_blueprint_is_an_error(text):
    with pytest.raises(ResponseError):
        parse_response(text)
