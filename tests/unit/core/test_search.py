"""The loop's decisions, isolated from estimators: specs are scored by a dict."""

import math

import pytest

from skautoresearch.core._search import Search


class EchoPrompts:
    """Prompts that expose which one was used, and with what."""

    def opening(self):
        return [{"role": "user", "content": "opening"}]

    def refinement(self, history, best):
        return f"refine {best.spec if best else None}"

    def fix(self, trial):
        return f"fix {trial.spec}"

    def unreadable(self, error):
        return "unreadable"


def run(llm, scores, *, n_iterations=1, n_blueprints=5, n_fix_attempts=0):
    evaluated = []

    def evaluate(spec):
        evaluated.append(spec)
        outcome = scores[spec]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    search = Search(
        ask=llm,
        evaluate=evaluate,
        prompts=EchoPrompts(),
        n_iterations=n_iterations,
        n_blueprints=n_blueprints,
        n_fix_attempts=n_fix_attempts,
    )
    search.run()
    return search, evaluated


def test_best_is_the_highest_score_across_rounds(scripted_llm):
    llm = scripted_llm(["A()", "B()"], ["C()"])
    search, _ = run(llm, {"A()": -3.0, "B()": -1.0, "C()": -2.0}, n_iterations=2)
    assert search.best.spec == "B()"
    assert [(t.spec, t.iteration) for t in search.history] == [
        ("A()", 1),
        ("B()", 1),
        ("C()", 2),
    ]


@pytest.mark.parametrize("bad", [math.nan, math.inf, ValueError("no")])
@pytest.mark.parametrize("order", [["Bad()", "Good()"], ["Good()", "Bad()"]])
def test_failures_never_win_regardless_of_order(scripted_llm, bad, order):
    search, _ = run(scripted_llm(order), {"Bad()": bad, "Good()": 0.1})
    assert search.best.spec == "Good()"
    failed = next(t for t in search.history if t.spec == "Bad()")
    assert failed.score is None
    assert failed.error


def test_ties_go_to_the_earliest(scripted_llm):
    search, _ = run(scripted_llm(["A()", "B()"]), {"A()": 0.5, "B()": 0.5})
    assert search.best.spec == "A()"


def test_repeated_specs_are_evaluated_once_even_if_formatted_differently(scripted_llm):
    llm = scripted_llm(["A(x=1)", "A( x = 1 )"], ["A(x=1)"])
    _, evaluated = run(llm, {"A(x=1)": 1.0}, n_iterations=2)
    assert evaluated == ["A(x=1)"]


def test_surplus_blueprints_are_ignored(scripted_llm):
    llm = scripted_llm(["A()", "B()", "C()"])
    _, evaluated = run(llm, dict.fromkeys(["A()", "B()"], 0.0), n_blueprints=2)
    assert evaluated == ["A()", "B()"]


def test_next_round_builds_on_the_results(scripted_llm):
    llm = scripted_llm(["A()"], ["B()"])
    run(llm, {"A()": 1.0, "B()": 2.0}, n_iterations=2)
    assert [m["role"] for m in llm.calls[1]] == ["user", "assistant", "user"]
    assert llm.sent(1) == "refine A()"


def test_fixes_stop_at_the_first_success(scripted_llm):
    llm = scripted_llm(["A()"], ["B()"], ["C()"], ["D()"])
    scores = {"A()": ValueError(), "B()": ValueError(), "C()": 1.0}
    search, evaluated = run(llm, scores, n_fix_attempts=5)
    assert evaluated == ["A()", "B()", "C()"]
    # Each request is about the latest failure.
    assert [llm.sent(1), llm.sent(2)] == ["fix A()", "fix B()"]
    # Repairs stay out of the main conversation.
    assert [m["content"] for m in search.messages if m["role"] == "user"] == ["opening"]


def test_fixes_stop_at_the_limit(scripted_llm):
    llm = scripted_llm(["A()"], ["B()"], ["C()"], ["D()"])
    failures = {spec: ValueError() for spec in ["A()", "B()", "C()"]}
    search, _ = run(llm, failures, n_fix_attempts=2)
    assert len(llm.calls) == 3
    assert search.best is None


def test_useless_fixes_use_up_attempts(scripted_llm):
    llm = scripted_llm(["A()"], ["A()"], "not json", ["B()"])
    search, evaluated = run(llm, {"A()": ValueError(), "B()": 1.0}, n_fix_attempts=3)
    assert evaluated == ["A()", "B()"]
    assert search.best.spec == "B()"


def test_unreadable_response_is_reported_back(scripted_llm):
    llm = scripted_llm("not json", ["A()"])
    search, _ = run(llm, {"A()": 1.0}, n_iterations=2)
    assert llm.sent(1) == "unreadable"
    assert search.best.spec == "A()"


def test_llm_error_propagates_if_there_is_nothing_to_lose(scripted_llm):
    with pytest.raises(PermissionError, match="bad key"):
        run(scripted_llm(PermissionError("bad key")), {}, n_iterations=3)


def test_llm_error_keeps_earlier_results(scripted_llm):
    llm = scripted_llm(["A()"], ConnectionError("offline"))
    with pytest.warns(RuntimeWarning, match="round 2.*offline"):
        search, _ = run(llm, {"A()": 1.0}, n_iterations=3)
    assert search.best.spec == "A()"
    assert len(llm.calls) == 2
