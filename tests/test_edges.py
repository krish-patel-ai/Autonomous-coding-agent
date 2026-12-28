import pytest

import edges
from tests.conftest import make_state


@pytest.mark.parametrize("valid, retries, expected", [
    (True, 0, "test_generator"),
    (True, 5, "test_generator"),
    (False, 0, "debugger"),
    (False, 2, "debugger"),
    (False, 3, "__end__"),
])
def test_route_after_ast(valid, retries, expected):
    assert edges.route_after_ast(make_state(ast_valid=valid, retries=retries)) == expected


@pytest.mark.parametrize("passed, retries, expected", [
    (True, 0, "hypothesis"),
    (False, 0, "debugger"),
    (False, 2, "debugger"),
    (False, 3, "hypothesis"),  # out of debugger budget: move on
])
def test_route_after_test(passed, retries, expected):
    assert edges.route_after_test(make_state(passed=passed, retries=retries)) == expected


def test_route_after_hypothesis_never_blocks():
    assert edges.route_after_hypothesis(make_state(hypothesis_result="⚠️ Edge case")) == "benchmark"


@pytest.mark.parametrize("error, retries, expected", [
    ("", 0, "security"),
    ("Too slow: 6000ms. Optimize algorithm.", 0, "debugger"),
    ("too slow", 3, "security"),
    ("Please OPTIMIZE this", 1, "debugger"),
    ("ZeroDivisionError", 0, "security"),
])
def test_route_after_benchmark(error, retries, expected):
    assert edges.route_after_benchmark(make_state(error=error, retries=retries)) == expected


@pytest.mark.parametrize("secure, retries, expected", [
    (True, 0, "complexity"),
    (False, 0, "coder"),
    (False, 1, "coder"),
    (False, 2, "complexity"),
])
def test_route_after_security(secure, retries, expected):
    state = make_state(is_secure=secure, security_retries=retries)
    assert edges.route_after_security(state) == expected


@pytest.mark.parametrize("simple, retries, expected", [
    (True, 0, "reflection"),
    (False, 0, "coder"),
    (False, 1, "coder"),
    (False, 2, "reflection"),
])
def test_route_after_complexity(simple, retries, expected):
    state = make_state(is_simple=simple, complexity_retries=retries)
    assert edges.route_after_complexity(state) == expected


@pytest.mark.parametrize("ok, retries, expected", [
    (True, 0, "reviewer"),
    (False, 0, "coder"),
    (False, 2, "coder"),
    (False, 3, "reviewer"),
])
def test_route_after_reflection(ok, retries, expected):
    state = make_state(reflection_ok=ok, reflection_retries=retries)
    assert edges.route_after_reflection(state) == expected


def test_route_after_reflection_tolerates_missing_counter():
    state = make_state(reflection_ok=False)
    del state["reflection_retries"]
    assert edges.route_after_reflection(state) == "coder"


def test_debugger_retries_do_not_drain_reflection_budget():
    # Separate budgets: an exhausted debugger counter must not end reflection early.
    state = make_state(reflection_ok=False, retries=3, reflection_retries=0)
    assert edges.route_after_reflection(state) == "coder"
