"""Full pipeline runs with a scripted LLM; generated code really executes."""

import config
import main
from tests.fakes import BAD_REFLECTION, SQUARE_CODE, happy_responses

HAPPY_ORDER = [
    "planner", "coder", "ast_validator", "test_generator", "tester", "hypothesis",
    "benchmark", "security", "complexity", "reflection", "reviewer", "explainer",
]


def test_happy_path_end_to_end(fake_llm):
    llm = fake_llm()
    result = main.run_agent("Write a function that squares a number")

    assert result["final_code"] == SQUARE_CODE.strip()
    assert result["explanation"] == "Squares a number. O(1)."
    assert result["passed"] and result["is_secure"] and result["is_simple"]
    assert result["reflection_ok"] and result["confidence_score"] == 9
    assert result["generated_tests_passed"] is True
    assert result["hypothesis_result"].startswith("✅")
    assert result["benchmark_ms"] > 0
    assert result["retries"] == 0
    assert result["sandbox_backend"] == "local"
    assert llm.calls == ["planner", "coder", "test_generator", "hypothesis",
                         "complexity", "reflection", "reviewer"]


def test_stream_yields_each_node_in_order(fake_llm):
    fake_llm()
    events = list(main.stream_agent("Square a number"))
    assert [name for name, _, _ in events] == HAPPY_ORDER
    final_state = events[-1][2]
    assert final_state["final_code"] == SQUARE_CODE.strip()


def test_syntax_error_goes_through_debugger(fake_llm):
    llm = fake_llm(happy_responses(coder="def square(n:\n    return n"))
    result = main.run_agent("Square a number")
    assert result["retries"] == 1
    assert result["passed"] is True
    assert llm.calls.count("debugger") == 1
    assert result["final_code"] == SQUARE_CODE.strip()


def test_runtime_error_goes_through_debugger(fake_llm):
    llm = fake_llm(happy_responses(coder="print(1/0)"))
    result = main.run_agent("Square a number")
    assert llm.calls.count("debugger") == 1
    assert result["passed"] is True


def test_ast_budget_exhaustion_ends_run(fake_llm):
    broken = "def f(:\n    pass"
    llm = fake_llm(happy_responses(coder=broken, debugger=broken))
    result = main.run_agent("Square a number")
    assert result["retries"] == 3
    assert result["ast_valid"] is False
    assert result["final_code"] == ""
    assert "reviewer" not in llm.calls


def test_insecure_code_is_rewritten_then_accepted(fake_llm):
    insecure = "def square(n: int) -> int:\n    return eval('n*n')\n\nprint(square(3))\n"
    llm = fake_llm(happy_responses(coder=[insecure, SQUARE_CODE]))
    result = main.run_agent("Square a number")
    assert llm.calls.count("coder") == 2
    assert result["is_secure"] is True
    assert result["security_retries"] == 1


def test_security_budget_gives_up_and_moves_on(fake_llm):
    insecure = "def square(n: int) -> int:\n    return eval('n*n')\n\nprint(square(3))\n"
    llm = fake_llm(happy_responses(coder=insecure))
    result = main.run_agent("Square a number")
    assert result["security_retries"] == 2
    assert result["is_secure"] is False
    assert llm.calls.count("coder") == 2  # one rewrite, then the budget is spent
    assert result["final_code"]  # still ships, flagged


def test_worst_case_retry_path_stays_under_recursion_limit(fake_llm):
    # Every gate fails as often as its budget allows: three debugger round
    # trips, then security, complexity and reflection each loop back to the
    # coder until their counters run out. This path is ~60 steps, more than
    # the old recursion_limit of 50.
    insecure = "def square(n: int) -> int:\n    return eval('n*n')\n\nprint(square(3))\n"
    llm = fake_llm(happy_responses(
        coder=["print(1/0)", insecure, SQUARE_CODE],
        debugger=["print(1/0)", "print(2/0)", insecure],
        complexity="9",
        reflection=BAD_REFLECTION,
    ))
    steps = [name for name, _, _ in main.stream_agent("Square a number")]
    assert steps[-1] == "explainer"
    assert steps.count("debugger") == 3
    assert steps.count("coder") == 5  # 1 + security 1 + complexity 1 + reflection 2
    assert len(steps) > 50
    assert len(steps) < config.RECURSION_LIMIT
    assert llm.calls.count("reviewer") == 1
