from pipeline_view import MAIN_PATH, STAGES, describe_step, progress_fraction, verdict


def test_every_graph_node_has_a_label():
    import main
    graph_nodes = set(main.build_graph().nodes) - {"__start__"}
    assert graph_nodes == set(STAGES)


def test_describe_tester_pass_and_fail():
    ok = describe_step("tester", {"passed": True, "generated_tests_passed": True,
                                  "sandbox_backend": "docker"}, {}, 1.234)
    assert (ok.status, ok.seconds) == ("pass", 1.2)
    assert "docker sandbox" in ok.detail and "generated tests passed" in ok.detail
    bad = describe_step("tester", {"passed": False, "error": "Traceback\nZeroDivisionError"}, {})
    assert bad.status == "fail" and bad.detail == "Traceback"


def test_describe_other_nodes():
    assert describe_step("ast_validator", {"ast_valid": False, "error": "SyntaxError at line 2"},
                         {}).detail == "SyntaxError at line 2"
    assert describe_step("benchmark", {"benchmark_ms": 2.5}, {}).detail == "1,000 calls in 2.5 ms"
    assert describe_step("benchmark", {"benchmark_ms": 0.0}, {}).status == "info"
    assert describe_step("reflection", {"reflection_ok": False, "confidence_score": 4}, {}).status == "fail"
    assert describe_step("debugger", {"retries": 2}, {}).detail == "fix attempt 2"
    assert describe_step("hypothesis", {"hypothesis_result": "⚠️ Edge case found: x"}, {}).status == "warn"
    assert describe_step("test_generator", {"generated_tests": "def test_a(): pass"}, {}).detail \
        == "1 test function generated"


def test_reviewer_fallback_is_a_warning():
    step = describe_step("reviewer", {"review": "Kept tested code: polished version failed to run"}, {})
    assert step.status == "warn" and "failed to run" in step.detail
    assert describe_step("reviewer", {"review": "Polished and explained"}, {}).status == "pass"


def test_long_details_are_truncated():
    step = describe_step("security", {"is_secure": False, "error": "x" * 500}, {})
    assert len(step.detail) == 90 and step.detail.endswith("…")


def test_progress_never_moves_backwards():
    assert progress_fraction(set()) == 0.0
    assert progress_fraction({"planner", "coder", "security", "debugger"}) == \
        (MAIN_PATH.index("security") + 1) / len(MAIN_PATH)
    assert progress_fraction(set(MAIN_PATH)) == 1.0


def test_verdict_levels():
    assert verdict({})[0] == "error"
    assert verdict({"code": "x"})[0] == "error"
    base = {"final_code": "x", "passed": True, "is_secure": True, "is_simple": True, "reflection_ok": True}
    assert verdict(base) == ("success", "All checks passed.")
    assert verdict({**base, "passed": False})[0] == "warning"
    level, message = verdict({**base, "is_secure": False})
    assert level == "warning" and "security" in message
