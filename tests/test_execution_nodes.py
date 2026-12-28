"""Tester, Hypothesis and benchmark nodes, running real code in the local sandbox."""

import pytest

import nodes
import sandbox
from tests.conftest import make_state
from tests.fakes import SQUARE_CODE, SQUARE_HYPOTHESIS, SQUARE_TESTS


def test_tester_passes_and_promotes_fixed_code():
    out = nodes.tester(make_state(code="print('old')", fixed_code=SQUARE_CODE,
                                  generated_tests=SQUARE_TESTS))
    assert out["passed"] is True
    assert out["code"] == SQUARE_CODE and out["fixed_code"] == ""
    assert out["generated_tests_passed"] is True
    assert "16" in out["test_result"] and "All generated tests passed" in out["test_result"]
    assert out["sandbox_backend"] == "local"


def test_tester_reports_runtime_error():
    out = nodes.tester(make_state(code="print(1/0)"))
    assert out["passed"] is False
    assert "ZeroDivisionError" in out["error"]


def test_tester_requires_output():
    out = nodes.tester(make_state(code="x = 1"))
    assert out["passed"] is False
    assert "no output" in out["error"]


def test_tester_times_out(monkeypatch):
    monkeypatch.setattr(nodes, "TEST_TIMEOUT", 1)
    out = nodes.tester(make_state(code="while True:\n    pass"))
    assert out["passed"] is False
    assert out["error"].startswith("Timed out after 1 seconds")


def test_failing_generated_tests_are_reported_not_blocking():
    out = nodes.tester(make_state(code=SQUARE_CODE, generated_tests="assert 1 == 2"))
    assert out["passed"] is True
    assert out["generated_tests_passed"] is False
    assert "Some tests failed" in out["test_result"]


def test_tester_does_not_hide_sandbox_misconfiguration(monkeypatch):
    monkeypatch.setenv("SANDBOX_BACKEND", "docker")
    monkeypatch.setenv("SANDBOX_IMAGE", "image-that-does-not-exist:never")
    with pytest.raises(sandbox.SandboxUnavailableError):
        nodes.tester(make_state(code=SQUARE_CODE))


def test_generated_code_cannot_see_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    out = nodes.tester(make_state(code="import os\nprint(os.environ.get('GROQ_API_KEY'))"))
    assert out["passed"] is True
    assert "gsk_secret_value" not in out["test_result"]
    assert out["test_result"].startswith("None")


def test_hypothesis_passes(fake_llm):
    fake_llm({"hypothesis": SQUARE_HYPOTHESIS})
    out = nodes.hypothesis_tester(make_state(code=SQUARE_CODE))
    assert out["hypothesis_result"].startswith("✅")


def test_hypothesis_reports_edge_case(fake_llm):
    fake_llm({"hypothesis": SQUARE_HYPOTHESIS.replace(">= 0", "> 0")})
    out = nodes.hypothesis_tester(make_state(code=SQUARE_CODE))
    assert out["hypothesis_result"].startswith("⚠️ Edge case found")


def test_hypothesis_llm_error_is_not_fatal(fake_llm):
    fake_llm({"hypothesis": RuntimeError("rate limited")})
    out = nodes.hypothesis_tester(make_state(code=SQUARE_CODE))
    assert "rate limited" in out["hypothesis_result"]


def test_benchmark_times_first_public_function():
    out = nodes.performance_benchmarker(make_state(code=SQUARE_CODE))
    assert out["benchmark_ms"] > 0
    assert "error" not in out


def test_benchmark_skips_without_function():
    assert nodes.performance_benchmarker(make_state(code="print(1)")) == {"benchmark_ms": 0.0}


def test_benchmark_flags_slow_code(monkeypatch):
    def slow(code, timeout=10, backend=None):
        return sandbox.SandboxResult(0, "BENCHMARK:6000.5ms\n", "", False, "local", 1.0)

    monkeypatch.setattr(sandbox, "run_python", slow)
    out = nodes.performance_benchmarker(make_state(code=SQUARE_CODE))
    assert out["benchmark_ms"] == 6000.5
    assert out["error"].startswith("Too slow")
    assert out["passed"] is False


def test_benchmark_skips_when_probe_inputs_hang(monkeypatch):
    monkeypatch.setattr(nodes, "BENCHMARK_TIMEOUT", 1)
    code = "def spin(n):\n    while True:\n        pass\n"
    assert nodes.performance_benchmarker(make_state(code=code)) == {"benchmark_ms": 0.0}
