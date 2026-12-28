"""Eval scoring and the eval CLI with a fake agent (no LLM)."""

import json

import pytest

from eval import run as eval_run
from eval.scoring import (
    HiddenTestResult,
    aggregate,
    build_hidden_test_script,
    load_tasks,
    render_markdown,
    run_hidden_tests,
    score_task,
    strip_main_block,
)

DOUBLE = "def double(x: int) -> int:\n    return x * 2\n\nif __name__ == '__main__':\n    print(double(2))\n"
TESTS = ["assert double(2) == 4", "assert double(-1) == -2", "assert double(0) == 1"]


def test_strip_main_block_removes_only_the_guard():
    stripped = strip_main_block(DOUBLE + "\nVALUE = 3\n")
    assert "__main__" not in stripped and "VALUE = 3" in stripped and "def double" in stripped


def test_strip_main_block_handles_reversed_comparison():
    assert "print" not in strip_main_block("if '__main__' == __name__:\n    print(1)\n")


def test_hidden_tests_count_each_assert():
    result = run_hidden_tests(DOUBLE, TESTS)
    assert (result.passed, result.total, result.all_passed) == (2, 3, False)
    assert result.failures == ["assert double(0) == 1 -> AssertionError: "]
    assert result.backend == "local"


def test_hidden_tests_are_independent():
    tests = ["double = None", "assert double(2) == 4"]
    assert run_hidden_tests(DOUBLE, tests).passed == 2


def test_hidden_tests_on_crashing_or_empty_code():
    crash = run_hidden_tests("raise SystemExit(3)", TESTS)
    assert crash.passed == 0 and crash.total == 3
    assert run_hidden_tests("", TESTS).error == "no code produced"
    assert run_hidden_tests("def (:", TESTS).error.startswith("SyntaxError")


def test_hidden_tests_timeout():
    result = run_hidden_tests("while True:\n    pass", TESTS, timeout=1)
    assert result.error.startswith("timed out") and result.passed == 0


def test_demo_block_does_not_run_during_hidden_tests():
    code = "def f():\n    return 1\n\nif __name__ == '__main__':\n    raise SystemExit('demo ran')\n"
    assert run_hidden_tests(code, ["assert f() == 1"]).all_passed


def test_build_script_contains_tests_verbatim():
    script = build_hidden_test_script("x = 1", ["assert x == 1"])
    assert "'assert x == 1'" in script


def _row(task_id, difficulty, hidden, **state):
    task = {"id": task_id, "difficulty": difficulty}
    return score_task(task, state, 2.0, hidden)


def test_score_and_aggregate():
    rows = [
        _row("a", "easy", HiddenTestResult(3, 3, backend="local"), passed=True,
             generated_tests_passed=True, retries=1, security_retries=1, is_secure=True,
             is_simple=True, sandbox_backend="docker", final_code="x"),
        _row("b", "easy", HiddenTestResult(1, 3), passed=True, retries=0, is_secure=True),
        _row("c", "medium", HiddenTestResult(0, 4, error="boom")),
    ]
    assert rows[0]["total_rewrites"] == 2
    assert rows[1]["sandbox_backend"] == ""
    summary = aggregate(rows)
    assert summary["tasks"] == 3
    assert summary["pass_at_1"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["hidden_assert_pass_rate"] == pytest.approx(4 / 10)
    assert summary["generated_tests_pass_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["ran_ok_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["security_pass_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert summary["complexity_pass_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["avg_retries"] == pytest.approx(0.33)
    assert summary["avg_latency_s"] == 2.0
    assert summary["by_difficulty"] == {"easy": 0.5, "medium": 0.0}
    assert summary["sandbox_backends"] == ["docker"]


def test_aggregate_empty():
    assert aggregate([])["pass_at_1"] == 0.0


def test_render_markdown_lists_tasks_and_failures():
    rows = [
        _row("a", "easy", HiddenTestResult(3, 3)),
        _row("b", "medium", HiddenTestResult(0, 2, error="boom")),
    ]
    md = render_markdown(aggregate(rows), rows, {"timestamp": "t", "model": "m"})
    assert "| pass@1 (all hidden tests pass) | 50.0% |" in md
    assert "| a | easy | 3/3 ✓ |" in md
    assert "- **b**: boom" in md


def test_load_tasks_validation(tmp_path):
    bad = tmp_path / "t.jsonl"
    bad.write_text(json.dumps({"id": "x", "difficulty": "easy", "entry_point": "f",
                               "task": "no signature here", "tests": ["assert 1"]}) + "\n")
    with pytest.raises(ValueError, match="signature"):
        load_tasks(bad)
    bad.write_text(json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ValueError, match="missing"):
        load_tasks(bad)


def _tasks_file(tmp_path):
    path = tmp_path / "tasks.jsonl"
    tasks = [
        {"id": "double", "difficulty": "easy", "entry_point": "double",
         "task": "Write `def double(x: int) -> int:` returning 2x.", "tests": TESTS[:2]},
        {"id": "boom", "difficulty": "medium", "entry_point": "boom",
         "task": "Write `def boom() -> None:` that does nothing.", "tests": ["assert boom() is None"]},
    ]
    path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    return path


def test_evaluate_with_fake_agent(tmp_path):
    seen = []

    def agent(task_text):
        seen.append(task_text)
        if "boom" in task_text:
            raise RuntimeError("model unavailable")
        return {"final_code": DOUBLE, "passed": True, "generated_tests_passed": True,
                "is_secure": True, "is_simple": True, "retries": 2, "sandbox_backend": "local"}

    summary, rows = eval_run.evaluate(load_tasks(_tasks_file(tmp_path)), agent, log=lambda _: None)
    assert all("assert" not in text for text in seen)  # hidden tests never reach the agent
    assert rows[0]["hidden_all_passed"] and rows[0]["retries"] == 2
    assert rows[1]["agent_error"] == "RuntimeError: model unavailable"
    assert summary["pass_at_1"] == 0.5 and summary["agent_errors"] == 1


def test_cli_writes_json_and_markdown(tmp_path, capsys):
    out = tmp_path / "results"
    agent = lambda text: {"final_code": DOUBLE, "passed": True}  # noqa: E731
    code = eval_run.main(["--tasks", str(_tasks_file(tmp_path)), "--out", str(out), "--ids", "double"],
                         agent=agent)
    assert code == 0
    json_files, md_files = list(out.glob("*.json")), list(out.glob("*.md"))
    assert len(json_files) == 1 and len(md_files) == 1
    data = json.loads(json_files[0].read_text())
    assert data["summary"]["tasks"] == 1 and data["summary"]["pass_at_1"] == 1.0
    assert data["meta"]["sandbox_backend"] == "local"
    assert "Eval results" in capsys.readouterr().out


def test_cli_requires_key_without_injected_agent(tmp_path, capsys):
    assert eval_run.main(["--tasks", str(_tasks_file(tmp_path)), "--out", str(tmp_path)]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_cli_rejects_unknown_ids(tmp_path, capsys):
    agent = lambda text: {}  # noqa: E731
    assert eval_run.main(["--tasks", str(_tasks_file(tmp_path)), "--ids", "nope"], agent=agent) == 2
