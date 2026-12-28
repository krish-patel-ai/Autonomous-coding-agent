"""Scoring for the agent eval: hidden tests, per-task records, aggregate metrics.

Everything here is pure or sandboxed, so it is unit-tested without an LLM.
"""

from __future__ import annotations

import ast
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import sandbox

REQUIRED_FIELDS = ("id", "difficulty", "entry_point", "task", "tests")
RESULT_MARKER = "__HIDDEN_RESULTS__"
HIDDEN_TEST_TIMEOUT = 30


def load_tasks(path: str | Path) -> list[dict]:
    """Read tasks.jsonl, checking each line has what the eval needs."""
    tasks, seen = [], set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        task = json.loads(line)
        missing = [k for k in REQUIRED_FIELDS if not task.get(k)]
        if missing:
            raise ValueError(f"{path}:{lineno}: missing {', '.join(missing)}")
        if task["id"] in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {task['id']!r}")
        if f"def {task['entry_point']}(" not in task["task"]:
            raise ValueError(f"{path}:{lineno}: task text must state the signature of {task['entry_point']}")
        seen.add(task["id"])
        tasks.append(task)
    return tasks


def strip_main_block(code: str) -> str:
    """Remove top-level `if __name__ == "__main__":` blocks (the demo calls)."""
    tree = ast.parse(code)

    def is_main_guard(node: ast.stmt) -> bool:
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            return False
        parts = [node.test.left, *node.test.comparators]
        names = {p.id for p in parts if isinstance(p, ast.Name)}
        consts = {p.value for p in parts if isinstance(p, ast.Constant)}
        return names == {"__name__"} and consts == {"__main__"}

    tree.body = [n for n in tree.body if not is_main_guard(n)]
    return ast.unparse(tree)


def build_hidden_test_script(code: str, tests: list[str]) -> str:
    """Solution code followed by a harness that runs each assert separately."""
    return (
        strip_main_block(code)
        + "\n\n"
        + "import json as __eval_json\n"
        + f"__eval_tests = {tests!r}\n"
        + "__eval_results = []\n"
        + "for __eval_src in __eval_tests:\n"
        + "    try:\n"
        + "        exec(__eval_src, dict(globals()))\n"
        + "        __eval_results.append(None)\n"
        + "    except BaseException as __eval_exc:\n"
        + "        __eval_results.append(f'{type(__eval_exc).__name__}: {__eval_exc}'[:300])\n"
        + f"print({RESULT_MARKER!r} + __eval_json.dumps(__eval_results))\n"
    )


@dataclass
class HiddenTestResult:
    passed: int
    total: int
    failures: list[str] = field(default_factory=list)
    error: str = ""
    backend: str = ""

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed == self.total


def run_hidden_tests(code: str, tests: list[str], timeout: float = HIDDEN_TEST_TIMEOUT) -> HiddenTestResult:
    """Execute the hidden asserts against `code` in the sandbox."""
    total = len(tests)
    if not code.strip():
        return HiddenTestResult(0, total, error="no code produced")
    try:
        script = build_hidden_test_script(code, tests)
    except SyntaxError as exc:
        return HiddenTestResult(0, total, error=f"SyntaxError: {exc.msg} (line {exc.lineno})")

    run = sandbox.run_python(script, timeout=timeout)
    if run.timed_out:
        return HiddenTestResult(0, total, error=f"timed out after {timeout:g}s", backend=run.backend)
    for line in reversed(run.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            outcomes = json.loads(line[len(RESULT_MARKER):])
            failures = [f"{src} -> {err}" for src, err in zip(tests, outcomes, strict=True) if err]
            return HiddenTestResult(total - len(failures), total, failures, backend=run.backend)
    return HiddenTestResult(0, total, error=(run.stderr or "no result line")[-500:], backend=run.backend)


def score_task(task: dict, state: dict | None, latency_s: float,
               hidden: HiddenTestResult, agent_error: str = "") -> dict:
    """One row of the results table."""
    state = state or {}
    return {
        "id": task["id"],
        "difficulty": task["difficulty"],
        "hidden_passed": hidden.passed,
        "hidden_total": hidden.total,
        "hidden_all_passed": hidden.all_passed,
        "hidden_failures": hidden.failures,
        "hidden_error": hidden.error,
        "ran_ok": bool(state.get("passed", False)),
        "generated_tests_passed": bool(state.get("generated_tests_passed", False)),
        "retries": int(state.get("retries", 0)),
        "total_rewrites": int(state.get("retries", 0)) + int(state.get("security_retries", 0))
        + int(state.get("complexity_retries", 0)) + int(state.get("reflection_retries", 0)),
        "is_secure": bool(state.get("is_secure", False)),
        "is_simple": bool(state.get("is_simple", False)),
        "confidence_score": int(state.get("confidence_score", 0)),
        "benchmark_ms": float(state.get("benchmark_ms", 0.0)),
        "latency_s": round(latency_s, 2),
        "sandbox_backend": state.get("sandbox_backend") or hidden.backend,
        "agent_error": agent_error,
        "final_code": state.get("final_code") or state.get("code", ""),
    }


def _rate(rows: list[dict], key: str) -> float:
    return round(sum(bool(r[key]) for r in rows) / len(rows), 3) if rows else 0.0


def _mean(rows: list[dict], key: str) -> float:
    return round(statistics.fmean(r[key] for r in rows), 2) if rows else 0.0


def aggregate(rows: list[dict]) -> dict:
    """Headline metrics over all scored tasks."""
    hidden_total = sum(r["hidden_total"] for r in rows)
    return {
        "tasks": len(rows),
        "pass_at_1": _rate(rows, "hidden_all_passed"),
        "hidden_assert_pass_rate": round(sum(r["hidden_passed"] for r in rows) / hidden_total, 3)
        if hidden_total else 0.0,
        "generated_tests_pass_rate": _rate(rows, "generated_tests_passed"),
        "ran_ok_rate": _rate(rows, "ran_ok"),
        "security_pass_rate": _rate(rows, "is_secure"),
        "complexity_pass_rate": _rate(rows, "is_simple"),
        "avg_retries": _mean(rows, "retries"),
        "avg_total_rewrites": _mean(rows, "total_rewrites"),
        "avg_latency_s": _mean(rows, "latency_s"),
        "agent_errors": sum(bool(r["agent_error"]) for r in rows),
        "by_difficulty": {
            level: _rate([r for r in rows if r["difficulty"] == level], "hidden_all_passed")
            for level in sorted({r["difficulty"] for r in rows})
        },
        "sandbox_backends": sorted({r["sandbox_backend"] for r in rows if r["sandbox_backend"]}),
    }


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown(summary: dict, rows: list[dict], meta: dict) -> str:
    yes = {True: "yes", False: "no"}
    lines = [
        "# Eval results",
        "",
        f"- Run: {meta.get('timestamp', '')}",
        f"- Model: `{meta.get('model', '')}`",
        f"- Sandbox: {', '.join(summary['sandbox_backends']) or 'n/a'}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Tasks | {summary['tasks']} |",
        f"| pass@1 (all hidden tests pass) | {_pct(summary['pass_at_1'])} |",
        f"| Hidden asserts passed | {_pct(summary['hidden_assert_pass_rate'])} |",
        f"| Generated tests passed | {_pct(summary['generated_tests_pass_rate'])} |",
        f"| Code ran in tester | {_pct(summary['ran_ok_rate'])} |",
        f"| Security check passed | {_pct(summary['security_pass_rate'])} |",
        f"| Complexity check passed | {_pct(summary['complexity_pass_rate'])} |",
        f"| Avg debugger retries | {summary['avg_retries']} |",
        f"| Avg total rewrites | {summary['avg_total_rewrites']} |",
        f"| Avg latency (s) | {summary['avg_latency_s']} |",
        f"| Agent errors | {summary['agent_errors']} |",
    ]
    for level, rate in summary["by_difficulty"].items():
        lines.append(f"| pass@1 ({level}) | {_pct(rate)} |")
    lines += [
        "",
        "| Task | Difficulty | Hidden | Generated tests | Retries | Secure | Simple | Latency (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        hidden = f"{r['hidden_passed']}/{r['hidden_total']}" + (" ✓" if r["hidden_all_passed"] else "")
        lines.append(
            f"| {r['id']} | {r['difficulty']} | {hidden} | {yes[r['generated_tests_passed']]} | "
            f"{r['retries']} | {yes[r['is_secure']]} | {yes[r['is_simple']]} | {r['latency_s']} |"
        )
    failed = [r for r in rows if not r["hidden_all_passed"]]
    if failed:
        lines += ["", "## Failures", ""]
        for r in failed:
            detail = r["agent_error"] or r["hidden_error"] or "; ".join(r["hidden_failures"][:3])
            lines.append(f"- **{r['id']}**: {detail}")
    return "\n".join(lines) + "\n"


def to_json(summary: dict, rows: list[dict], meta: dict) -> str:
    return json.dumps({"meta": meta, "summary": summary, "tasks": rows}, indent=2, ensure_ascii=False)

