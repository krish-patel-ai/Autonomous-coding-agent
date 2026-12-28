# pipeline_view.py — Turns graph events into short, human-readable step lines.
#
# Kept separate from app.py so it can be unit-tested without Streamlit.

from dataclasses import dataclass

# Graph node name -> label shown in the UI, in pipeline order.
STAGES = {
    "planner": "Planner",
    "coder": "Coder",
    "ast_validator": "AST validator",
    "test_generator": "Test generator",
    "tester": "Tester",
    "hypothesis": "Hypothesis",
    "benchmark": "Benchmark",
    "debugger": "Debugger",
    "security": "Security",
    "complexity": "Complexity",
    "reflection": "Self-reflection",
    "reviewer": "Reviewer",
    "explainer": "Explainer",
}

# Stages every successful run passes through (the debugger is optional).
MAIN_PATH = [name for name in STAGES if name != "debugger"]


@dataclass
class Step:
    node: str
    label: str
    status: str  # "pass", "fail", "warn" or "info"
    detail: str
    seconds: float = 0.0


def _first_line(text: str, limit: int = 90) -> str:
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return line if len(line) <= limit else line[: limit - 1] + "…"


def describe_step(node: str, update: dict, state: dict, seconds: float = 0.0) -> Step:
    """Summarise what one node just did."""
    label = STAGES.get(node, node)
    status, detail = "info", ""

    if node == "planner":
        detail = "plan ready"
    elif node == "coder":
        detail = f"{len((update.get('code') or '').splitlines())} lines written"
    elif node == "ast_validator":
        if update.get("ast_valid"):
            status, detail = "pass", "syntax and imports OK"
        else:
            status, detail = "fail", _first_line(update.get("error", ""))
    elif node == "test_generator":
        count = (update.get("generated_tests") or "").count("def test_")
        detail = f"{count} test function{'s' if count != 1 else ''} generated"
    elif node == "tester":
        backend = update.get("sandbox_backend") or state.get("sandbox_backend") or "?"
        if update.get("passed"):
            tests = "generated tests passed" if update.get("generated_tests_passed") else \
                "generated tests failed (informational)"
            status, detail = "pass", f"ran in {backend} sandbox; {tests}"
        else:
            status, detail = "fail", _first_line(update.get("error", "")) or "failed"
    elif node == "hypothesis":
        result = update.get("hypothesis_result", "")
        status = "pass" if result.startswith("✅") else "warn"
        detail = _first_line(result.lstrip("✅⚠️ "))
    elif node == "benchmark":
        ms = update.get("benchmark_ms", 0.0) or 0.0
        if update.get("error"):
            status, detail = "fail", _first_line(update["error"])
        elif ms > 0:
            status, detail = "pass", f"1,000 calls in {ms:.1f} ms"
        else:
            detail = "skipped (no probe input fit the signature)"
    elif node == "debugger":
        status, detail = "warn", f"fix attempt {update.get('retries', state.get('retries', 0))}"
    elif node == "security":
        if update.get("is_secure"):
            status, detail = "pass", "no risky patterns"
        else:
            status, detail = "fail", _first_line(update.get("error", ""))
    elif node == "complexity":
        if update.get("is_simple"):
            status, detail = "pass", "simple enough"
        else:
            status, detail = "fail", _first_line(update.get("error", ""))
    elif node == "reflection":
        score = update.get("confidence_score", 0)
        if update.get("reflection_ok"):
            status, detail = "pass", f"approved, confidence {score}/10"
        else:
            status, detail = "fail", f"not approved ({score}/10)"
    elif node == "reviewer":
        review = update.get("review", "")
        if review.startswith("Kept tested code"):
            status, detail = "warn", _first_line(review)
        else:
            status, detail = "pass", "code polished and explained"
    elif node == "explainer":
        status, detail = "pass", "done"

    return Step(node=node, label=label, status=status, detail=detail, seconds=round(seconds, 1))


def progress_fraction(seen: set[str]) -> float:
    """Share of the main path reached so far (loops don't move it backwards)."""
    reached = [i for i, name in enumerate(MAIN_PATH) if name in seen]
    return (max(reached) + 1) / len(MAIN_PATH) if reached else 0.0


def verdict(state: dict) -> tuple[str, str]:
    """Overall outcome for the result banner: (level, message)."""
    if not (state.get("final_code") or state.get("code")):
        return "error", "No code produced: the AST validator ran out of retries."
    if not state.get("final_code"):
        return "error", "The run ended before review; showing the last draft."
    if not state.get("passed"):
        return "warning", "Code never ran cleanly in the sandbox; review it carefully."
    flags = [name for key, name in (("is_secure", "security"), ("is_simple", "complexity"),
                                     ("reflection_ok", "self-reflection")) if not state.get(key)]
    if flags:
        return "warning", f"Shipped after using up retries; still flagged by: {', '.join(flags)}."
    return "success", "All checks passed."
