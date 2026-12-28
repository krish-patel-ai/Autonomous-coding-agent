
# main.py — Graph builder for Autonomous Python Coding Agent

import argparse
import sys
from collections.abc import Iterator

from langgraph.graph import END, StateGraph

import config  # loads .env; the API key is checked at run time, not here
from edges import (
    route_after_ast,
    route_after_benchmark,
    route_after_complexity,
    route_after_hypothesis,
    route_after_reflection,
    route_after_security,
    route_after_test,
)
from nodes import (
    ast_validator,
    coder,
    complexity_judge,
    debugger,
    explainer,
    hypothesis_tester,
    performance_benchmarker,
    planner,
    reviewer,
    security_auditor,
    self_reflection,
    test_generator,
    tester,
)
from state import State


# ── BUILD GRAPH ───────────────────────────
def build_graph():
    builder = StateGraph(State)

    # Add all 13 nodes
    builder.add_node("planner",        planner)
    builder.add_node("coder",          coder)
    builder.add_node("ast_validator",  ast_validator)
    builder.add_node("test_generator", test_generator)
    builder.add_node("tester",         tester)
    builder.add_node("hypothesis",     hypothesis_tester)
    builder.add_node("benchmark",      performance_benchmarker)
    builder.add_node("debugger",       debugger)
    builder.add_node("security",       security_auditor)
    builder.add_node("complexity",     complexity_judge)
    builder.add_node("reflection",     self_reflection)
    builder.add_node("reviewer",       reviewer)
    builder.add_node("explainer",      explainer)

    # Entry point
    builder.set_entry_point("planner")

    # Fixed edges
    builder.add_edge("planner",        "coder")
    builder.add_edge("coder",          "ast_validator")
    builder.add_edge("test_generator", "tester")
    builder.add_edge("debugger",       "ast_validator")
    builder.add_edge("reviewer",       "explainer")
    builder.add_edge("explainer",      END)

    # Conditional edges
    builder.add_conditional_edges("ast_validator", route_after_ast,
        {"test_generator": "test_generator", "debugger": "debugger", "__end__": END})
    builder.add_conditional_edges("tester", route_after_test,
        {"hypothesis": "hypothesis", "debugger": "debugger"})
    builder.add_conditional_edges("hypothesis", route_after_hypothesis,
        {"benchmark": "benchmark"})
    builder.add_conditional_edges("benchmark", route_after_benchmark,
        {"security": "security", "debugger": "debugger"})
    builder.add_conditional_edges("security", route_after_security,
        {"complexity": "complexity", "coder": "coder"})
    builder.add_conditional_edges("complexity", route_after_complexity,
        {"reflection": "reflection", "coder": "coder"})
    builder.add_conditional_edges("reflection", route_after_reflection,
        {"reviewer": "reviewer", "coder": "coder"})

    return builder.compile()

# ── COMPILED GRAPH ────────────────────────
# Building the graph creates no LLM or database client (nodes do that on
# first use), so this is safe to import without an API key.
graph = build_graph()

# ── INITIAL STATE ─────────────────────────
def get_initial_state(task: str) -> dict:
    return {
        "task":               task,
        "plan":               "",
        "code":               "",
        "test_result":        "",
        "error":              "",
        "fixed_code":         "",
        "explanation":        "",
        "review":             "",
        "final_code":         "",
        "retries":            0,
        "security_retries":   0,
        "complexity_retries": 0,
        "reflection_retries": 0,
        "passed":             False,
        "is_secure":          False,
        "is_simple":          False,
        "ast_valid":          False,
        "generated_tests":    "",
        "hypothesis_result":  "",
        "benchmark_ms":       0.0,
        "reflection_ok":      False,
        "reflection_notes":   "",
        "confidence_score":   0,
        "generated_tests_passed": False,
        "sandbox_backend":    "",
    }


def run_config() -> dict:
    return {"recursion_limit": config.RECURSION_LIMIT}


def run_agent(task: str, compiled=None) -> dict:
    """Run the whole pipeline on one task and return the final state."""
    return (compiled or graph).invoke(get_initial_state(task), run_config())


def stream_agent(task: str, compiled=None) -> Iterator[tuple[str, dict, dict]]:
    """Run the pipeline, yielding (node_name, node_update, state_so_far) per step.

    Every state key is a plain overwrite channel, so merging each node's
    update into a dict reproduces the state the graph itself holds.
    """
    state = get_initial_state(task)
    for event in (compiled or graph).stream(state, run_config(), stream_mode="updates"):
        for node_name, update in event.items():
            update = update or {}
            state.update(update)
            yield node_name, update, dict(state)

# ── RUN ───────────────────────────────────
SAMPLE_TASKS = [
    "Write a Python function to find all prime numbers up to n",
    "Write a Python function to check if a string is a palindrome",
]


def print_result(result: dict) -> None:
    print(f"\n{'='*60}")
    print(f"💻 Final Code:\n{result['final_code'] or result['code']}")
    print(f"\n📖 Explanation:\n{result['explanation']}")
    bms  = result['benchmark_ms']
    conf = result['confidence_score']
    print(f"\n🧪 Tests:      {result['test_result'][:100]}")
    print(f"🎲 Hypothesis: {result['hypothesis_result']}")
    print(f"⚡ Speed:      {bms:.1f}ms" if bms > 0 else "⚡ Speed:      Skipped")
    print(f"🪞 Confidence: {conf}/10" if conf > 0 else "🪞 Confidence: not scored")
    print(f"🔒 Secure:     {result['is_secure']}")
    print(f"📊 Simple:     {result['is_simple']}")
    print(f"🔄 Retries:    {result['retries']}")
    print(f"📦 Sandbox:    {result.get('sandbox_backend') or 'not run'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Autonomous Python coding agent")
    parser.add_argument("tasks", nargs="*", help="Task(s) to solve; defaults to two samples")
    args = parser.parse_args(argv)

    try:
        config.require_groq_key()
    except config.MissingAPIKeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    for task in args.tasks or SAMPLE_TASKS:
        print(f"\n{'='*60}")
        print(f"📋 Task: {task}")
        print("="*60)
        print_result(run_agent(task))
    return 0


if __name__ == "__main__":
    sys.exit(main())
