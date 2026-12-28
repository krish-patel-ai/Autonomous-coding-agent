"""Run the agent on eval/tasks.jsonl and score it against hidden tests.

    python -m eval.run                      # all tasks
    python -m eval.run --limit 3            # first three
    python -m eval.run --ids fizzbuzz flatten

The agent only ever sees each task's text. The hidden asserts run afterwards,
in the sandbox, against the agent's final code. Needs GROQ_API_KEY.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from eval.scoring import aggregate, load_tasks, render_markdown, run_hidden_tests, score_task, to_json

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "tasks.jsonl"
DEFAULT_OUT = HERE / "results"

Agent = Callable[[str], dict]


def default_agent(task: str) -> dict:
    from main import run_agent
    return run_agent(task)


def evaluate(tasks: list[dict], agent: Agent, hidden_runner=run_hidden_tests,
             log: Callable[[str], None] = print) -> tuple[dict, list[dict]]:
    """Run `agent` on each task (text only) and score the result."""
    rows = []
    for i, task in enumerate(tasks, 1):
        log(f"[{i}/{len(tasks)}] {task['id']} ...")
        start = time.monotonic()
        state, error = None, ""
        try:
            state = agent(task["task"])
        except Exception as exc:  # one failing task must not stop the run
            error = f"{type(exc).__name__}: {exc}"[:500]
        latency = time.monotonic() - start
        code = (state or {}).get("final_code") or (state or {}).get("code", "")
        hidden = hidden_runner(code, task["tests"])
        row = score_task(task, state, latency, hidden, agent_error=error)
        log(f"    hidden {row['hidden_passed']}/{row['hidden_total']}  "
            f"retries {row['retries']}  {row['latency_s']}s")
        rows.append(row)
    return aggregate(rows), rows


def write_results(summary: dict, rows: list[dict], meta: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = meta["timestamp"].replace(":", "").replace("-", "")
    json_path = out_dir / f"eval_{stem}.json"
    md_path = out_dir / f"eval_{stem}.md"
    json_path.write_text(to_json(summary, rows, meta), encoding="utf-8")
    md_path.write_text(render_markdown(summary, rows, meta), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None, agent: Agent | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args(argv)

    import config
    import sandbox

    if agent is None:
        try:
            config.require_groq_key()
        except config.MissingAPIKeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        agent = default_agent

    tasks = load_tasks(args.tasks)
    if args.ids:
        unknown = set(args.ids) - {t["id"] for t in tasks}
        if unknown:
            print(f"Error: unknown task ids: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        tasks = [t for t in tasks if t["id"] in args.ids]
    if args.limit:
        tasks = tasks[:args.limit]

    meta = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": config.model_name(),
        "sandbox_backend": sandbox.resolve_backend(),
        "tasks_file": str(args.tasks),
    }
    summary, rows = evaluate(tasks, agent)
    json_path, md_path = write_results(summary, rows, meta, args.out)
    print(render_markdown(summary, rows, meta))
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
