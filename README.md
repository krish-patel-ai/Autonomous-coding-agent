# Autonomous Coding Agent

**A LangGraph agent that turns a plain-English request into a working Python function, and refuses to hand it back until it has parsed, run, tested and reviewed it.**

[![CI](https://github.com/krish-patel-ai/Autonomous-coding-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/krish-patel-ai/Autonomous-coding-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1C3C3C)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/Krishp1/Autonomous-Coding-Agent) (the Space sleeps when idle and takes a minute to wake)

## Why this exists

A single LLM call writes code that *looks* right. This project asks what it takes to make generated code *checked*: cheap static checks first, real execution second, then tests the model did not get to see while writing, with a bounded number of chances to fix each kind of failure.

## Pipeline

```mermaid
flowchart TD
    P[Planner] --> C[Coder]
    C --> AST{AST validator<br/>syntax + imports resolvable}
    AST -- fail --> DBG[Debugger]
    DBG --> AST
    AST -- pass --> TG[Test generator]
    TG --> T{Tester<br/>run code + generated tests}
    T -- fail, retries left --> DBG
    T -- pass or out of retries --> H[Hypothesis property tests<br/>informational]
    H --> B{Benchmark<br/>1,000 calls under 5 s}
    B -- too slow --> DBG
    B -- ok --> SEC{Security scan}
    SEC -- issues, retries left --> C
    SEC -- ok --> CX{Complexity judge<br/>length, nesting, LLM score}
    CX -- too complex, retries left --> C
    CX -- ok --> R{Self-reflection<br/>confidence 1 to 10}
    R -- low confidence, retries left --> C
    R -- ok --> RV[Reviewer<br/>polish is re-checked, else tested code is kept] --> EX[Explainer] --> OUT[Final code + explanation]
```

Every box that executes code (tester, Hypothesis, benchmark, reviewer check) goes through [`sandbox.py`](#sandboxed-execution): a locked-down Docker container when available, an isolated and resource-limited subprocess otherwise.

| Stage | What it actually does |
|---|---|
| AST validator | `ast.parse`, then checks every import against what the sandbox can provide (standard library plus `hypothesis`), so hallucinated packages and host-only packages like `langchain` are caught before anything runs. Relative imports are rejected. Missing return hints are a warning, not a failure. |
| Tester | Runs the code, then the generated tests, in the sandbox with timeouts. A run that exits 0 but prints nothing counts as a failure. Generated-test failures are reported but don't block, because the model wrote those tests too. |
| Hypothesis | The model writes two property-based tests; they run in the sandbox and failures are reported but never block the pipeline. |
| Benchmark | Times 1,000 calls of the first top-level function with `timeit` in the sandbox and sends code back to the debugger if the total exceeds 5 seconds. Skipped when none of the probe inputs fits the signature. |
| Security | Pattern scan for `eval`, `exec`, `os.system`, `__import__`, `pickle.loads` and hard-coded credentials. |
| Complexity | Rejects code over 60 lines or deeply nested, plus an LLM simplicity score. |
| Reviewer | Polishes the code and writes the explanation. The polished version must parse, keep every public function and, if the original passed, still run in the sandbox; otherwise the tested version ships. |
| Memory | Debugger fixes are stored in ChromaDB keyed by a deterministic hash of the error, and similar past fixes are retrieved for new errors. Set `MEMORY_DIR` to persist them across restarts. |

## Engineering decisions

- **Separate retry budgets per stage.** One shared counter let the security check use up the debugger's attempts and stop the run early. Debugger, security, complexity and reflection each have their own counter, and reflection got its own after the loop between coder and reflection could hit LangGraph's recursion limit.
- **Static checks before execution.** Parsing and import resolution cost milliseconds; a subprocess run costs seconds and a retry.
- **`hashlib` IDs instead of `hash()`.** Python's built-in `hash()` is randomized per process, so the same error produced a different memory ID every run.
- **Tested code is promoted.** Whichever version passed the tester becomes the canonical `code`, so later stages never fall back to an untested draft. The reviewer's rewrite comes after every test, so it is re-checked before it can replace that code.
- **Generated code never sees the host environment.** Both sandbox backends pass only `PATH`/`LANG`-style variables, so `GROQ_API_KEY` and cloud credentials are not readable by the code being tested (before the sandbox, they were).
- **No clients at import time.** The Groq client and ChromaDB are created on first use and the API key is checked when the CLI, API or UI starts work, so every module imports cleanly and the whole graph runs in tests against a scripted fake model.
- **Recursion limit sized from the worst case.** The longest legal path (three debugger round trips plus every rewrite budget) is about 60 steps; the old limit of 50 could raise `GraphRecursionError`. It is now 100, and a test walks that path.

## Quick start

**Requirements:** Python 3.11 and a [Groq API key](https://console.groq.com). Docker is optional (for the container sandbox).

```bash
git clone https://github.com/krish-patel-ai/Autonomous-coding-agent.git
cd Autonomous-coding-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then set GROQ_API_KEY in .env

# optional: build the sandbox image so generated code runs in a container
docker build -t coding-agent-sandbox:latest sandbox/

python main.py                    # runs two sample tasks in the terminal
python main.py "Write a function to reverse words in a sentence"
streamlit run app.py              # web UI at http://localhost:8501
uvicorn api:app --port 8000       # REST API, docs at http://localhost:8000/docs
```

## Sandboxed execution

Model-written code is untrusted, so nothing it produces runs directly on the host. `sandbox.run_python(code, timeout)` returns a `SandboxResult(returncode, stdout, stderr, timed_out, backend, duration_ms)` and is the only way the tester, Hypothesis runner, benchmark and reviewer check execute code. The backend is chosen with `SANDBOX_BACKEND`:

| Backend | What it does |
|---|---|
| `docker` | A throwaway container from the image built from [`sandbox/Dockerfile`](sandbox/Dockerfile) (`python:3.11-slim` + `hypothesis`, non-root): `--network none`, `--read-only` with a 64 MB `tmpfs` at `/tmp`, `--memory 256m --memory-swap 256m`, `--cpus 1`, `--pids-limit 64`, `--cap-drop ALL`, `--security-opt no-new-privileges`, uid 10001. Code goes in on stdin, no host environment is forwarded, and at the wall-clock timeout the container is `docker kill`ed and removed (`--rm`). |
| `local` | A subprocess of the same interpreter in isolated mode (`-I`), in a fresh temporary directory that is deleted afterwards, with a minimal environment (`PATH`, `LANG`, `HOME`=the temp dir). POSIX rlimits cap CPU seconds, address space (1 GB), file size (16 MB) and core dumps. It runs in its own process group, and the whole group is killed at the timeout. |
| `auto` (default) | `docker` if the daemon answers and the image exists, otherwise `local` with a logged warning. |

The backend that actually ran is recorded in the state as `sandbox_backend` and shown in the CLI output, the API response and the UI. Asking for `docker` explicitly when it is unavailable is an error rather than a silent fallback.

The Docker restrictions are tested for real in `tests/test_sandbox_docker.py`: no network route, read-only filesystem except `/tmp`, non-root uid, a 512 MB allocation is OOM-killed, a fork loop stops at the pids limit, and an infinite loop is killed at the timeout with no container left behind. These tests skip when Docker or the image is missing; the `sandbox` CI job builds the image and runs them with `pytest -m docker`.

Limits can be tuned with `SANDBOX_MEMORY_MB`, `SANDBOX_LOCAL_MEMORY_MB`, `SANDBOX_FILE_SIZE_MB` and `SANDBOX_CPU_SECONDS`; `SANDBOX_IMAGE` picks another image.

## REST API

`api.py` is a FastAPI service around the same graph.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `{"status": "ok", "llm_configured": bool, "sandbox_backend": ...}`: the backend `/solve` would use (`docker`, `local`, or why it is unavailable) |
| `POST` | `/solve` | Body `{"task": "..."}` (5 to 2,000 characters). Runs the full pipeline. |

```bash
curl -s localhost:8000/solve -H 'content-type: application/json' \
  -d '{"task": "Write a Python function to check if a string is a palindrome"}'
```

The response holds `final_code`, `explanation`, `test_result`, `hypothesis_result`, `benchmark_ms`, `is_secure`, `is_simple`, `confidence_score`, `retries` and `sandbox_backend`. Without `GROQ_API_KEY`, `/health` still answers and `/solve` returns `503` with setup instructions. The endpoint is synchronous, so FastAPI runs each pipeline in a worker thread.

## Docker Compose

```bash
cp .env.example .env    # set GROQ_API_KEY
docker compose up --build
# UI  -> http://localhost:8501
# API -> http://localhost:8000/docs
```

Both services use one image (non-root, healthchecks), run with all capabilities dropped, `no-new-privileges`, a pids limit and a memory cap, and share a volume for persistent bug-fix memory (`MEMORY_DIR=/data/memory`).

Inside Compose the sandbox backend is `local`. The containers have no Docker socket, so the isolated, rlimited subprocess with a stripped environment is the inner layer and the hardened container is the outer one. Mounting `/var/run/docker.sock` to get the `docker` backend is deliberately not done: it would hand the app, and anything that escaped the sandbox, root on the host. For the stronger backend, run the app directly on a host with Docker and build the sandbox image.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q               # docker tests skip unless the sandbox image exists
pytest -q -m docker     # only the docker-backend tests (needs the image)
```

The suite never calls Groq. `tests/fakes.py` has a scripted fake LLM that recognises which node is calling and returns canned replies, so full graph runs (happy path, debugger loops, exhausted budgets, the worst-case path) execute real generated code in the local sandbox. Covered: every routing branch and retry budget, AST validation, the security scan, complexity heuristics, reflection and reviewer parsing, code-fence stripping, both sandbox backends, the API (graph dependency overridden), the eval scoring, and a Streamlit smoke test with `AppTest` (runs where Streamlit is installed). CI runs lint, the tests, the Docker sandbox tests against a freshly built `sandbox/Dockerfile`, and an app image build.

## Evaluation

`eval/tasks.jsonl` has 12 function-writing tasks (8 easy, 4 medium: FizzBuzz, bracket matching, interval merging, matrix rotation and so on). Each task's text states an exact signature, and each comes with hidden asserts the agent never sees. A test runs every hidden test set against a reference solution (kept only in `tests/test_eval_dataset.py`) and checks that a stub fails each set.

```bash
python -m eval.run                       # all tasks, needs GROQ_API_KEY
python -m eval.run --limit 3             # quick smoke run
python -m eval.run --ids merge_intervals rotate_matrix
```

For each task the agent gets only the text; afterwards the hidden asserts run one by one in the sandbox against its final code (with the `__main__` demo block stripped). The report, written to `eval/results/eval_<timestamp>.json` and `.md`, contains:

- **pass@1**: share of tasks where every hidden assert passes (one attempt per task)
- hidden-assert pass rate, and the pass rate of the agent's own generated tests, to show how far self-written tests can be trusted
- share of runs whose code ran in the tester, security and complexity pass rates
- average debugger retries, average total rewrites, average latency, and a per-task table with failures

No results are included here; run `python -m eval.run` with your key to produce the table.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | (required) | Groq API key, read from the environment or `.env` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Model id |
| `SANDBOX_BACKEND` | `auto` | `auto`, `docker` or `local` |
| `SANDBOX_IMAGE` | `coding-agent-sandbox:latest` | Image for the docker backend |
| `MEMORY_DIR` | (empty) | Directory for persistent ChromaDB memory; empty keeps it in-process |

## Project structure

```text
├── app.py              Streamlit UI (live stage progress, result tabs)
├── api.py              FastAPI service: /health, /solve
├── main.py             Graph wiring, initial state, run/stream helpers, CLI
├── nodes.py            The 13 node functions, lazy LLM client and ChromaDB memory
├── edges.py            Conditional routing between nodes
├── state.py            Shared TypedDict state
├── sandbox.py          Docker and local sandbox backends
├── sandbox/Dockerfile  Image the docker backend runs code in
├── config.py           Env/.env settings, run-time API key check
├── pipeline_view.py    Turns graph events into UI step lines
├── eval/               tasks.jsonl, scoring, `python -m eval.run`
├── tests/              pytest suite with a scripted fake LLM
├── Dockerfile          App/API image
└── docker-compose.yml  ui + api services
```

## Stack

LangGraph · LangChain (Groq, `openai/gpt-oss-120b`) · ChromaDB · Hypothesis · Streamlit · FastAPI · Docker

## Limitations

- **The sandbox narrows what generated code can do; it is not a VM.** The Docker backend shares the host kernel, so a kernel exploit could still escape it; gVisor or a microVM (e.g. Firecracker) would be the next step for hostile multi-tenant use. The local fallback has no network or filesystem isolation beyond its temporary working directory: code runs as the same user and could read files that user can read or open network connections, so treat `local` as a guard against accidents and leaked secrets, not against deliberate attacks. On non-POSIX systems the local rlimits are not applied.
- The security scan is pattern-based and easy to evade; it catches careless code, not malicious code. The sandbox is what limits the damage.
- Generated tests and the reflection score come from the same model that wrote the code, so they are signals, not proof; the eval's hidden tests are the independent check.
- Built for single, self-contained functions rather than multi-file programs.
