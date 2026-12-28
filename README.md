# Autonomous Coding Agent

**A LangGraph agent that turns a plain-English request into a working Python function, and refuses to hand it back until it has parsed, run, tested and reviewed it.**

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
    R -- ok --> RV[Reviewer] --> EX[Explainer] --> OUT[Final code + explanation]
```

| Stage | What it actually does |
|---|---|
| AST validator | `ast.parse`, then `importlib.util.find_spec` on every import to catch hallucinated packages before anything runs. Missing return hints are a warning, not a failure. |
| Tester | Runs the code and the generated tests in separate `python -c` subprocesses with timeouts. A run that exits 0 but prints nothing counts as a failure. |
| Hypothesis | The model writes two property-based tests; failures are reported but never block the pipeline. |
| Benchmark | Times 1,000 calls with `timeit` in a subprocess and sends code back to the debugger if the total exceeds 5 seconds. |
| Security | Pattern scan for `eval`, `exec`, `os.system`, `__import__`, `pickle.loads` and hard-coded credentials. |
| Complexity | Rejects code over 60 lines or deeply nested, plus an LLM simplicity score. |
| Memory | Debugger fixes are stored in ChromaDB keyed by a deterministic hash of the error, and similar past fixes are retrieved for new errors. |

## Engineering decisions

- **Separate retry budgets per stage.** One shared counter let the security check use up the debugger's attempts and stop the run early. Debugger, security, complexity and reflection each have their own counter, and reflection got its own after the loop between coder and reflection could hit LangGraph's recursion limit.
- **Static checks before execution.** Parsing and import resolution cost milliseconds; a subprocess run costs seconds and a retry.
- **`hashlib` IDs instead of `hash()`.** Python's built-in `hash()` is randomized per process, so the same error produced a different memory ID every run.
- **Tested code is promoted.** Whichever version passed the tester becomes the canonical `code`, so later stages never fall back to an untested draft.

## Quick start

**Requirements:** Python 3.11 and a [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/krish-patel-ai/Autonomous-coding-agent.git
cd Autonomous-coding-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env

python main.py           # runs two sample tasks in the terminal
streamlit run app.py     # web UI at http://localhost:8501
```

## Project structure

```text
├── app.py        Streamlit UI
├── main.py       Graph wiring, initial state, CLI entry point
├── state.py      Shared TypedDict state
├── nodes.py      The 13 node functions, LLM client, ChromaDB memory
└── edges.py      Conditional routing between nodes
```

## Stack

LangGraph · LangChain (Groq, `openai/gpt-oss-120b`) · ChromaDB · Hypothesis · Streamlit

## Limitations

- **Generated code runs on the host.** Subprocesses with timeouts limit runaway code but are not a security sandbox. A container or a restricted runner is the next step before exposing this publicly.
- The security scan is pattern-based and easy to evade; it catches careless code, not malicious code.
- Bug-fix memory uses an in-memory ChromaDB client, so it lasts for the life of the process, not across restarts.
- Built for single, self-contained functions rather than multi-file programs.
