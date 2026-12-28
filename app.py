# app.py — Streamlit UI for Autonomous Python Coding Agent
import os
import sys
import time

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config  # noqa: E402  (loads .env)
import sandbox  # noqa: E402
from pipeline_view import STAGES, describe_step, progress_fraction, verdict  # noqa: E402

st.set_page_config(
    page_title="Autonomous Python Coding Agent",
    page_icon="🤖",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1200px; }
    .title-grad {
        background: linear-gradient(90deg, #00cc88, #0088ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem; font-weight: 800; margin-bottom: 0;
    }
    .subtitle { color: #8b93a7; margin-top: .2rem; }
    .step {
        border-left: 3px solid #555; padding: 4px 12px; margin: 3px 0;
        font-size: 0.92rem; background: rgba(128,128,128,0.06); border-radius: 4px;
    }
    .step-pass { border-left-color: #00cc88; }
    .step-fail { border-left-color: #ff4b4b; }
    .step-warn { border-left-color: #ffaa00; }
    .step-info { border-left-color: #4c8dff; }
    .step .t { color: #8b93a7; float: right; font-size: 0.8rem; }
    .pill {
        display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: 0.8rem;
        background: rgba(0,136,255,0.12); color: #4c8dff; margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "Write a Python function to find all prime numbers up to n",
    "Write a Python function to find the second largest number in a list",
    "Write a Python function to check if a string is a palindrome",
    "Write a Python function to flatten a nested list",
    "Write a Python function to merge overlapping intervals",
    "Write a Python function to convert a Roman numeral to an integer",
]
STATUS_ICON = {"pass": "✓", "fail": "✗", "warn": "!", "info": "•"}


# ── STATUS CHECKS ─────────────────────────
@st.cache_data(ttl=60, show_spinner=False)
def sandbox_status() -> tuple[str, str]:
    """(backend, note) — cached so the docker probe doesn't run on every rerun."""
    sandbox.reset_backend_cache()
    try:
        backend = sandbox.resolve_backend()
    except sandbox.SandboxUnavailableError as exc:
        return "unavailable", str(exc)
    if backend == "docker":
        return "docker", f"Throwaway container from `{sandbox.sandbox_image()}`, no network."
    note = "Isolated subprocess, stripped environment, rlimits."
    if sandbox.configured_backend() == "auto":
        note += " Docker image not found, so using the local fallback."
    return "local", note


key_ok = config.groq_key_configured()
backend, backend_note = sandbox_status()


# ── SIDEBAR ───────────────────────────────
with st.sidebar:
    st.markdown("### Status")
    if key_ok:
        st.success(f"Groq key found · `{config.model_name()}`")
    else:
        st.error("GROQ_API_KEY not set")
    if backend == "unavailable":
        st.error(f"Sandbox: {backend_note}")
    else:
        st.info(f"Sandbox: **{backend}**  \n{backend_note}")
    memory = config.memory_dir()
    memory_note = f"persistent at `{memory}`" if memory else "in-process (resets on restart)"
    st.caption(f"Bug-fix memory: {memory_note}")

    st.divider()
    st.markdown("### Pipeline")
    st.markdown("\n".join(f"{i}. {label}" for i, label in enumerate(STAGES.values(), 1)))
    st.caption("Debugger, security, complexity and reflection each have their own retry budget.")
    st.divider()
    st.caption("LangGraph · Groq · ChromaDB · Hypothesis")


# ── HEADER ────────────────────────────────
st.markdown('<p class="title-grad">Autonomous Python Coding Agent</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Plain-English task in. Planned, executed in a sandbox, tested, '
    'audited and reviewed Python out.</p>',
    unsafe_allow_html=True,
)

if not key_ok:
    st.error(
        "**Groq API key missing.** " + config.MISSING_KEY_MESSAGE
        + " Then restart the app. A free key is available at console.groq.com."
    )


# ── INPUT ─────────────────────────────────
def use_example():
    choice = st.session_state.get("example")
    if choice:
        st.session_state["task_input"] = choice


st.selectbox(
    "Start from an example",
    [""] + EXAMPLES,
    key="example",
    on_change=use_example,
    format_func=lambda x: x or "Choose an example task…",
)
task = st.text_area(
    "Task",
    placeholder="e.g. Write a Python function `def is_anagram(a: str, b: str) -> bool:` ...",
    height=110,
    key="task_input",
)
run_btn = st.button(
    "Run agent", type="primary", use_container_width=True,
    disabled=not (task.strip() and key_ok and backend != "unavailable"),
)


# ── RUN ───────────────────────────────────
def render_step(step) -> str:
    return (
        f'<div class="step step-{step.status}">{STATUS_ICON[step.status]} '
        f'<b>{step.label}</b> — {step.detail}<span class="t">{step.seconds:.1f}s</span></div>'
    )


if run_btn and task.strip():
    from main import stream_agent

    st.session_state.pop("run", None)
    steps, seen = [], set()
    progress = st.progress(0.0, text="Starting…")
    started = last = time.monotonic()
    final_state, completed = None, False
    with st.status("Running pipeline…", expanded=True) as status_box:
        try:
            for node, update, state in stream_agent(task.strip()):
                now = time.monotonic()
                step = describe_step(node, update, state, now - last)
                last = now
                steps.append(step)
                seen.add(node)
                st.markdown(render_step(step), unsafe_allow_html=True)
                progress.progress(progress_fraction(seen), text=f"{step.label}: {step.detail}")
                final_state = state
            completed = True
            status_box.update(label=f"Finished in {time.monotonic() - started:.1f}s",
                              state="complete", expanded=False)
        except config.MissingAPIKeyError as exc:
            status_box.update(label="Missing API key", state="error")
            st.error(str(exc))
        except sandbox.SandboxUnavailableError as exc:
            status_box.update(label="Sandbox unavailable", state="error")
            st.error(str(exc))
        except Exception as exc:  # surface model/network errors instead of a stack trace
            status_box.update(label="Agent error", state="error")
            st.error(f"The agent stopped with an error: {type(exc).__name__}: {exc}")
    progress.empty()
    if completed and final_state is not None:
        st.session_state["run"] = {
            "task": task.strip(), "state": final_state, "steps": steps,
            "seconds": round(time.monotonic() - started, 1),
        }


# ── RESULTS ───────────────────────────────
run = st.session_state.get("run")
if run:
    result, steps = run["state"], run["steps"]
    final_code = result.get("final_code") or result.get("code", "")
    level, message = verdict(result)
    getattr(st, level)(message)

    bms = result.get("benchmark_ms", 0.0)
    conf = result.get("confidence_score", 0)
    rewrites = (result.get("retries", 0) + result.get("security_retries", 0)
                + result.get("complexity_retries", 0) + result.get("reflection_retries", 0))
    m = st.columns(5)
    m[0].metric("Total time", f"{run['seconds']}s")
    m[1].metric("Retries", result.get("retries", 0), help=f"{rewrites} rewrites across all budgets")
    m[2].metric("Benchmark", f"{bms:.1f} ms" if bms > 0 else "skipped", help="1,000 calls")
    m[3].metric("Confidence", f"{conf}/10" if conf else "n/a")
    m[4].metric("Sandbox", result.get("sandbox_backend") or "not run")

    tab_code, tab_expl, tab_tests, tab_report = st.tabs(["Code", "Explanation", "Tests", "Pipeline report"])

    with tab_code:
        if final_code:
            st.code(final_code, language="python", line_numbers=True)
            st.download_button("Download solution.py", final_code, file_name="solution.py",
                               mime="text/x-python")
        else:
            st.info("No code was produced.")

    with tab_expl:
        st.markdown(result.get("explanation") or "_No explanation (the run ended before review)._")
        if result.get("plan"):
            with st.expander("Plan"):
                st.markdown(result["plan"])

    with tab_tests:
        st.markdown("**Execution output**")
        st.code(result.get("test_result") or "No output captured.", language="text")
        hyp = result.get("hypothesis_result", "")
        if hyp.startswith("✅"):
            st.success(hyp)
        elif hyp:
            st.warning(hyp)
        if result.get("generated_tests"):
            with st.expander("Generated tests"):
                st.code(result["generated_tests"], language="python")

    with tab_report:
        def yn(ok: bool) -> str:
            return "passed" if ok else "flagged"

        st.markdown(
            f'<span class="pill">sandbox: {result.get("sandbox_backend") or "not run"}</span>'
            f'<span class="pill">model: {config.model_name()}</span>',
            unsafe_allow_html=True,
        )
        st.table({
            "Check": ["Code ran", "Generated tests", "Security", "Complexity", "Self-reflection",
                      "Benchmark (1,000 calls)", "Confidence"],
            "Result": [
                yn(result.get("passed", False)),
                yn(result.get("generated_tests_passed", False)),
                yn(result.get("is_secure", False)),
                yn(result.get("is_simple", False)),
                yn(result.get("reflection_ok", False)),
                f"{bms:.1f} ms" if bms > 0 else "skipped",
                f"{conf}/10" if conf else "n/a",
            ],
            "Retries used": [str(v) for v in (
                result.get("retries", 0), "–", result.get("security_retries", 0),
                result.get("complexity_retries", 0), result.get("reflection_retries", 0), "–", "–",
            )],
        })
        if result.get("review", "").startswith("Kept tested code"):
            st.caption(result["review"])
        if result.get("reflection_notes"):
            st.caption(f"Reflection notes: {result['reflection_notes']}")
        st.markdown("**Step trace**")
        st.markdown("".join(render_step(s) for s in steps), unsafe_allow_html=True)

# ── FOOTER ────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:#666'>Built by Krish Patel · LangGraph + Groq + ChromaDB · "
    "<a href='https://github.com/krish-patel-ai/Autonomous-coding-agent' style='color:#00cc88'>"
    "GitHub</a></center>",
    unsafe_allow_html=True,
)
