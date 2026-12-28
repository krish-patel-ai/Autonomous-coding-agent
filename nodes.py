
# nodes.py — All 13 nodes for Autonomous Python Coding Agent

import ast
import hashlib
import logging
import re
import threading

from langchain_core.messages import HumanMessage, SystemMessage

import config
import sandbox
from state import State

log = logging.getLogger(__name__)

# ── LLM ──────────────────────────────────
# Created on first use, not at import, so the graph can be built and tested
# without a key. Tests (and alternative providers) inject one with set_llm().
_llm = None
_llm_lock = threading.Lock()


def get_llm():
    """Return the shared chat model, creating the Groq client on first use."""
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                config.require_groq_key()
                from langchain_groq import ChatGroq
                _llm = ChatGroq(model=config.model_name(), temperature=0)
    return _llm


def set_llm(llm) -> None:
    """Replace the chat model (any object with .invoke(messages) -> .content)."""
    global _llm
    _llm = llm


# ── CHROMADB MEMORY ──────────────────────
# Also lazy. MEMORY_DIR switches to a PersistentClient so fixes survive
# restarts; without it the store lives as long as the process. If chromadb
# is missing or fails to start, memory is simply disabled.
_UNSET = object()
_memory = _UNSET
_memory_lock = threading.Lock()


def get_memory():
    """Return the bug-fix collection, or None if memory is unavailable."""
    global _memory
    if _memory is _UNSET:
        with _memory_lock:
            if _memory is _UNSET:
                try:
                    import chromadb
                    path = config.memory_dir()
                    client = chromadb.PersistentClient(path=path) if path else chromadb.Client()
                    _memory = client.get_or_create_collection("bug_fixes")
                except Exception as exc:  # memory is an optimisation, never fatal
                    log.warning("Bug-fix memory disabled: %s", exc)
                    _memory = None
    return _memory


def set_memory(collection) -> None:
    """Replace the memory store (None disables it)."""
    global _memory
    _memory = collection


# ── HELPERS ──────────────────────────────
_FENCE_BLOCK = re.compile(r"```[ \t]*[\w+-]*[ \t]*\n(.*?)```", re.DOTALL)
_FENCE_LINE = re.compile(r"^[ \t]*```[\w+-]*[ \t]*$", re.MULTILINE)


def strip_code_fences(text: str) -> str:
    """Extract code from an LLM reply that may wrap it in markdown fences.

    If the reply contains fenced blocks, the longest one is returned (models
    sometimes add a short usage block or prose around the real code).
    Otherwise stray fence lines are removed and the rest is kept.
    """
    if not text:
        return ""
    blocks = _FENCE_BLOCK.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    return _FENCE_LINE.sub("", text).strip()


def current_code(state: State) -> str:
    """The latest attempt: the debugger's fix if there is one, else the code."""
    return state["fixed_code"] if state.get("fixed_code") else state["code"]

# ─────────────────────────────────────────
# NODE 1 — PLANNER
# ─────────────────────────────────────────
def planner(state: State):
    print("\n📋 Planner thinking...")
    response = get_llm().invoke([
        SystemMessage(content="You are a coding planner. Break tasks into clear steps."),
        HumanMessage(content=f"""
Break this coding task into clear steps:
Task: {state['task']}
Reply with:
1. What the function should do
2. Input and output format
3. Edge cases to handle
4. Test cases to verify
""")
    ])
    print("Plan ready")
    return {"plan": response.content}

# ─────────────────────────────────────────
# NODE 2 — CODER
# ─────────────────────────────────────────
def coder(state: State):
    print("\n💻 Coder writing code...")

    past_fixes = ""
    memory = get_memory() if state["error"] else None
    if memory is not None:
        try:
            results = memory.query(query_texts=[state["error"]], n_results=2)
            if results["documents"] and results["documents"][0]:
                past_fixes = "\n".join(results["documents"][0])
                print("🧠 Found past fixes in memory!")
        except Exception:
            pass

    response = get_llm().invoke([
        SystemMessage(content="""You are an expert Python developer.
Write clean working Python code WITH type hints on every function.
Return ONLY the code — no explanation, no markdown, no backticks."""),
        HumanMessage(content=f"""
Task: {state['task']}
Plan to follow:
{state['plan']}
Previous error (fix this):
{state['error'] if state['error'] else 'No errors yet — write fresh code'}
Reflection notes:
{state.get('reflection_notes', '') or 'None'}
Past fixes from memory:
{past_fixes if past_fixes else 'No past fixes available'}
Rules:
- Type hints on ALL functions
- Docstring on every function
- Keep it simple and readable
- MUST include demo calls inside: if __name__ == '__main__': that print results
Write complete working Python code only:
""")
    ])

    code = strip_code_fences(response.content)

    print(f"Code written ({len(code.splitlines())} lines)")
    return {"code": code, "error": "", "fixed_code": "", "reflection_notes": ""}

def find_unavailable_imports(tree: ast.AST) -> list[str]:
    """Top-level modules imported by `tree` that the sandbox cannot provide."""
    missing = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            # A relative import has nothing to resolve against in a single file.
            names = ["." * node.level + (node.module or "")] if node.level else [node.module or ""]
        else:
            continue
        for name in names:
            if name.startswith(".") or not sandbox.is_module_available(name):
                missing.add(name.split(".")[0] if not name.startswith(".") else name)
    return sorted(missing)


# ─────────────────────────────────────────
# NODE 3 — AST VALIDATOR
# ─────────────────────────────────────────
def ast_validator(state: State):
    print("\n🌳 AST Validator checking syntax...")
    code = current_code(state)

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        print(f"❌ Syntax error: {e}")
        return {"ast_valid": False, "error": f"SyntaxError at line {e.lineno}: {e.msg}"}

    # Hard-fail on hallucinated imports: catching this here is cheaper than
    # letting it slide through to the Tester, where it would just crash with
    # ModuleNotFoundError anyway and burn a Tester retry instead of an AST one.
    # Imports are checked against what the sandbox offers (standard library
    # plus hypothesis), not against the host, so packages that happen to be
    # installed next to the agent (langchain, chromadb, ...) are rejected too.
    unavailable = find_unavailable_imports(tree)
    if unavailable:
        print(f"❌ Hallucinated/unavailable imports: {unavailable}")
        return {
            "ast_valid": False,
            "error": f"Unknown or unavailable imports: {unavailable}. "
                     f"Rewrite using only the Python standard library."
        }

    # Missing return type hints stay a soft warning, not a hard failure.
    # Escalating this to a blocker would burn one of only 3 AST retries on a
    # style nitpick, and if AST fails 3 times the pipeline ends early with
    # NO code shown to the user at all — far worse than a missing "-> int".
    missing = [n.name for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and not n.returns and n.name != "__init__"]
    if missing:
        print(f"⚠️ Missing return hints: {missing}")

    print("✅ AST passed!")
    return {"ast_valid": True}

# ─────────────────────────────────────────
# NODE 4 — TEST GENERATOR
# ─────────────────────────────────────────
def test_generator(state: State):
    print("\n🧬 Test Generator creating tests...")
    code = current_code(state)

    response = get_llm().invoke([
        SystemMessage(content="""You are a Python testing expert.
Return ONLY runnable Python test code — no markdown, no backticks."""),
        HumanMessage(content=f"""
Generate test cases for this code:
TASK: {state['task']}
CODE:
{code}
Rules:
- Copy ALL function definitions inline — do NOT import from files
- Cover: normal cases, edge cases, large input
- Call each test function at the bottom to run them
- Do NOT use unittest or sys — just plain assert statements
- Print "All tests passed!" at the end if successful
Return ONLY runnable Python code:
""")
    ])

    tests = strip_code_fences(response.content)

    print(f"Generated {tests.count('def test_')} test functions")
    return {"generated_tests": tests}

# ─────────────────────────────────────────
# NODE 5 — TESTER
# ─────────────────────────────────────────
TEST_TIMEOUT = 10
GENERATED_TESTS_TIMEOUT = 15


def tester(state: State):
    print("\n🧪 Tester running code...")
    code = current_code(state)

    try:
        result = sandbox.run_python(code, timeout=TEST_TIMEOUT)
    except sandbox.SandboxUnavailableError:
        raise  # configuration problem: retrying with the debugger won't help
    except Exception as e:
        return {"test_result": "", "error": str(e), "passed": False}

    if result.timed_out:
        return {
            "test_result": "",
            "error": sandbox.describe_timeout(result, TEST_TIMEOUT),
            "passed": False,
            "sandbox_backend": result.backend,
        }

    if result.returncode != 0:
        print(f"❌ Failed: {result.stderr[:80]}")
        return {
            "test_result": "",
            "error": result.stderr or f"Exited with code {result.returncode}",
            "passed": False,
            "sandbox_backend": result.backend,
        }

    if not result.stdout.strip():
        print("❌ No output produced")
        return {
            "test_result": "",
            "error": "Code ran but produced no output. Add print statements in if __name__ == '__main__'.",
            "passed": False,
            "sandbox_backend": result.backend,
        }
    print("✅ Code passed!")

    # Generated tests are reported but don't block: the model wrote them too,
    # so a failure can just as well be a wrong test as wrong code.
    test_output = ""
    tests_passed = False
    if state.get("generated_tests"):
        try:
            test_run = sandbox.run_python(state["generated_tests"], timeout=GENERATED_TESTS_TIMEOUT)
            if test_run.ok:
                tests_passed = True
                test_output = "✅ All generated tests passed\n" + test_run.stdout
            elif test_run.timed_out:
                test_output = "⚠️ Generated tests " + sandbox.describe_timeout(
                    test_run, GENERATED_TESTS_TIMEOUT).lower()
            else:
                test_output = f"⚠️ Some tests failed:\n{test_run.stderr[-500:]}"
        except sandbox.SandboxUnavailableError:
            raise
        except Exception as e:
            test_output = f"Test run error: {e}"

    # Promote whichever version actually passed into "code" so every
    # downstream node (hypothesis/benchmark/security/complexity/reviewer)
    # keeps working on the tested version instead of silently
    # falling back to the pre-fix original once fixed_code is cleared.
    return {
        "test_result": result.stdout + "\n" + test_output,
        "error": "",
        "passed": True,
        "generated_tests_passed": tests_passed,
        "code": code,
        "fixed_code": "",
        "sandbox_backend": result.backend,
    }

# ─────────────────────────────────────────
# NODE 6 — HYPOTHESIS TESTER
# ─────────────────────────────────────────
HYPOTHESIS_TIMEOUT = 30


def hypothesis_tester(state: State):
    print("\n🎲 Hypothesis property-based testing...")
    code = current_code(state)
    hypothesis_result = "Skipped"

    try:
        response = get_llm().invoke([
            SystemMessage(content="""You are a Hypothesis testing expert.
Return ONLY runnable Python code — no markdown, no backticks."""),
            HumanMessage(content=f"""
Write Hypothesis property tests for this code:
TASK: {state['task']}
CODE:
{code}
Rules:
- Copy function definitions inline
- Use: from hypothesis import given, settings, strategies as st
- DO NOT use unittest or sys anywhere
- Call test functions directly at the bottom
- Keep to 2 simple property tests only
Return ONLY complete runnable Python code:
""")
        ])

        hyp_code = strip_code_fences(response.content)
        result = sandbox.run_python(hyp_code, timeout=HYPOTHESIS_TIMEOUT)

        if result.timed_out:
            hypothesis_result = "⚠️ Timed out — possible infinite loop on edge input"
        elif result.returncode == 0:
            print("✅ Hypothesis passed!")
            hypothesis_result = "✅ Property-based tests passed with random inputs"
        else:
            err = result.stderr[-300:]
            print(f"⚠️ Hypothesis edge case: {err[:80]}")
            hypothesis_result = f"⚠️ Edge case found: {err}"

    except sandbox.SandboxUnavailableError:
        raise
    except Exception as e:
        hypothesis_result = f"⚠️ Error: {str(e)[:100]}"

    return {"hypothesis_result": hypothesis_result}

# ─────────────────────────────────────────
# NODE 7 — PERFORMANCE BENCHMARKER
# ─────────────────────────────────────────
BENCHMARK_TIMEOUT = 20
SLOW_THRESHOLD_MS = 5000

_BENCHMARK_HARNESS = """

import timeit as _t
_f = {fn_name}
_ran = False
for _call in [lambda: _f(100), lambda: _f('hello'),
              lambda: _f([1,2,3,4,5]), lambda: _f('racecar'), lambda: _f(10)]:
    try:
        _ms = _t.timeit(_call, number=1000) * 1000
        print('BENCHMARK:' + str(round(_ms, 2)) + 'ms')
        _ran = True
        break
    except Exception:
        continue
if not _ran:
    print('BENCHMARK:skipped')
"""


def performance_benchmarker(state: State):
    print("\n⚡ Benchmarking performance...")
    code = current_code(state)

    # Find the target function via ast in-process — no need to re-parse
    # inside the sandbox, so no string-embedding/quote-stripping needed.
    try:
        tree = ast.parse(code)
        fn_names = [n.name for n in tree.body
                    if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    except SyntaxError:
        fn_names = []

    if not fn_names:
        print("⚡ No benchmarkable function found — skipped")
        return {"benchmark_ms": 0.0}

    try:
        result = sandbox.run_python(
            code + _BENCHMARK_HARNESS.format(fn_name=fn_names[0]), timeout=BENCHMARK_TIMEOUT
        )
    except sandbox.SandboxUnavailableError:
        raise
    except Exception as e:
        print(f"⚠️ Benchmark error: {e}")
        return {"benchmark_ms": 0.0}

    match = re.search(r"BENCHMARK:([\d.]+)ms", result.stdout)
    if match:
        ms = float(match.group(1))
        print(f"⚡ {ms:.2f}ms per 1000 runs")
        if ms > SLOW_THRESHOLD_MS:
            return {
                "benchmark_ms": ms,
                "error": f"Too slow: {ms:.0f}ms. Optimize algorithm.",
                "passed": False
            }
        return {"benchmark_ms": ms}
    # No timing (harness timed out or no probe input fit the signature): skip
    # rather than fail. The probe inputs are guesses, and e.g. a subsets
    # function called with 100 would never finish however good the code is.
    return {"benchmark_ms": 0.0}

# ─────────────────────────────────────────
# NODE 8 — DEBUGGER
# ─────────────────────────────────────────
def debugger(state: State):
    print(f"\n🔧 Debugger fixing (attempt {state['retries']+1})...")

    # Fix on top of the most recent attempt (fixed_code), not the stale
    # original — otherwise each retry throws away the previous retry's work.
    base_code = current_code(state)

    response = get_llm().invoke([
        SystemMessage(content="""You are a Python debugger.
Fix the exact error. Return ONLY fixed code — no markdown, no backticks."""),
        HumanMessage(content=f"""
CODE:
{base_code}
ERROR:
{state['error']}
Return complete fixed Python code only:
""")
    ])

    fixed = strip_code_fences(response.content)

    memory = get_memory()
    if memory is not None:
        try:
            stable_id = hashlib.md5(state["error"].encode()).hexdigest()[:8]
            memory.upsert(
                documents=[f"BUG: {state['error']}\nFIX: {fixed}"],
                ids=[f"fix_{state['retries']}_{stable_id}"]
            )
            print("🧠 Stored in memory!")
        except Exception:
            pass

    return {"fixed_code": fixed, "retries": state["retries"] + 1}

# ─────────────────────────────────────────
# NODE 9 — SECURITY AUDITOR
# ─────────────────────────────────────────
def security_auditor(state: State):
    print("\n🔒 Security check...")
    # final_code isn't set until the reviewer node runs, which is *after*
    # this node in the graph — referencing it here was always a no-op.
    code = current_code(state)

    dangerous = [
        ("eval(",        "Code execution via eval"),
        ("exec(",        "Code execution via exec"),
        ("os.system(",   "Shell injection risk"),
        ("__import__(",  "Dynamic import risk"),
        ("pickle.loads(","Deserialization attack"),
        ("password =",   "Hardcoded credential"),
        ("api_key =",    "Hardcoded API key"),
    ]

    found = [reason for pattern, reason in dangerous if pattern.lower() in code.lower()]

    if found:
        print(f"❌ Security issues: {found}")
        return {
            "is_secure": False,
            "error": f"Security issues: {found}",
            "security_retries": state["security_retries"] + 1
        }

    print("✅ Security passed!")
    return {"is_secure": True}

# ─────────────────────────────────────────
# NODE 10 — COMPLEXITY JUDGE
# ─────────────────────────────────────────
def complexity_judge(state: State):
    print("\n📊 Complexity check...")
    code  = current_code(state)
    lines = code.split("\n")
    issues = []

    if len(lines) > 60:
        issues.append(f"Too long: {len(lines)} lines")

    max_indent = max(
        (len(l) - len(l.lstrip()) for l in lines if l.strip()), default=0
    )
    if max_indent > 16:
        issues.append("Too deeply nested")

    try:
        response = get_llm().invoke([
            HumanMessage(f"Rate complexity 1-10:\n{code}\nReply ONLY a number 1-10.")
        ])
        score = int(re.search(r'\d+', response.content.strip()).group())
    except Exception:
        score = 5

    print(f"Complexity: {score}/10")

    if score > 7 or issues:
        print(f"❌ Too complex: {issues}")
        return {
            "is_simple": False,
            "error": f"Too complex (score {score}/10). Simplify.",
            "complexity_retries": state["complexity_retries"] + 1
        }

    print("✅ Complexity passed!")
    return {"is_simple": True}

# ─────────────────────────────────────────
# NODE 11 — SELF REFLECTION
# ─────────────────────────────────────────
def self_reflection(state: State):
    print("\n🪞 Self Reflection...")
    code = current_code(state)

    response = get_llm().invoke([
        SystemMessage(content="""You are a senior Python engineer.
Reply in EXACTLY this format:
CONFIDENCE: <1-10>
APPROVED: <YES or NO>
ISSUES: <list or NONE>
NOTES: <one sentence>"""),
        HumanMessage(content=f"Review this code:\nTASK: {state['task']}\nCODE:\n{code}")
    ])

    reflection = response.content.strip()
    lines_map  = {}
    for line in reflection.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            lines_map[key.strip().upper()] = val.strip()

    required = {"CONFIDENCE", "APPROVED", "ISSUES", "NOTES"}
    if not required.issubset(lines_map):
        missing = sorted(required - set(lines_map.keys()))
        print(f"❌ Reflection response missing fields: {missing}")
        return {
            "reflection_ok": False,
            "reflection_notes": "Reflection response was incomplete.",
            "confidence_score": 0,
            "error": f"Malformed reflection response. Missing: {', '.join(missing)}",
            "reflection_retries": state.get("reflection_retries", 0) + 1,
        }

    try:
        confidence_match = re.search(r"\d+", lines_map["CONFIDENCE"])
        confidence = int(confidence_match.group()) if confidence_match else 0
    except Exception:
        confidence = 0

    approved = lines_map["APPROVED"].strip().upper() == "YES"

    issues_text = lines_map["ISSUES"].strip()
    notes = lines_map["NOTES"].strip()

    has_issues = bool(issues_text) and issues_text.upper() != "NONE"

    if not approved or (has_issues and confidence < 7):
        print(f"❌ Reflection: confidence {confidence}/10")
        return {
            "reflection_ok":    False,
            "reflection_notes": f"Issues: {issues_text}. {notes}",
            "confidence_score": confidence,
            "error": f"Reflection failed ({confidence}/10): {issues_text}",
            "reflection_retries": state.get("reflection_retries", 0) + 1
        }

    print(f"✅ Reflection approved ({confidence}/10)")
    return {
        "reflection_ok":    True,
        "reflection_notes": notes,
        "confidence_score": confidence
    }

# ─────────────────────────────────────────
# NODE 12 — REVIEWER
# ─────────────────────────────────────────
def reviewer(state: State):
    print("\n✨ Reviewer polishing + explaining...")
    code = current_code(state)

    response = get_llm().invoke([
        SystemMessage(content="""You are a senior Python developer and teacher.
Do TWO things and return in EXACTLY this format:
FINAL_CODE:
<complete polished code with docstrings and type hints>
EXPLANATION:
<simple explanation covering: what it does, how it works, time complexity, example usage>
"""),
        HumanMessage(content=f"Polish this code and explain it:\n{code}")
    ])

    content    = response.content
    final_code = ""
    explanation= ""

    if "FINAL_CODE:" in content and "EXPLANATION:" in content:
        parts      = content.split("EXPLANATION:", 1)
        code_part  = parts[0].replace("FINAL_CODE:", "").strip()
        final_code  = strip_code_fences(code_part)
        explanation = parts[1].strip()
    else:
        final_code  = code
        explanation = content.strip()

    if not explanation:
        explanation = "Code completed successfully. See final code above."

    # The polished version is new, untested code. Ship it only if it still
    # parses, keeps every public function, and (when the original passed the
    # tester) still runs cleanly; otherwise keep the version that was tested.
    review = "Polished and explained"
    problem = polish_problem(code, final_code, must_run=bool(state.get("passed")))
    if problem:
        print(f"⚠️ Polished code rejected ({problem}); keeping tested code")
        final_code = code
        review = f"Kept tested code: polished version {problem}"

    return {
        "final_code":  final_code,
        "explanation": explanation,
        "review":      review,
    }


def _public_functions(tree: ast.Module) -> set[str]:
    return {n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")}


def polish_problem(tested: str, polished: str, must_run: bool) -> str:
    """Why the reviewer's rewrite can't replace the tested code ('' if it can)."""
    if not polished.strip():
        return "was empty"
    if polished.strip() == tested.strip():
        return ""
    try:
        polished_tree = ast.parse(polished)
    except SyntaxError as e:
        return f"has a syntax error at line {e.lineno}"
    try:
        missing = _public_functions(ast.parse(tested)) - _public_functions(polished_tree)
    except SyntaxError:
        missing = set()
    if missing:
        return f"dropped or renamed {', '.join(sorted(missing))}"
    if must_run:
        try:
            run = sandbox.run_python(polished, timeout=TEST_TIMEOUT)
        except sandbox.SandboxUnavailableError:
            raise
        except Exception as e:
            return f"could not be run ({e})"
        if not run.ok or not run.stdout.strip():
            return "failed to run"
    return ""
# ─────────────────────────────────────────
# NODE 13 — EXPLAINER (passthrough)
# ─────────────────────────────────────────
def explainer(state: State):
    explanation = state.get("explanation")
    if not explanation:
        return {"explanation": "Code completed successfully. See final code above."}
    
    # LangGraph requires a state update. 
    # Re-writing the existing explanation satisfies this rule.
    return {"explanation": explanation}
