"""Reflection and reviewer response parsing, coder/debugger prompts and memory."""

import nodes
from tests.conftest import make_state
from tests.fakes import BAD_REFLECTION, GOOD_REFLECTION, SQUARE_CODE


# ── Self reflection ───────────────────────
def test_reflection_approved(fake_llm):
    fake_llm({"reflection": GOOD_REFLECTION})
    out = nodes.self_reflection(make_state(code=SQUARE_CODE))
    assert out == {"reflection_ok": True, "reflection_notes": "Looks correct.", "confidence_score": 9}


def test_reflection_rejected_increments_counter(fake_llm):
    fake_llm({"reflection": BAD_REFLECTION})
    out = nodes.self_reflection(make_state(code=SQUARE_CODE, reflection_retries=1))
    assert out["reflection_ok"] is False
    assert out["confidence_score"] == 3
    assert out["reflection_retries"] == 2
    assert "misses negatives" in out["error"]


def test_reflection_missing_fields(fake_llm):
    fake_llm({"reflection": "CONFIDENCE: 8\nlooks fine to me"})
    out = nodes.self_reflection(make_state(code=SQUARE_CODE))
    assert out["reflection_ok"] is False
    assert "APPROVED" in out["error"] and "ISSUES" in out["error"]
    assert out["reflection_retries"] == 1


def test_reflection_tolerates_case_and_spacing(fake_llm):
    fake_llm({"reflection": "confidence : 8/10\napproved: yes\nissues: none\nnotes: fine"})
    out = nodes.self_reflection(make_state(code=SQUARE_CODE))
    assert out["reflection_ok"] is True
    assert out["confidence_score"] == 8


def test_reflection_approved_with_minor_issues_and_high_confidence(fake_llm):
    fake_llm({"reflection": "CONFIDENCE: 8\nAPPROVED: YES\nISSUES: naming\nNOTES: ok"})
    assert nodes.self_reflection(make_state(code=SQUARE_CODE))["reflection_ok"] is True


def test_reflection_low_confidence_with_issues_is_rejected(fake_llm):
    fake_llm({"reflection": "CONFIDENCE: 5\nAPPROVED: YES\nISSUES: off by one\nNOTES: check"})
    assert nodes.self_reflection(make_state(code=SQUARE_CODE))["reflection_ok"] is False


# ── Reviewer ──────────────────────────────
def test_reviewer_splits_code_and_explanation(fake_llm):
    fake_llm({"reviewer": "FINAL_CODE:\n```python\nx = 1\n```\nEXPLANATION:\nSets x."})
    out = nodes.reviewer(make_state(code="x = 0"))
    assert out["final_code"] == "x = 1"
    assert out["explanation"] == "Sets x."


def test_reviewer_falls_back_to_tested_code_on_bad_format(fake_llm):
    fake_llm({"reviewer": "This code is great."})
    out = nodes.reviewer(make_state(code="x = 0"))
    assert out["final_code"] == "x = 0"
    assert out["explanation"] == "This code is great."


def test_reviewer_default_explanation(fake_llm):
    fake_llm({"reviewer": "FINAL_CODE:\nx = 1\nEXPLANATION:\n"})
    assert nodes.reviewer(make_state(code="x = 0"))["explanation"].startswith("Code completed")


def test_reviewer_keeps_polished_code_that_still_runs(fake_llm):
    polished = SQUARE_CODE.replace('"""Return n squared."""', '"""Return the square of n."""')
    fake_llm({"reviewer": f"FINAL_CODE:\n{polished}\nEXPLANATION:\nok"})
    out = nodes.reviewer(make_state(code=SQUARE_CODE, passed=True))
    assert out["final_code"] == polished.strip()
    assert out["review"] == "Polished and explained"


def test_reviewer_rejects_polish_that_crashes(fake_llm):
    broken = SQUARE_CODE.replace("print(square(4))", "print(square(4) / 0)")
    fake_llm({"reviewer": f"FINAL_CODE:\n{broken}\nEXPLANATION:\nok"})
    out = nodes.reviewer(make_state(code=SQUARE_CODE, passed=True))
    assert out["final_code"] == SQUARE_CODE
    assert out["review"] == "Kept tested code: polished version failed to run"


def test_reviewer_rejects_polish_that_renames_function(fake_llm):
    renamed = SQUARE_CODE.replace("square", "sq")
    fake_llm({"reviewer": f"FINAL_CODE:\n{renamed}\nEXPLANATION:\nok"})
    out = nodes.reviewer(make_state(code=SQUARE_CODE, passed=True))
    assert out["final_code"] == SQUARE_CODE
    assert "dropped or renamed square" in out["review"]


def test_reviewer_rejects_polish_with_syntax_error(fake_llm):
    fake_llm({"reviewer": "FINAL_CODE:\ndef square(n:\nEXPLANATION:\nok"})
    out = nodes.reviewer(make_state(code=SQUARE_CODE))
    assert out["final_code"] == SQUARE_CODE and "syntax error" in out["review"]


def test_explainer_passthrough():
    assert nodes.explainer(make_state(explanation="hi")) == {"explanation": "hi"}
    assert nodes.explainer(make_state(explanation=""))["explanation"].startswith("Code completed")


# ── Coder / debugger / memory ─────────────
def test_coder_strips_fences_and_clears_error(fake_llm):
    fake_llm({"coder": "Sure!\n```python\nx = 1\n```"})
    out = nodes.coder(make_state(error="old"))
    assert out == {"code": "x = 1", "error": "", "fixed_code": "", "reflection_notes": ""}


def test_debugger_stores_fix_and_coder_recalls_it(fake_llm, fake_memory):
    fake_llm({"debugger": "```python\nx = 2\n```", "coder": "x = 3"})
    out = nodes.debugger(make_state(code="x = 1/0", error="ZeroDivisionError", retries=1))
    assert out == {"fixed_code": "x = 2", "retries": 2}
    assert len(fake_memory.docs) == 1
    assert "ZeroDivisionError" in next(iter(fake_memory.docs.values()))

    nodes.coder(make_state(error="ZeroDivisionError again"))
    assert fake_memory.queries == ["ZeroDivisionError again"]


def test_memory_ids_are_deterministic(fake_llm, fake_memory):
    fake_llm({"debugger": "x = 2"})
    nodes.debugger(make_state(code="x", error="NameError", retries=0))
    nodes.debugger(make_state(code="x", error="NameError", retries=0))
    assert len(fake_memory.docs) == 1  # same error + attempt -> same id, upserted


def test_memory_failure_never_breaks_a_node(fake_llm):
    class Broken:
        def upsert(self, **_):
            raise RuntimeError("db down")

        def query(self, **_):
            raise RuntimeError("db down")

    nodes.set_memory(Broken())
    fake_llm({"debugger": "x = 2", "coder": "x = 3"})
    assert nodes.debugger(make_state(code="x", error="E"))["fixed_code"] == "x = 2"
    assert nodes.coder(make_state(error="E"))["code"] == "x = 3"
