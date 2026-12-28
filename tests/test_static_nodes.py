"""AST validator, security auditor and complexity heuristics."""

import pytest

import nodes
from tests.conftest import make_state
from tests.fakes import SQUARE_CODE


# ── AST validator ─────────────────────────
def test_ast_accepts_valid_code():
    assert nodes.ast_validator(make_state(code=SQUARE_CODE)) == {"ast_valid": True}


def test_ast_reports_syntax_error_with_line():
    out = nodes.ast_validator(make_state(code="def f(:\n    pass"))
    assert out["ast_valid"] is False
    assert out["error"].startswith("SyntaxError at line 1")


def test_ast_checks_fixed_code_first():
    out = nodes.ast_validator(make_state(code=SQUARE_CODE, fixed_code="def broken(:"))
    assert out["ast_valid"] is False


@pytest.mark.parametrize("source", [
    "import numpyy",
    "from totally_made_up import thing",
    "import os, fancy_helpers",
    "import langgraph",   # installed on the host, not in the sandbox
    "import chromadb",
    "from . import sibling",
])
def test_ast_rejects_imports_the_sandbox_cannot_provide(source):
    out = nodes.ast_validator(make_state(code=source + "\nprint(1)\n"))
    assert out["ast_valid"] is False
    assert "Unknown or unavailable imports" in out["error"]


@pytest.mark.parametrize("source", [
    "import os\nimport collections.abc",
    "from itertools import chain",
    "from hypothesis import given",
    "import json as j",
])
def test_ast_allows_stdlib_and_hypothesis(source):
    assert nodes.ast_validator(make_state(code=source))["ast_valid"] is True


def test_find_unavailable_imports_lists_each_base_once():
    import ast
    tree = ast.parse("import foo.bar\nfrom foo import baz\nimport os\nimport qux")
    assert nodes.find_unavailable_imports(tree) == ["foo", "qux"]


def test_ast_missing_return_hint_is_only_a_warning():
    assert nodes.ast_validator(make_state(code="def f(x):\n    return x"))["ast_valid"] is True


# ── Security auditor ──────────────────────
def test_security_passes_clean_code():
    assert nodes.security_auditor(make_state(code=SQUARE_CODE)) == {"is_secure": True}


@pytest.mark.parametrize("snippet, reason", [
    ("eval(user_input)", "Code execution via eval"),
    ("exec('x=1')", "Code execution via exec"),
    ("import os\nos.system('ls')", "Shell injection risk"),
    ("m = __import__('os')", "Dynamic import risk"),
    ("import pickle\npickle.loads(b'')", "Deserialization attack"),
    ("PASSWORD = 'hunter2'", "Hardcoded credential"),
    ("api_key = 'sk-123'", "Hardcoded API key"),
])
def test_security_flags_dangerous_patterns(snippet, reason):
    out = nodes.security_auditor(make_state(code=snippet, security_retries=1))
    assert out["is_secure"] is False
    assert reason in out["error"]
    assert out["security_retries"] == 2


# ── Complexity judge ──────────────────────
def test_complexity_passes_short_code_with_low_score(fake_llm):
    fake_llm({"complexity": "3"})
    assert nodes.complexity_judge(make_state(code=SQUARE_CODE)) == {"is_simple": True}


def test_complexity_fails_on_high_llm_score(fake_llm):
    fake_llm({"complexity": "Score: 9/10"})
    out = nodes.complexity_judge(make_state(code=SQUARE_CODE))
    assert out["is_simple"] is False
    assert "score 9/10" in out["error"]
    assert out["complexity_retries"] == 1


def test_complexity_fails_on_length_even_with_low_score(fake_llm):
    fake_llm({"complexity": "1"})
    long_code = "\n".join(f"x{i} = {i}" for i in range(61))
    assert nodes.complexity_judge(make_state(code=long_code))["is_simple"] is False


def test_complexity_fails_on_deep_nesting(fake_llm):
    fake_llm({"complexity": "1"})
    nested = "if a:\n" + "".join("    " * d + "if a:\n" for d in range(1, 6)) + "    " * 6 + "pass"
    assert nodes.complexity_judge(make_state(code=nested))["is_simple"] is False


def test_complexity_defaults_to_5_when_reply_has_no_number(fake_llm):
    fake_llm({"complexity": "fairly simple"})
    assert nodes.complexity_judge(make_state(code=SQUARE_CODE)) == {"is_simple": True}
