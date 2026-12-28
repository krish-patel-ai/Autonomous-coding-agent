import pytest

import nodes
from tests.conftest import make_state


@pytest.mark.parametrize("raw, expected", [
    ("x = 1", "x = 1"),
    ("```python\nx = 1\n```", "x = 1"),
    ("```py\nx = 1\n```", "x = 1"),
    ("```\nx = 1\n```", "x = 1"),
    ("Here you go:\n```python\nx = 1\n```\nHope it helps!", "x = 1"),
    ("```python\nx = 1\n", "x = 1"),  # unterminated fence
    ("  \n```python\nx = 1\ny = 2\n```  \n", "x = 1\ny = 2"),
    ("", ""),
])
def test_strip_code_fences(raw, expected):
    assert nodes.strip_code_fences(raw) == expected


def test_strip_code_fences_prefers_the_longest_block():
    raw = "```python\ndef f():\n    return 1\n```\nUsage:\n```python\nf()\n```"
    assert nodes.strip_code_fences(raw) == "def f():\n    return 1"


def test_strip_code_fences_keeps_backticks_inside_strings():
    code = 's = "use `x` here"\nprint(s)'
    assert nodes.strip_code_fences(code) == code


def test_current_code_prefers_fixed_code():
    assert nodes.current_code(make_state(code="a", fixed_code="b")) == "b"
    assert nodes.current_code(make_state(code="a", fixed_code="")) == "a"
