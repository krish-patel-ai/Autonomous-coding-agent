"""Smoke-test the Streamlit app with AppTest (skipped where streamlit is absent)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_missing_key_shows_error_and_disables_run():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("GROQ_API_KEY" in e.value for e in at.error)
    assert at.button[0].disabled


def test_full_run_with_fake_llm(monkeypatch, fake_llm):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")  # nodes use the injected fake, not Groq
    fake_llm()
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].select("Write a Python function to check if a string is a palindrome").run()
    assert at.text_area[0].value.startswith("Write a Python function to check")
    at.button[0].click().run()
    assert not at.exception
    assert any(s.value == "All checks passed." for s in at.success)
    labels = [t.label for t in at.tabs]
    assert labels == ["Code", "Explanation", "Tests", "Pipeline report"]
    assert any("def square" in c.value for c in at.code)
    assert any(m.label == "Sandbox" and m.value == "local" for m in at.metric)
