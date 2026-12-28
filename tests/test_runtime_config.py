"""Imports work without a key; the key is checked only when needed."""

import os
import subprocess
import sys
import types

import pytest

import config
import main
import nodes
from tests.conftest import ROOT


def test_modules_import_without_api_key(tmp_path):
    # Fresh interpreter, empty cwd (no .env), no key: importing must not raise.
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    env["PYTHONPATH"] = str(ROOT)
    code = "import config, state, edges, sandbox, nodes, main, api; print(main.graph is not None)"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


def test_get_llm_raises_helpful_error_without_key():
    with pytest.raises(config.MissingAPIKeyError, match="GROQ_API_KEY"):
        nodes.get_llm()


def test_get_llm_builds_groq_client_lazily(monkeypatch):
    created = {}

    class FakeChatGroq:
        def __init__(self, model, temperature):
            created.update(model=model, temperature=temperature)

    monkeypatch.setitem(sys.modules, "langchain_groq", types.SimpleNamespace(ChatGroq=FakeChatGroq))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "some/model")
    llm = nodes.get_llm()
    assert isinstance(llm, FakeChatGroq)
    assert created == {"model": "some/model", "temperature": 0}
    assert nodes.get_llm() is llm  # cached


def test_cli_exits_with_code_2_without_key(capsys):
    assert main.main(["anything"]) == 2
    assert "GROQ_API_KEY" in capsys.readouterr().err


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    assert config.groq_key_configured() is False


def test_memory_uses_persistent_client_when_memory_dir_set(monkeypatch, tmp_path):
    calls = {}

    class Client:
        def get_or_create_collection(self, name):
            calls["collection"] = name
            return "collection"

    fake = types.SimpleNamespace(
        Client=lambda: calls.setdefault("kind", "memory") and Client(),
        PersistentClient=lambda path: calls.update(kind="persistent", path=path) or Client(),
    )
    monkeypatch.setitem(sys.modules, "chromadb", fake)
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path))
    nodes.set_memory(nodes._UNSET)
    assert nodes.get_memory() == "collection"
    assert calls == {"kind": "persistent", "path": str(tmp_path), "collection": "bug_fixes"}


def test_memory_is_in_process_without_memory_dir(monkeypatch):
    calls = {}

    class Client:
        def get_or_create_collection(self, name):
            return "collection"

    def make_client():
        calls["kind"] = "memory"
        return Client()

    monkeypatch.setitem(sys.modules, "chromadb", types.SimpleNamespace(Client=make_client))
    nodes.set_memory(nodes._UNSET)
    assert nodes.get_memory() == "collection"
    assert calls == {"kind": "memory"}


def test_memory_disabled_when_chromadb_fails(monkeypatch):
    def boom():
        raise RuntimeError("no sqlite")

    monkeypatch.setitem(sys.modules, "chromadb", types.SimpleNamespace(Client=boom))
    nodes.set_memory(nodes._UNSET)
    assert nodes.get_memory() is None
