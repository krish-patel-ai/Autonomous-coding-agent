import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Unit tests run generated code in the local sandbox; the docker tests pick
# their backend explicitly. Never let a real key leak into a test run.
os.environ["SANDBOX_BACKEND"] = "local"
os.environ.pop("GROQ_API_KEY", None)
os.environ.pop("MEMORY_DIR", None)

import nodes  # noqa: E402
import sandbox  # noqa: E402
from tests.fakes import FakeLLM, FakeMemory, happy_responses  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """Each test starts with no LLM, no memory and a clean sandbox cache."""
    monkeypatch.setenv("SANDBOX_BACKEND", "local")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    nodes.set_llm(None)
    nodes.set_memory(None)
    sandbox.reset_backend_cache()
    yield
    nodes.set_llm(None)
    nodes.set_memory(None)


@pytest.fixture
def fake_llm():
    """Install a FakeLLM; call it with a responses dict (defaults: happy path)."""
    def install(responses=None):
        llm = FakeLLM(responses or happy_responses())
        nodes.set_llm(llm)
        return llm
    return install


@pytest.fixture
def fake_memory():
    memory = FakeMemory()
    nodes.set_memory(memory)
    return memory


def make_state(**overrides) -> dict:
    from main import get_initial_state
    state = get_initial_state(overrides.pop("task", "Square a number"))
    state.update(overrides)
    return state
