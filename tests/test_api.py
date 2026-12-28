"""FastAPI service with the graph dependency overridden."""

import pytest
from fastapi.testclient import TestClient

import api
import sandbox


class StubGraph:
    def __init__(self, result=None, error=None):
        self.result = result or {}
        self.error = error
        self.inputs = []

    def invoke(self, state, run_config):
        self.inputs.append((state, run_config))
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def client():
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides.clear()


def use_graph(graph):
    api.app.dependency_overrides[api.get_graph] = lambda: graph
    return graph


def test_health_without_key(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "llm_configured": False, "sandbox_backend": "local"}


def test_health_with_key(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert client.get("/health").json()["llm_configured"] is True


def test_solve_returns_pipeline_summary(client):
    graph = use_graph(StubGraph({
        "final_code": "def f():\n    return 1",
        "code": "ignored",
        "explanation": "Returns one.",
        "test_result": "1\n✅ All generated tests passed",
        "hypothesis_result": "✅ ok",
        "benchmark_ms": 1.5,
        "is_secure": True,
        "is_simple": True,
        "confidence_score": 9,
        "retries": 1,
        "sandbox_backend": "docker",
    }))
    resp = client.post("/solve", json={"task": "  Write a function returning one  "})
    assert resp.status_code == 200
    assert resp.json() == {
        "final_code": "def f():\n    return 1",
        "explanation": "Returns one.",
        "test_result": "1\n✅ All generated tests passed",
        "hypothesis_result": "✅ ok",
        "benchmark_ms": 1.5,
        "is_secure": True,
        "is_simple": True,
        "confidence_score": 9,
        "retries": 1,
        "sandbox_backend": "docker",
    }
    state, run_config = graph.inputs[0]
    assert state["task"] == "Write a function returning one"
    assert run_config["recursion_limit"] >= 100


def test_solve_falls_back_to_code_when_run_ended_early(client):
    use_graph(StubGraph({"code": "x = 1", "retries": 3}))
    body = client.post("/solve", json={"task": "Something hard"}).json()
    assert body["final_code"] == "x = 1"
    assert body["sandbox_backend"] == "not run"
    assert body["is_secure"] is False


def test_solve_without_key_is_503(client):
    resp = client.post("/solve", json={"task": "Write a palindrome check"})
    assert resp.status_code == 503
    assert "GROQ_API_KEY" in resp.json()["detail"]


def test_solve_with_unavailable_sandbox_is_503(client):
    use_graph(StubGraph(error=sandbox.SandboxUnavailableError("docker gone")))
    resp = client.post("/solve", json={"task": "Write a palindrome check"})
    assert resp.status_code == 503 and resp.json()["detail"] == "docker gone"


@pytest.mark.parametrize("payload", [{}, {"task": ""}, {"task": "hi"}, {"task": "x" * 2001}])
def test_solve_validates_input(client, payload):
    use_graph(StubGraph())
    assert client.post("/solve", json=payload).status_code == 422


def test_solve_end_to_end_with_fake_llm(client, fake_llm):
    # Real graph, real sandbox, scripted model.
    import main
    fake_llm()
    use_graph(main.graph)
    body = client.post("/solve", json={"task": "Write a function that squares a number"}).json()
    assert body["final_code"].startswith("def square")
    assert body["sandbox_backend"] == "local"
    assert body["is_secure"] and body["confidence_score"] == 9
