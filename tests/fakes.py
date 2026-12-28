"""Scripted stand-ins for the LLM and the chromadb collection."""

from collections import defaultdict
from types import SimpleNamespace

# Which node is calling, recognised from the prompt it sends.
_NODE_MARKERS = [
    ("planner", "coding planner"),
    ("coder", "expert Python developer"),
    ("test_generator", "Python testing expert"),
    ("hypothesis", "Hypothesis testing expert"),
    ("debugger", "Python debugger"),
    ("reflection", "senior Python engineer"),
    ("reviewer", "senior Python developer and teacher"),
    ("complexity", "Rate complexity"),
]


def node_for(messages) -> str:
    text = "\n".join(str(getattr(m, "content", m)) for m in messages)
    for node, marker in _NODE_MARKERS:
        if marker in text:
            return node
    raise AssertionError(f"FakeLLM got a prompt it does not recognise:\n{text[:300]}")


class FakeLLM:
    """Returns canned replies per node. A list is consumed in order and its
    last item repeats; a string is returned every time."""

    def __init__(self, responses: dict):
        self.responses = dict(responses)
        self.calls: list[str] = []
        self._counts = defaultdict(int)

    def invoke(self, messages):
        node = node_for(messages)
        self.calls.append(node)
        if node not in self.responses:
            raise AssertionError(f"No canned response for node {node!r}")
        reply = self.responses[node]
        if isinstance(reply, list):
            index = min(self._counts[node], len(reply) - 1)
            reply = reply[index]
        self._counts[node] += 1
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(content=reply)


class FakeMemory:
    """Minimal chromadb collection: stores documents, returns them on query."""

    def __init__(self):
        self.docs: dict[str, str] = {}
        self.queries: list[str] = []

    def upsert(self, documents, ids):
        self.docs.update(zip(ids, documents, strict=True))

    def query(self, query_texts, n_results):
        self.queries.extend(query_texts)
        return {"documents": [list(self.docs.values())[:n_results]]}


SQUARE_CODE = '''def square(n: int) -> int:
    """Return n squared."""
    return n * n


if __name__ == "__main__":
    print(square(4))
'''

SQUARE_TESTS = '''def square(n: int) -> int:
    return n * n


def test_square():
    assert square(3) == 9
    assert square(-2) == 4


test_square()
print("All tests passed!")
'''

SQUARE_HYPOTHESIS = '''from hypothesis import given, settings, strategies as st


def square(n: int) -> int:
    return n * n


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=-1000, max_value=1000))
def test_non_negative(n):
    assert square(n) >= 0


test_non_negative()
'''

GOOD_REFLECTION = "CONFIDENCE: 9\nAPPROVED: YES\nISSUES: NONE\nNOTES: Looks correct."
BAD_REFLECTION = "CONFIDENCE: 3\nAPPROVED: NO\nISSUES: misses negatives\nNOTES: Handle negatives."

REVIEW = (
    "FINAL_CODE:\n```python\n" + SQUARE_CODE + "```\n"
    "EXPLANATION:\nSquares a number. O(1)."
)


def happy_responses(**overrides) -> dict:
    responses = {
        "planner": "1. square a number\n2. int -> int",
        "coder": "```python\n" + SQUARE_CODE + "```",
        "test_generator": SQUARE_TESTS,
        "hypothesis": SQUARE_HYPOTHESIS,
        "debugger": SQUARE_CODE,
        "complexity": "2",
        "reflection": GOOD_REFLECTION,
        "reviewer": REVIEW,
    }
    responses.update(overrides)
    return responses
