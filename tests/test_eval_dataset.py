"""The hidden tests in eval/tasks.jsonl are correct: a reference solution
for every task passes all of them. Reference solutions live only here, never
in the dataset the agent sees."""

import pytest

from eval.run import DEFAULT_TASKS
from eval.scoring import load_tasks, run_hidden_tests

REFERENCE = {
    "fizzbuzz": '''
def fizzbuzz(n: int) -> list[str]:
    out = []
    for i in range(1, n + 1):
        out.append("FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0 else "Buzz" if i % 5 == 0 else str(i))
    return out
''',
    "is_palindrome": '''
def is_palindrome(s: str) -> bool:
    cleaned = [c.lower() for c in s if c.isalnum()]
    return cleaned == cleaned[::-1]
''',
    "second_largest": '''
def second_largest(nums: list[int]) -> int | None:
    distinct = sorted(set(nums))
    return distinct[-2] if len(distinct) >= 2 else None
''',
    "flatten": '''
def flatten(nested: list) -> list:
    out = []
    for item in nested:
        if isinstance(item, list):
            out.extend(flatten(item))
        else:
            out.append(item)
    return out
''',
    "primes_up_to": '''
def primes_up_to(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, n + 1, i)))
    return [i for i, flag in enumerate(sieve) if flag]
''',
    "roman_to_int": '''
def roman_to_int(s: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, ch in enumerate(s):
        v = values[ch]
        total += -v if i + 1 < len(s) and values[s[i + 1]] > v else v
    return total
''',
    "valid_brackets": '''
def is_valid_brackets(s: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack
''',
    "merge_intervals": '''
def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
''',
    "longest_common_prefix": '''
import os

def longest_common_prefix(words: list[str]) -> str:
    return os.path.commonprefix(words) if words else ""
''',
    "word_frequencies": '''
import re
from collections import Counter

def word_frequencies(text: str) -> dict[str, int]:
    return dict(Counter(re.findall(r"[a-z]+", text.lower())))
''',
    "rotate_matrix": '''
def rotate_matrix(matrix: list[list[int]]) -> list[list[int]]:
    return [list(row) for row in zip(*matrix[::-1])]
''',
    "run_length_encode": '''
from itertools import groupby

def run_length_encode(s: str) -> str:
    return "".join(f"{ch}{len(list(group))}" for ch, group in groupby(s))
''',
}

TASKS = load_tasks(DEFAULT_TASKS)


def test_dataset_shape():
    assert 10 <= len(TASKS) <= 20
    assert {t["difficulty"] for t in TASKS} == {"easy", "medium"}
    assert set(REFERENCE) == {t["id"] for t in TASKS}
    for task in TASKS:
        assert len(task["tests"]) >= 5
        # The agent sees only `task`; it must not leak the hidden asserts.
        assert "assert" not in task["task"]


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_reference_solution_passes_hidden_tests(task):
    result = run_hidden_tests(REFERENCE[task["id"]], task["tests"])
    assert result.failures == [] and result.error == ""
    assert result.all_passed


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_hidden_tests_reject_a_wrong_solution(task):
    # A stub that returns None must fail at least one assert per task, so
    # no task can be passed by accident.
    stub = f"def {task['entry_point']}(*args, **kwargs):\n    return None\n"
    assert not run_hidden_tests(stub, task["tests"]).all_passed
