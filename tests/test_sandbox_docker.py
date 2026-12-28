"""Docker backend against a real daemon and image.

Skipped unless docker is running and the image named by SANDBOX_IMAGE
(default coding-agent-sandbox:latest) exists. CI builds sandbox/Dockerfile
and runs `pytest -m docker`.
"""

import os
import subprocess

import pytest

import sandbox

pytestmark = pytest.mark.docker


@pytest.fixture(autouse=True)
def _require_docker():
    sandbox.reset_backend_cache()
    if not sandbox.docker_available():
        message = f"docker or image {sandbox.sandbox_image()!r} not available"
        if os.environ.get("REQUIRE_DOCKER_SANDBOX"):
            pytest.fail(message)  # CI sandbox job: a skip would hide a broken image
        pytest.skip(message)


def run(code, timeout=20):
    return sandbox.run_python(code, timeout=timeout, backend="docker")


def test_runs_code_and_reports_backend():
    r = run("print(sum(range(10)))")
    assert r.ok and r.stdout.strip() == "45" and r.backend == "docker"


def test_hypothesis_available():
    assert run("import hypothesis; print('ok')").stdout.strip() == "ok"


def test_runs_as_non_root():
    out = run("import os; print(os.getuid(), os.getgid())").stdout.split()
    assert out == ["10001", "10001"]


def test_network_is_unreachable():
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "    print('connected')\n"
        "except OSError as e:\n"
        "    print('blocked')\n"
    )
    assert run(code).stdout.strip() == "blocked"


def test_filesystem_read_only_except_tmp():
    code = (
        "for path in ['/blocked', '/usr/local/blocked', '/tmp/allowed']:\n"
        "    try:\n"
        "        open(path, 'w').write('x'); print(path, 'ok')\n"
        "    except OSError as e:\n"
        "        print(path, 'denied')\n"
    )
    assert run(code).stdout.splitlines() == [
        "/blocked denied", "/usr/local/blocked denied", "/tmp/allowed ok",
    ]


def test_environment_not_forwarded(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_should_not_leak")
    assert "gsk_should_not_leak" not in run("import os; print(dict(os.environ))").stdout


def test_memory_hog_is_killed():
    r = run("x = b'x' * (512 * 1024 * 1024)\nprint('survived')")
    assert not r.ok and "survived" not in r.stdout


def test_fork_bomb_is_contained_by_pids_limit():
    code = (
        "import os, time\n"
        "count, error = 0, None\n"
        "for _ in range(500):\n"
        "    try:\n"
        "        pid = os.fork()\n"
        "    except OSError as e:\n"
        "        error = e.errno; break\n"
        "    if pid == 0:\n"
        "        time.sleep(5); os._exit(0)\n"
        "    count += 1\n"
        "print(count, error)\n"
    )
    count, error = run(code).stdout.split()
    assert int(count) < 64 and error == "11"  # EAGAIN


def test_infinite_loop_killed_and_container_removed():
    r = run("while True:\n    pass", timeout=3)
    assert r.timed_out and not r.ok
    assert r.duration_ms < 15000
    leftovers = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "name=agent-sandbox-"],
        capture_output=True, text=True, timeout=30,
    ).stdout.strip()
    assert leftovers == ""
