"""Local sandbox behaviour and backend selection (no docker needed)."""

import os
import sys

import pytest

import sandbox

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX rlimits / process groups")


def run(code, **kw):
    return sandbox.run_python(code, backend="local", **kw)


def test_result_fields():
    r = run("print('hi')")
    assert (r.returncode, r.stdout, r.timed_out, r.backend) == (0, "hi\n", False, "local")
    assert r.ok and r.duration_ms > 0
    assert set(r.to_dict()) == {"returncode", "stdout", "stderr", "timed_out", "backend", "duration_ms"}


def test_environment_is_minimal(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_should_not_leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "also_secret")
    r = run("import os, json; print(json.dumps(dict(os.environ)))")
    assert "gsk_should_not_leak" not in r.stdout and "also_secret" not in r.stdout
    import json
    env = json.loads(r.stdout)
    assert set(env) <= {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "HOME", "TMPDIR", "PYTHONIOENCODING"}


def test_runs_isolated_in_fresh_temp_dir(tmp_path, monkeypatch):
    # A module planted in the caller's cwd must not shadow anything.
    (tmp_path / "json.py").write_text("raise SystemExit('planted module imported')")
    monkeypatch.chdir(tmp_path)
    r = run("import json, os, sys; print(os.getcwd()); print(sys.flags.isolated)")
    assert r.ok, r.stderr
    cwd, isolated = r.stdout.split()
    assert cwd != str(tmp_path) and "agent-sandbox-" in cwd
    assert isolated == "1"
    assert not os.path.exists(cwd)  # cleaned up afterwards


def test_tracebacks_show_source_lines():
    r = run("x = 1\nraise ValueError('boom')")
    assert r.returncode == 1
    assert "raise ValueError('boom')" in r.stderr and "line 2" in r.stderr


def test_timeout_kills_infinite_loop():
    r = run("while True:\n    pass", timeout=1)
    assert r.timed_out and not r.ok
    assert r.duration_ms < 5000


@posix_only
def test_timeout_kills_the_whole_process_group(tmp_path):
    marker = tmp_path / "survived"
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        f"    time.sleep(2); open({str(marker)!r}, 'w').write('x'); os._exit(0)\n"
        "time.sleep(60)\n"
    )
    r = run(code, timeout=1)
    assert r.timed_out
    import time
    time.sleep(2.5)
    assert not marker.exists()


@posix_only
def test_file_size_limit(monkeypatch):
    monkeypatch.setenv("SANDBOX_FILE_SIZE_MB", "1")
    r = run("open('big', 'wb').write(b'x' * (4 * 1024 * 1024)); print('wrote')")
    assert r.returncode != 0 and "wrote" not in r.stdout


@posix_only
def test_memory_limit(monkeypatch):
    monkeypatch.setenv("SANDBOX_LOCAL_MEMORY_MB", "256")
    r = run("x = bytearray(1024 * 1024 * 1024); print('allocated')", timeout=10)
    assert r.returncode != 0 and "allocated" not in r.stdout


@posix_only
def test_core_dumps_disabled():
    r = run("import resource; print(resource.getrlimit(resource.RLIMIT_CORE))")
    assert r.stdout.strip() == "(0, 0)"


def test_output_is_capped(monkeypatch):
    monkeypatch.setattr(sandbox, "MAX_OUTPUT_BYTES", 100)
    r = run("print('x' * 1000)")
    assert r.stdout.endswith("[output truncated]")
    assert len(r.stdout) < 200


def test_hypothesis_is_importable():
    assert run("import hypothesis; print('ok')").stdout.strip() == "ok"


# ── Module allow-list ─────────────────────
def test_available_modules():
    assert sandbox.is_module_available("os.path")
    assert sandbox.is_module_available("hypothesis.strategies")
    assert not sandbox.is_module_available("requests")
    assert not sandbox.is_module_available("langgraph")


# ── Backend selection ─────────────────────
def test_configured_backend_default_and_invalid(monkeypatch):
    monkeypatch.delenv("SANDBOX_BACKEND")
    assert sandbox.configured_backend() == "auto"
    monkeypatch.setenv("SANDBOX_BACKEND", "vm")
    with pytest.raises(sandbox.SandboxUnavailableError):
        sandbox.configured_backend()


def test_auto_falls_back_to_local_with_warning(monkeypatch, caplog):
    monkeypatch.setattr(sandbox, "_docker_ready", lambda image: (False, "docker CLI not found"))
    with caplog.at_level("WARNING"):
        assert sandbox.resolve_backend("auto") == "local"
        assert sandbox.resolve_backend("auto") == "local"
    assert sum("using the local subprocess sandbox" in r.message for r in caplog.records) == 1


def test_auto_prefers_docker_when_ready(monkeypatch):
    monkeypatch.setattr(sandbox, "_docker_ready", lambda image: (True, ""))
    assert sandbox.resolve_backend("auto") == "docker"


def test_explicit_docker_fails_loudly(monkeypatch):
    monkeypatch.setattr(sandbox, "_docker_ready", lambda image: (False, "image 'x' unavailable"))
    with pytest.raises(sandbox.SandboxUnavailableError, match="docker build"):
        sandbox.resolve_backend("docker")


def test_local_never_probes_docker(monkeypatch):
    def boom(image):
        raise AssertionError("should not probe docker")
    monkeypatch.setattr(sandbox, "_docker_ready", boom)
    assert sandbox.resolve_backend("local") == "local"


def test_docker_probe_without_cli(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    assert sandbox._docker_ready("img") == (False, "docker CLI not found")


def test_image_override(monkeypatch):
    monkeypatch.setenv("SANDBOX_IMAGE", "custom:tag")
    assert sandbox.sandbox_image() == "custom:tag"
    monkeypatch.delenv("SANDBOX_IMAGE")
    assert sandbox.sandbox_image() == sandbox.DEFAULT_IMAGE


def test_docker_command_flags():
    cmd = sandbox.docker_command("agent-sandbox-test", "img:1", timeout=10)
    joined = " ".join(cmd)
    for flag in [
        "--rm", "-i", "--network none", "--read-only", "--memory 256m", "--memory-swap 256m",
        "--cpus 1", "--pids-limit 64", "--cap-drop ALL", "--security-opt no-new-privileges",
        "--user 10001:10001", "--name agent-sandbox-test",
    ]:
        assert flag in joined, flag
    assert "/tmp:rw,nosuid,nodev,size=64m,mode=1777" in cmd
    assert cmd[cmd.index("img:1") + 1:cmd.index("img:1") + 3] == ["python", "-I"]
    # No host environment is forwarded: only explicit --env pairs.
    envs = [cmd[i + 1] for i, part in enumerate(cmd) if part == "--env"]
    assert all(not e.startswith("GROQ") for e in envs)
    assert sys.executable not in cmd
