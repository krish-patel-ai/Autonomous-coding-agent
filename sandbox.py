# sandbox.py — Isolated execution of generated code
#
# Every piece of model-written code (the solution, the generated tests, the
# Hypothesis tests and the benchmark harness) runs through run_python().
#
# Backends (env SANDBOX_BACKEND, default "auto"):
#   docker  throwaway container: no network, read-only root, 64 MB tmpfs /tmp,
#           256 MB memory with no swap, 1 CPU, 64 pids, all capabilities
#           dropped, no-new-privileges, non-root user, code passed on stdin,
#           killed at the wall-clock timeout and removed with --rm.
#   local   subprocess fallback: isolated interpreter (-I), fresh temporary
#           working directory, minimal environment (PATH/LANG only, so API
#           keys never reach generated code), POSIX rlimits for CPU time,
#           address space, file size and core dumps, its own process group
#           killed at the timeout.
#   auto    docker if the daemon answers and the image exists, else local
#           with a logged warning.

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from functools import lru_cache

log = logging.getLogger(__name__)

DEFAULT_IMAGE = "coding-agent-sandbox:latest"
BACKENDS = ("auto", "docker", "local")

# Third-party packages installed in the sandbox image (sandbox/Dockerfile).
# Anything else outside the standard library is rejected by the AST validator.
SANDBOX_THIRD_PARTY = frozenset({"hypothesis"})

# Output kept per stream; anything beyond this is cut off.
MAX_OUTPUT_BYTES = 64 * 1024

# Environment variables the local backend passes through. Everything else,
# including GROQ_API_KEY and cloud credentials, is dropped.
_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT")

# The bootstrap runs first in the child interpreter. It applies resource
# limits, writes the code (read from stdin) to a file in the working
# directory and exec()s a fresh isolated interpreter on it, so the limits
# hold for the user code and tracebacks still show source lines. Using exec
# here instead of subprocess's preexec_fn keeps it safe in threaded callers
# such as Streamlit and FastAPI.
_BOOTSTRAP = """\
import os, sys
workdir, cpu, mem_mb, fsize_mb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
src = sys.stdin.read()
try:
    import resource
    def _cap(kind, value):
        soft, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(kind, (value, hard if hard != resource.RLIM_INFINITY else value))
    if cpu > 0:
        _cap(resource.RLIMIT_CPU, cpu)
    if mem_mb > 0:
        _cap(resource.RLIMIT_AS, mem_mb * 1024 * 1024)
    if fsize_mb > 0:
        _cap(resource.RLIMIT_FSIZE, fsize_mb * 1024 * 1024)
    _cap(resource.RLIMIT_CORE, 0)
except (ImportError, ValueError, OSError):
    pass
path = os.path.join(workdir, "main.py")
with open(path, "w", encoding="utf-8") as fh:
    fh.write(src)
os.chdir(workdir)
os.execv(sys.executable, [sys.executable, "-I", path])
"""


class SandboxUnavailableError(RuntimeError):
    """The requested backend cannot run (e.g. docker asked for but missing)."""


@dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    backend: str
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict:
        return asdict(self)


# ── Settings ──────────────────────────────
def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def configured_backend() -> str:
    value = os.environ.get("SANDBOX_BACKEND", "auto").strip().lower() or "auto"
    if value not in BACKENDS:
        raise SandboxUnavailableError(
            f"SANDBOX_BACKEND={value!r} is not one of {', '.join(BACKENDS)}"
        )
    return value


def sandbox_image() -> str:
    return os.environ.get("SANDBOX_IMAGE", "").strip() or DEFAULT_IMAGE


def available_modules() -> frozenset[str]:
    """Top-level module names generated code may import inside the sandbox."""
    return frozenset(sys.stdlib_module_names) | SANDBOX_THIRD_PARTY


def is_module_available(name: str) -> bool:
    return name.split(".")[0] in available_modules()


# ── Backend selection ─────────────────────
@lru_cache(maxsize=8)
def _docker_ready(image: str) -> tuple[bool, str]:
    if not shutil.which("docker"):
        return False, "docker CLI not found"
    try:
        probe = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"docker did not respond: {exc}"
    if probe.returncode != 0:
        detail = (probe.stderr or "").strip().splitlines()
        reason = detail[-1] if detail else "image not found"
        return False, f"image {image!r} unavailable ({reason})"
    return True, ""


def docker_available(image: str | None = None) -> bool:
    return _docker_ready(image or sandbox_image())[0]


def reset_backend_cache() -> None:
    """Forget cached docker probes (after building the image, in tests)."""
    _docker_ready.cache_clear()
    _warned.clear()


_warned: set[str] = set()


def resolve_backend(requested: str | None = None) -> str:
    """Turn auto/docker/local into the backend that will actually run."""
    backend = (requested or configured_backend()).lower()
    if backend not in BACKENDS:
        raise SandboxUnavailableError(f"Unknown sandbox backend {backend!r}")
    if backend == "local":
        return "local"
    image = sandbox_image()
    ready, reason = _docker_ready(image)
    if backend == "docker":
        if not ready:
            raise SandboxUnavailableError(
                f"SANDBOX_BACKEND=docker but {reason}. Build it with "
                f"`docker build -t {image} sandbox/` or set SANDBOX_BACKEND=local."
            )
        return "docker"
    if ready:
        return "docker"
    if reason not in _warned:
        _warned.add(reason)
        log.warning("Docker sandbox unavailable (%s); using the local subprocess sandbox.", reason)
    return "local"


# ── Execution ─────────────────────────────
def _read_capped(fh) -> str:
    fh.seek(0)
    data = fh.read(MAX_OUTPUT_BYTES + 1)
    text = data[:MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
    if len(data) > MAX_OUTPUT_BYTES:
        text += "\n[output truncated]"
    return text


def _minimal_env(home: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    env.setdefault("PATH", os.defpath)
    env.setdefault("LANG", "C.UTF-8")
    env["HOME"] = home
    env["TMPDIR"] = home
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


def _run_local(code: str, timeout: float) -> SandboxResult:
    cpu = _int_env("SANDBOX_CPU_SECONDS", max(1, int(timeout) + 1))
    mem = _int_env("SANDBOX_LOCAL_MEMORY_MB", 1024)
    fsize = _int_env("SANDBOX_FILE_SIZE_MB", 16)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="agent-sandbox-") as workdir, \
            tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        cmd = [sys.executable, "-I", "-c", _BOOTSTRAP, workdir, str(cpu), str(mem), str(fsize)]
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=out, stderr=err,
            cwd=workdir, env=_minimal_env(workdir),
            start_new_session=hasattr(os, "setsid"),
        )
        timed_out = False
        try:
            proc.communicate(input=code.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            proc.wait()
        finally:
            _kill_group(proc)  # reap anything the code left running in its group
        returncode = proc.returncode
        if returncode == -getattr(signal, "SIGXCPU", -1):
            timed_out = True
        return SandboxResult(
            returncode=returncode,
            stdout=_read_capped(out),
            stderr=_read_capped(err),
            timed_out=timed_out,
            backend="local",
            duration_ms=round((time.monotonic() - start) * 1000, 1),
        )


def docker_command(name: str, image: str, timeout: float) -> list[str]:
    """The exact `docker run` invocation used for one execution."""
    cpu = _int_env("SANDBOX_CPU_SECONDS", max(1, int(timeout) + 1))
    fsize = _int_env("SANDBOX_FILE_SIZE_MB", 16)
    memory = f"{_int_env('SANDBOX_MEMORY_MB', 256)}m"
    return [
        "docker", "run", "--rm", "-i",
        "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m,mode=1777",
        "--memory", memory, "--memory-swap", memory,
        "--cpus", "1",
        "--pids-limit", "64",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "10001:10001",
        "--workdir", "/tmp",
        "--env", "HOME=/tmp",
        "--env", "LANG=C.UTF-8",
        "--env", "PYTHONIOENCODING=utf-8",
        image,
        # Address space is left to the cgroup memory limit; CPU and file size
        # limits still apply inside the container as a second layer.
        "python", "-I", "-c", _BOOTSTRAP, "/tmp", str(cpu), "0", str(fsize),
    ]


def _run_docker(code: str, timeout: float) -> SandboxResult:
    name = f"agent-sandbox-{uuid.uuid4().hex[:12]}"
    cmd = docker_command(name, sandbox_image(), timeout)
    start = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err)
        timed_out = False
        try:
            proc.communicate(input=code.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            # If the container was still starting when `docker kill` ran, make
            # sure it doesn't outlive the CLI process.
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
        returncode = proc.returncode
        if returncode == 128 + getattr(signal, "SIGXCPU", 0):
            timed_out = True
        return SandboxResult(
            returncode=returncode,
            stdout=_read_capped(out),
            stderr=_read_capped(err),
            timed_out=timed_out,
            backend="docker",
            duration_ms=round((time.monotonic() - start) * 1000, 1),
        )


def run_python(code: str, timeout: float = 10, backend: str | None = None) -> SandboxResult:
    """Run `code` as a Python script in the sandbox and capture the outcome."""
    chosen = resolve_backend(backend)
    if chosen == "docker":
        return _run_docker(code, timeout)
    return _run_local(code, timeout)


def describe_timeout(result: SandboxResult, timeout: float) -> str:
    return f"Timed out after {timeout:g} seconds ({result.backend} sandbox)"
