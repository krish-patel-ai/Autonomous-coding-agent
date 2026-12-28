# config.py — Runtime configuration for Autonomous Python Coding Agent
#
# Nothing here runs at import time except reading an optional .env file, so
# every module (and the test suite) can be imported without an API key. The
# key is checked only when something is actually about to call the LLM.

import os

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional; plain env vars still work
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()  # reads .env in the current working directory

DEFAULT_MODEL = "openai/gpt-oss-120b"

# Worst case: 1 planner + 9-node pass + 7 loops back to the coder
# (2 security + 2 complexity + 3 reflection) * 9 nodes + 3 debugger round
# trips * 2 + reviewer + explainer is roughly 80 steps, so 50 could raise
# GraphRecursionError on a hard task. 120 leaves headroom.
RECURSION_LIMIT = 120


class MissingAPIKeyError(RuntimeError):
    """Raised when the Groq API key is needed but not configured."""


MISSING_KEY_MESSAGE = (
    "GROQ_API_KEY is not set. Add GROQ_API_KEY=your_key to a .env file in the "
    "project folder, or `export GROQ_API_KEY=your_key` before starting."
)


def groq_key_configured() -> bool:
    """Return True if a non-empty GROQ_API_KEY is available."""
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def require_groq_key() -> str:
    """Return the Groq API key or raise MissingAPIKeyError with setup help."""
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise MissingAPIKeyError(MISSING_KEY_MESSAGE)
    return key


def model_name() -> str:
    """Groq model id, overridable with GROQ_MODEL."""
    return os.environ.get("GROQ_MODEL", "").strip() or DEFAULT_MODEL


def memory_dir() -> str | None:
    """Directory for persistent bug-fix memory, or None for in-memory only."""
    value = os.environ.get("MEMORY_DIR", "").strip()
    return value or None
