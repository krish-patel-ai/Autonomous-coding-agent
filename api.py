# api.py — FastAPI service for Autonomous Python Coding Agent
#
#   uvicorn api:app --host 0.0.0.0 --port 8000
#
# GET  /health  liveness plus configuration (key present, sandbox backend)
# POST /solve   run the full pipeline on one task

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import config
import sandbox

log = logging.getLogger(__name__)


class SolveRequest(BaseModel):
    task: str = Field(
        ..., min_length=5, max_length=2000,
        examples=["Write a Python function to check if a string is a palindrome"],
    )


class SolveResponse(BaseModel):
    final_code: str
    explanation: str
    test_result: str
    hypothesis_result: str
    benchmark_ms: float
    is_secure: bool
    is_simple: bool
    confidence_score: int
    retries: int
    sandbox_backend: str


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
    sandbox_backend: str


def get_graph():
    """Dependency: the compiled agent graph. Overridden in tests."""
    config.require_groq_key()
    from main import graph
    return graph


def _backend_or_error() -> str:
    try:
        return sandbox.resolve_backend()
    except sandbox.SandboxUnavailableError as exc:
        return f"unavailable: {exc}"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not config.groq_key_configured():
        log.warning(config.MISSING_KEY_MESSAGE + " /solve will return 503 until it is set.")
    log.info("Sandbox backend: %s", _backend_or_error())
    yield


app = FastAPI(
    title="Autonomous Coding Agent",
    description="Plain-English task in, planned, executed, tested and reviewed Python out.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_configured=config.groq_key_configured(),
        sandbox_backend=_backend_or_error(),
    )


@app.post("/solve", response_model=SolveResponse)
def solve(request: SolveRequest, graph: Annotated[Any, Depends(get_graph)]) -> SolveResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so the blocking
    # graph run doesn't stall the event loop.
    from main import get_initial_state, run_config

    try:
        result = graph.invoke(get_initial_state(request.task.strip()), run_config())
    except sandbox.SandboxUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return SolveResponse(
        final_code=result.get("final_code") or result.get("code", ""),
        explanation=result.get("explanation", ""),
        test_result=result.get("test_result", ""),
        hypothesis_result=result.get("hypothesis_result", ""),
        benchmark_ms=float(result.get("benchmark_ms", 0.0)),
        is_secure=bool(result.get("is_secure", False)),
        is_simple=bool(result.get("is_simple", False)),
        confidence_score=int(result.get("confidence_score", 0)),
        retries=int(result.get("retries", 0)),
        sandbox_backend=result.get("sandbox_backend") or "not run",
    )


@app.exception_handler(config.MissingAPIKeyError)
async def _missing_key_handler(_request: Request, exc: config.MissingAPIKeyError) -> JSONResponse:
    # Raised by get_graph() (or the LLM on first use) when GROQ_API_KEY is unset.
    return JSONResponse(status_code=503, content={"detail": str(exc)})
