"""FastAPI wrapper around :class:`SimpleAgentAdapter`.

Exposes the four memory-system operations (plus ``/health`` and ``/setup``)
as HTTP endpoints so that the adapter can be driven remotely via
:class:`~memeval.http_adapter.HttpMemoryAdapter`.

Endpoints
---------
==============================  ==========  ================================
Path                            Method      Description
==============================  ==========  ================================
``/health``                     ``GET``     Liveness check
``/setup``                      ``POST``    Initialise LLM client with config
``/reset``                      ``POST``    Clear all stored memories
``/ingest``                     ``POST``    Ingest one conversation session
``/answer``                     ``POST``    Answer a question from memory
``/stats``                      ``GET``     Current memory statistics
==============================  ==========  ================================

Run with::

    uvicorn systems.simple_agent_api.server:app --port 8000
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from systems.simple_agent.adapter import SimpleAgentAdapter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application & shared adapter instance
# ---------------------------------------------------------------------------

app = FastAPI(
    title="SimpleAgent Memory Server",
    description=(
        "HTTP wrapper for the LLM-based flat-list memory agent.  "
        "Call /setup first with LLM credentials, then drive the "
        "evaluation via /reset, /ingest, /answer, and /stats."
    ),
    version="0.1.0",
)

_adapter = SimpleAgentAdapter()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class SetupRequest(BaseModel):
    """LLM configuration dict (same format as ``llm_config.yaml`` entries).

    Example::

        {"driver": "azure", "api_key": "...", "endpoint": "...",
         "deployment": "...", "api_version": "..."}
    """

    # Accept any keys — the whole body is forwarded to adapter.setup().
    model_config = {"extra": "allow"}


class IngestRequest(BaseModel):
    """Body for ``POST /ingest``."""

    session: list[dict[str, Any]] = Field(
        ...,
        description="Conversation turns: [{\"role\": \"user\", \"content\": \"...\"}]",
    )
    date: str = Field(
        ...,
        description="Timestamp for the session, e.g. '2023/05/10'.",
    )


class AnswerRequest(BaseModel):
    """Body for ``POST /answer``."""

    question: str = Field(..., description="The natural-language question.")
    question_date: str = Field(
        ...,
        description="Date from which the question is asked.",
    )


class StatusResponse(BaseModel):
    """Generic status response."""

    status: str = "ok"


class IngestResponse(BaseModel):
    """Response for ``POST /ingest``."""

    status: str = "ok"
    ingest_time_ms: float = 0.0
    memory_size: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class AnswerResponse(BaseModel):
    """Response for ``POST /answer``."""

    answer: str = ""
    answer_time_ms: float = 0.0
    memory_size: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class StatsResponse(BaseModel):
    """Response for ``GET /stats``."""

    memory_size: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=StatusResponse)
def health() -> StatusResponse:
    """Liveness check — always returns ``{"status": "ok"}``."""
    return StatusResponse(status="ok")


@app.post("/setup", response_model=StatusResponse)
def setup(body: SetupRequest) -> StatusResponse:
    """Initialise the underlying :class:`SimpleAgentAdapter` with LLM config.

    Must be called **once** before ``/ingest`` or ``/answer``.  The
    request body is forwarded verbatim to
    :func:`~memeval.llm_config.create_llm_client`.
    """
    try:
        # model_dump() returns all fields including extras.
        config = body.model_dump()
        _adapter.setup(config)
    except Exception as exc:
        logger.exception("Failed to set up adapter")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return StatusResponse(status="ok")


@app.post("/reset", response_model=StatusResponse)
def reset() -> StatusResponse:
    """Clear all stored memories between question instances."""
    _adapter.reset()
    return StatusResponse(status="ok")


@app.post("/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest) -> IngestResponse:
    """Ingest one conversation session and extract memorable facts.

    Delegates to :meth:`SimpleAgentAdapter.ingest_session`.
    """
    if _adapter._client is None:
        raise HTTPException(
            status_code=503,
            detail="Adapter not initialised — call /setup first.",
        )

    result = _adapter.ingest_session(body.session, body.date)
    return IngestResponse(
        status="ok",
        ingest_time_ms=result.ingest_time_ms,
        memory_size=result.memory_size,
        extra=result.extra,
    )


@app.post("/answer", response_model=AnswerResponse)
def answer(body: AnswerRequest) -> AnswerResponse:
    """Answer a question using the stored memories.

    Delegates to :meth:`SimpleAgentAdapter.answer`.
    """
    if _adapter._client is None:
        raise HTTPException(
            status_code=503,
            detail="Adapter not initialised — call /setup first.",
        )

    result = _adapter.answer(body.question, body.question_date)
    return AnswerResponse(
        answer=result.answer,
        answer_time_ms=result.answer_time_ms,
        memory_size=result.memory_size,
        extra=result.extra,
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    """Return current memory statistics.

    Delegates to :meth:`SimpleAgentAdapter.get_memory_stats`.
    """
    result = _adapter.get_memory_stats()
    return StatsResponse(
        memory_size=result.memory_size,
        extra=result.extra,
    )
