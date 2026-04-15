"""HTTP-based adapter for the SimpleAgent memory server.

Thin wrapper around :class:`~memeval.http_adapter.HttpMemoryAdapter` that
adds a ``/setup`` call so the remote FastAPI server can initialise its LLM
client with the evaluation config.

The corresponding server is at :mod:`systems.simple_agent_api.server`.

Usage::

    adapter = SimpleAgentApiAdapter("http://localhost:8000")
    adapter.setup({"driver": "azure", "api_key": "...", ...})
    adapter.reset()
    result = adapter.ingest_session([{"role": "user", "content": "Hi"}], "2024-01-01")
"""

from __future__ import annotations

import logging

from memeval.http_adapter import HttpMemoryAdapter
from memeval.types import (
    AnswerResult,
    IngestResult,
    MemoryStats,
    MemorySystemAdapter,
)

logger = logging.getLogger(__name__)


class SimpleAgentApiAdapter(MemorySystemAdapter):
    """Adapter that drives a remote :class:`SimpleAgentAdapter` over HTTP.

    Delegates every operation to :class:`HttpMemoryAdapter` and extends
    :meth:`setup` to POST the LLM config to the server's ``/setup``
    endpoint so that it can initialise its own
    :func:`~memeval.llm_config.create_llm_client`.

    Parameters
    ----------
    base_url:
        Root URL of the SimpleAgent HTTP server
        (default ``http://localhost:8000``).
    """

    name: str = "simple_agent_api"

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self._http = HttpMemoryAdapter(base_url)

    # -- Lifecycle ----------------------------------------------------------

    def setup(self, config: dict | None = None) -> None:
        """Initialise the HTTP client and configure the remote server.

        1. Opens the underlying ``httpx.Client`` via
           :meth:`HttpMemoryAdapter.setup`.
        2. If *config* is provided, POSTs it to the server's ``/setup``
           endpoint so that the LLM client is created on the server side.
        """
        self._http.setup()
        if config:
            resp = self._http._post("/setup", json=config)
            logger.info(
                "Remote setup → %s %s",
                resp.status_code,
                resp.json().get("status", ""),
            )

    def teardown(self) -> None:
        """Close the HTTP client and release its connection pool."""
        self._http.teardown()

    # -- Required methods (delegated to HttpMemoryAdapter) ------------------

    def reset(self) -> None:
        """Clear all stored memories on the remote server."""
        self._http.reset()

    def ingest_session(
        self,
        session: list[dict],
        date: str,
    ) -> IngestResult:
        """Forward a session to the remote server for ingestion."""
        return self._http.ingest_session(session, date)

    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Forward a question to the remote server and return the answer."""
        return self._http.answer(question, question_date)

    def get_memory_stats(self) -> MemoryStats:
        """Fetch current memory statistics from the remote server."""
        return self._http.get_memory_stats()
