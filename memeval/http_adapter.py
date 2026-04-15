"""Generic HTTP adapter for memory systems exposed as REST services.

Maps the four :class:`~memeval.types.MemorySystemAdapter` operations to
HTTP calls against a configurable ``base_url``:

==============================  ===============  ============================
Adapter method                  HTTP verb        Endpoint
==============================  ===============  ============================
``reset()``                     ``POST``         ``/reset``
``ingest_session(s, d)``        ``POST``         ``/ingest``
``answer(q, qd)``              ``POST``         ``/answer``
``get_memory_stats()``          ``GET``          ``/stats``
==============================  ===============  ============================

The server is expected to return JSON payloads whose fields align with
:class:`~memeval.types.IngestResult`, :class:`~memeval.types.AnswerResult`,
and :class:`~memeval.types.MemoryStats` (unknown keys are placed into
the ``extra`` dict).

Usage::

    from memeval.http_adapter import HttpMemoryAdapter

    adapter = HttpMemoryAdapter("http://localhost:8000")
    adapter.setup()
    adapter.reset()
    result = adapter.ingest_session([{"role": "user", "content": "Hi"}], "2024-01-01")
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from memeval.types import (
    AnswerResult,
    IngestResult,
    MemoryStats,
    MemorySystemAdapter,
)

logger = logging.getLogger(__name__)

# Default timeout for all HTTP requests (seconds).
_DEFAULT_TIMEOUT = 300.0


class HttpMemoryAdapter(MemorySystemAdapter):
    """Adapter that delegates to a remote memory system over HTTP.

    Parameters
    ----------
    base_url:
        Root URL of the memory system API (e.g. ``"http://localhost:8000"``).
        Must **not** end with a trailing slash.
    timeout:
        Per-request timeout in seconds.  Defaults to 300 s to allow for
        slow LLM calls on the server side.
    """

    name: str = "http"

    def __init__(self, base_url: str, timeout: float = _DEFAULT_TIMEOUT) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: httpx.Client | None = None

    # -- Lifecycle ----------------------------------------------------------

    def setup(self, config: dict | None = None) -> None:
        """Open the underlying ``httpx.Client``.

        *config* is currently unused — all configuration is provided
        through the constructor.
        """
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout),
        )
        logger.info(
            "HttpMemoryAdapter ready  (base_url=%s, timeout=%ss)",
            self._base_url,
            self._timeout,
        )

    def teardown(self) -> None:
        """Close the HTTP client and release its connection pool."""
        if self._client is not None:
            self._client.close()
            self._client = None

    # -- Required methods ---------------------------------------------------

    def reset(self) -> None:
        """Send ``POST /reset`` to clear the remote system's memory."""
        resp = self._post("/reset")
        logger.debug("reset → %s", resp.status_code)

    def ingest_session(
        self,
        session: list[dict],
        date: str,
    ) -> IngestResult:
        """Send ``POST /ingest`` with the session payload.

        Request body::

            {"session": [{"role": "…", "content": "…"}, …], "date": "…"}

        Expected response fields:
            ``ingest_time_ms``, ``memory_size``, plus any extras.
        """
        payload = {"session": session, "date": date}
        data = self._post_json("/ingest", payload)
        return _parse_ingest_result(data)

    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Send ``POST /answer`` with the question payload.

        Request body::

            {"question": "…", "question_date": "…"}

        Expected response fields:
            ``answer``, ``answer_time_ms``, ``memory_size``, plus any extras.
        """
        payload = {"question": question, "question_date": question_date}
        data = self._post_json("/answer", payload)
        return _parse_answer_result(data)

    def get_memory_stats(self) -> MemoryStats:
        """Send ``GET /stats`` to retrieve current memory statistics.

        Expected response fields:
            ``memory_size``, plus any extras.
        """
        data = self._get_json("/stats")
        return _parse_memory_stats(data)

    # -- Internal helpers ---------------------------------------------------

    @property
    def _http(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError(
                "HttpMemoryAdapter has not been set up.  "
                "Call adapter.setup() before using it."
            )
        return self._client

    def _post(self, path: str, **kwargs: Any) -> httpx.Response:
        """Fire a POST and raise on HTTP errors."""
        resp = self._http.post(path, **kwargs)
        resp.raise_for_status()
        return resp

    def _post_json(self, path: str, payload: dict) -> dict:
        """POST JSON and return the parsed response body."""
        resp = self._http.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()

    def _get_json(self, path: str) -> dict:
        """GET and return the parsed response body."""
        resp = self._http.get(path)
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Response → dataclass helpers
# ---------------------------------------------------------------------------

def _parse_ingest_result(data: dict) -> IngestResult:
    """Build an :class:`IngestResult` from a JSON response dict.

    Known fields are mapped to dataclass attributes; everything else
    goes into ``extra``.
    """
    extra = {
        k: v for k, v in data.items()
        if k not in ("ingest_time_ms", "memory_size")
    }
    return IngestResult(
        ingest_time_ms=float(data.get("ingest_time_ms", 0.0)),
        memory_size=int(data.get("memory_size", 0)),
        extra=extra,
    )


def _parse_answer_result(data: dict) -> AnswerResult:
    """Build an :class:`AnswerResult` from a JSON response dict."""
    extra = {
        k: v for k, v in data.items()
        if k not in ("answer", "answer_time_ms", "memory_size")
    }
    return AnswerResult(
        answer=str(data.get("answer", "")),
        answer_time_ms=float(data.get("answer_time_ms", 0.0)),
        memory_size=int(data.get("memory_size", 0)),
        extra=extra,
    )


def _parse_memory_stats(data: dict) -> MemoryStats:
    """Build a :class:`MemoryStats` from a JSON response dict."""
    extra = {
        k: v for k, v in data.items()
        if k not in ("memory_size",)
    }
    return MemoryStats(
        memory_size=int(data.get("memory_size", 0)),
        extra=extra,
    )
