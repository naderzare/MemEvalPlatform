"""Core data types and the adapter interface for MemEvalPlatform.

Every memory system adapter implements :class:`MemorySystemAdapter` —
four abstract methods that the evaluation runner calls in a loop.

Data classes (:class:`IngestResult`, :class:`AnswerResult`, :class:`MemoryStats`)
carry timing, sizing, and extensible ``extra`` metadata from the adapter back to
the runner and into the structured run logs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Result types returned by adapter methods
# ---------------------------------------------------------------------------

@dataclass
class IngestResult:
    """Returned by :meth:`MemorySystemAdapter.ingest_session`.

    Attributes:
        ingest_time_ms: Wall-clock time for the ingestion call (milliseconds).
        memory_size:    Number of memory items stored *after* this ingestion.
        extra:          System-specific info (LLM calls, token counts, …).
    """

    ingest_time_ms: float = 0.0
    memory_size: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class AnswerResult:
    """Returned by :meth:`MemorySystemAdapter.answer`.

    Attributes:
        answer:         The answer text produced by the system.
        answer_time_ms: Wall-clock time for the answer call (milliseconds).
        memory_size:    Number of memory items available when answering.
        extra:          System-specific info.
    """

    answer: str = ""
    answer_time_ms: float = 0.0
    memory_size: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class MemoryStats:
    """Returned by :meth:`MemorySystemAdapter.get_memory_stats`.

    Attributes:
        memory_size: Number of memory items currently stored.
        extra:       System-specific info (storage bytes, schema types, …).
    """

    memory_size: int = 0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Adapter abstract base class
# ---------------------------------------------------------------------------

class MemorySystemAdapter(ABC):
    """Base class for all memory system adapters.

    Implement the four abstract methods to make your memory system
    evaluable by MemEvalPlatform.  The runner calls them in this order
    for every question instance::

        adapter.reset()
        for session, date in sessions:
            adapter.ingest_session(session, date)
        adapter.get_memory_stats()
        adapter.answer(question, question_date)

    Lifecycle
    ---------
    * ``setup(config)`` is called **once** before the first question.
    * ``teardown()``    is called **once** after the last question.
    """

    #: Human-readable name shown in logs and result files.
    name: str = "unnamed"

    # -- Lifecycle (optional overrides) -------------------------------------

    def setup(self, config: dict | None = None) -> None:
        """Initialise the system (LLM clients, DB connections, …).

        Called once before evaluation begins.  *config* is the resolved
        LLM configuration dict from ``llm_config.yaml`` when the user
        passes ``--system-llm``, or ``None`` otherwise.
        """

    def teardown(self) -> None:
        """Release resources.  Called once after evaluation ends."""

    # -- Required methods (must implement) ----------------------------------

    @abstractmethod
    def reset(self) -> None:
        """Clear **all** stored memory.

        After this call the system must behave as if it has never seen
        any data.  Called between LongMemEval question instances.
        """
        ...

    @abstractmethod
    def ingest_session(
        self,
        session: list[dict],
        date: str,
    ) -> IngestResult:
        """Feed one conversation session into memory.

        Parameters
        ----------
        session:
            List of turns, each ``{"role": "user"|"assistant", "content": "…"}``.
        date:
            When the conversation happened, e.g. ``"2023/04/10 (Mon) 17:50"``.

        Returns
        -------
        IngestResult
            Timing and memory-size information for this ingestion.
        """
        ...

    @abstractmethod
    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Answer a question using whatever is currently in memory.

        Parameters
        ----------
        question:
            The natural-language question.
        question_date:
            The date from which the question is asked.

        Returns
        -------
        AnswerResult
            The answer text together with timing information.
        """
        ...

    @abstractmethod
    def get_memory_stats(self) -> MemoryStats:
        """Return a snapshot of the current memory state.

        Called once per question instance, after all sessions have been
        ingested and before :meth:`answer` is called.
        """
        ...
