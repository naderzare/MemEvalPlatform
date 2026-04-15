"""SimpleAgent adapter — a direct port of LongMemEval's SimpleMemoryAgent.

Uses a flat list of LLM-extracted facts as the memory store.  For each
ingested session the LLM is asked to extract memorable facts; at answer
time all stored facts are concatenated into a memory block and handed to
the LLM together with the question.

Prompts are **identical** to those in
``LongMemEval/src/simple_agent/memory_agent.py`` so that results are
directly comparable.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from memeval.llm_config import create_llm_client
from memeval.types import (
    AnswerResult,
    IngestResult,
    MemoryStats,
    MemorySystemAdapter,
)

logger = logging.getLogger(__name__)


class SimpleAgentAdapter(MemorySystemAdapter):
    """LLM-based flat-list memory agent.

    Capability level: 1 (Basic).  Supports ``reset``, ``ingest_session``,
    ``answer``, and ``get_memory_stats``.

    Configuration
    -------------
    Pass a resolved LLM config dict (from ``llm_config.yaml``) to
    :meth:`setup`.  The dict must be compatible with
    :func:`memeval.llm_config.create_llm_client`.
    """

    name: str = "simple_agent"

    def __init__(self) -> None:
        self._client: Any = None
        self._model: str = ""
        self.memories: list[dict[str, str]] = []

    # -- Lifecycle ----------------------------------------------------------

    def setup(self, config: dict | None = None) -> None:
        """Create the OpenAI-compatible LLM client.

        Parameters
        ----------
        config:
            Resolved LLM config dict.  Required — raises if ``None``.
        """
        if config is None:
            raise ValueError(
                "SimpleAgentAdapter requires an LLM config dict.  "
                "Pass --system-llm <name> when running the evaluation."
            )
        self._client, self._model = create_llm_client(config)
        self.memories = []
        logger.info("SimpleAgentAdapter ready  (model=%s)", self._model)

    def teardown(self) -> None:
        """Release resources (no-op for this adapter)."""
        self._client = None

    # -- Required methods ---------------------------------------------------

    def reset(self) -> None:
        """Clear all stored memories (called between dataset instances)."""
        self.memories = []

    def ingest_session(
        self,
        session: list[dict],
        date: str,
    ) -> IngestResult:
        """Feed one conversation session and extract memorable facts.

        The LLM receives the full session text and is asked to produce a
        numbered list of facts worth remembering.  If the LLM replies with
        ``NOTHING`` the session is silently skipped.

        Parameters
        ----------
        session:
            Turns as ``[{"role": "user"|"assistant", "content": "…"}, …]``.
        date:
            Timestamp string for this session (e.g. ``"2023/05/10"``).

        Returns
        -------
        IngestResult
            Timing and memory-size information.
        """
        start = time.perf_counter()

        # Format conversation as readable text
        conversation_text = "\n".join(
            f"{turn['role'].capitalize()}: {turn['content']}"
            for turn in session
        )

        prompt = (
            f"The following is a past conversation that happened on {date}.\n\n"
            f"{conversation_text}\n\n"
            "Extract a concise list of facts about the user that are worth "
            "remembering for future reference (preferences, personal details, "
            "events, decisions, knowledge updates, etc.).\n"
            "If there is nothing worth remembering, reply with: NOTHING\n"
            "Otherwise reply with a numbered list of short facts only. "
            "Include the date in each fact."
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=512,
        )
        result_text = response.choices[0].message.content.strip()

        if result_text.upper() != "NOTHING":
            self.memories.append({"date": date, "facts": result_text})

        elapsed_ms = (time.perf_counter() - start) * 1000

        return IngestResult(
            ingest_time_ms=elapsed_ms,
            memory_size=len(self.memories),
            extra={"llm_calls": 1},
        )

    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Answer a question using the stored memories.

        All facts extracted during ingestion are concatenated into a single
        memory block and presented to the LLM along with the question.

        Parameters
        ----------
        question:
            The natural-language question.
        question_date:
            The date from which the question is asked.

        Returns
        -------
        AnswerResult
            The answer text and timing information.
        """
        start = time.perf_counter()

        if not self.memories:
            memory_block = "No memories stored."
        else:
            memory_block = "\n\n".join(
                f"[Session on {m['date']}]\n{m['facts']}"
                for m in self.memories
            )

        prompt = (
            f"You are a helpful assistant with access to your memory of past "
            f"conversations with the user. Today's date is {question_date}.\n\n"
            f"=== MEMORY ===\n{memory_block}\n\n"
            f"=== QUESTION ===\n{question}\n\n"
            "Answer the question based on your memory. If the information is "
            "not in your memory, say you don't know or that you have no record "
            "of it (do not make up facts)."
        )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
        )
        answer_text = response.choices[0].message.content.strip()

        elapsed_ms = (time.perf_counter() - start) * 1000

        return AnswerResult(
            answer=answer_text,
            answer_time_ms=elapsed_ms,
            memory_size=len(self.memories),
            extra={"llm_calls": 1},
        )

    def get_memory_stats(self) -> MemoryStats:
        """Return a snapshot of the current memory state.

        Returns
        -------
        MemoryStats
            Number of stored memory items and total text length.
        """
        total_text_length = sum(
            len(m.get("facts", "")) for m in self.memories
        )
        return MemoryStats(
            memory_size=len(self.memories),
            extra={"total_text_length": total_text_length},
        )
