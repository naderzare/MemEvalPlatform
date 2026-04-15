"""LongMemEval benchmark definition.

Loads one of three dataset variants (oracle / s / m), runs the per-question
evaluation loop through any :class:`~memeval.types.MemorySystemAdapter`,
and delegates scoring and metric aggregation to the shared ``memeval``
utilities.

Dataset files are expected under ``benchmarks/longmemeval/data/``.

References
----------
* LongMemEval paper — arXiv:2410.10813 (ICLR 2025)
* 500 questions, 6 task types, 3 dataset difficulty levels
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from memeval.metrics import aggregate_metrics
from memeval.scorer import score_predictions
from memeval.types import MemorySystemAdapter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset variant → filename mapping
# ---------------------------------------------------------------------------

_VARIANT_FILENAMES: dict[str, str] = {
    "oracle": "longmemeval_oracle.json",
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
}


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------


class LongMemEvalBenchmark:
    """LongMemEval long-term memory benchmark.

    Evaluates a memory system on up to 500 questions across six task types:
    single-session-user, single-session-assistant, single-session-preference,
    multi-session, temporal-reasoning, knowledge-update.

    Attributes
    ----------
    name : str
        Identifier used in result directories and CLI flags.
    supported_datasets : list[str]
        Dataset variants this benchmark can load.
    """

    name: str = "longmemeval"
    supported_datasets: list[str] = ["oracle", "s", "m"]

    # -- Dataset loading ----------------------------------------------------

    def load_dataset(
        self,
        variant: str = "oracle",
        limit: int | None = None,
    ) -> list[dict]:
        """Load a LongMemEval dataset variant from disk.

        Parameters
        ----------
        variant:
            One of ``"oracle"`` (evidence-only, easiest), ``"s"``
            (40 filler sessions), or ``"m"`` (500+ fillers, hardest).
        limit:
            If given, return only the first *limit* question instances.

        Returns
        -------
        list[dict]
            Raw question instances, each containing at least:
            ``question_id``, ``question_type``, ``question``, ``answer``,
            ``question_date``, ``haystack_sessions``, ``haystack_session_ids``,
            ``haystack_dates``, ``answer_session_ids``.

        Raises
        ------
        ValueError
            If *variant* is not recognised.
        FileNotFoundError
            If the data file is missing.
        """
        if variant not in _VARIANT_FILENAMES:
            raise ValueError(
                f"Unknown dataset variant {variant!r}.  "
                f"Expected one of: {list(_VARIANT_FILENAMES)}"
            )

        data_dir = Path(__file__).resolve().parent / "data"
        data_path = data_dir / _VARIANT_FILENAMES[variant]

        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {data_path}\n"
                f"Download the LongMemEval {variant!r} dataset into "
                f"{data_dir}.\n"
                "See: https://huggingface.co/datasets/"
                "xiaowu0162/longmemeval-cleaned/"
            )

        with open(data_path, encoding="utf-8") as fh:
            dataset: list[dict] = json.load(fh)

        if limit is not None and limit > 0:
            dataset = dataset[:limit]

        logger.info(
            "Loaded %d question(s) from %s (%s variant)",
            len(dataset),
            data_path.name,
            variant,
        )
        return dataset

    # -- Per-question evaluation loop ---------------------------------------

    def run_question(
        self,
        adapter: MemorySystemAdapter,
        question: dict,
    ) -> dict[str, Any]:
        """Run a single question instance through *adapter*.

        Workflow per question:

        1. ``adapter.reset()`` — clear previous memory state
        2. For each haystack session: ``adapter.ingest_session(session, date)``
        3. ``adapter.get_memory_stats()`` — snapshot memory after ingestion
        4. ``adapter.answer(question_text, question_date)`` — produce answer

        Parameters
        ----------
        adapter:
            An initialised adapter (``setup`` already called).
        question:
            A single item from :meth:`load_dataset`.

        Returns
        -------
        dict
            A prediction record containing the answer, per-session ingest
            metrics, answer metrics, memory stats, and the original
            ``question_id``.
        """
        # 1. Fresh start
        adapter.reset()

        sessions: list[list[dict]] = question["haystack_sessions"]
        dates: list[str] = question["haystack_dates"]

        # 2. Ingest all sessions
        ingest_results = []
        for session, date in zip(sessions, dates):
            result = adapter.ingest_session(session, date)
            ingest_results.append(asdict(result))

        # 3. Snapshot memory state
        stats = adapter.get_memory_stats()

        # 4. Answer
        answer_result = adapter.answer(
            question["question"],
            question["question_date"],
        )

        return {
            "question_id": question["question_id"],
            "hypothesis": answer_result.answer,
            "ingest_metrics": ingest_results,
            "answer_metrics": asdict(answer_result),
            "memory_stats": asdict(stats),
        }

    # -- Scoring & aggregation (delegate to shared utilities) ---------------

    def score(
        self,
        predictions: list[dict],
        references: list[dict],
        judge_client: Any,
        judge_model: str,
    ) -> list[dict]:
        """Score each prediction using an LLM-as-judge.

        Parameters
        ----------
        predictions:
            Output of :meth:`run_question` for each instance.
        references:
            The original dataset items (must align 1-to-1 with *predictions*).
        judge_client:
            An ``openai.OpenAI`` or ``openai.AzureOpenAI`` client instance.
        judge_model:
            Model name / deployment to use for judging.

        Returns
        -------
        list[dict]
            Each prediction dict augmented with an ``autoeval_label`` field
            containing the judge verdict.
        """
        return score_predictions(predictions, references, judge_client, judge_model)

    def aggregate(
        self,
        scored: list[dict],
        references: list[dict],
        efficiency_data: list[dict] | None = None,
    ) -> dict:
        """Aggregate scored results into per-type and overall metrics.

        Parameters
        ----------
        scored:
            Scored predictions (output of :meth:`score`).
        references:
            The original dataset items.
        efficiency_data:
            Optional efficiency metrics (ingest times, memory sizes, …).

        Returns
        -------
        dict
            Aggregated accuracy, per-task-type accuracy, and efficiency
            summaries.
        """
        return aggregate_metrics(scored, references, efficiency_data=efficiency_data)
