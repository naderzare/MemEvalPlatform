"""Evaluation orchestrator for MemEvalPlatform.

:class:`EvalRunner` ties everything together: it drives the benchmark
loop through an adapter, collects predictions, optionally scores them
with an LLM-as-judge, aggregates metrics, and persists every artefact
to a timestamped run directory.

Usage (programmatic)::

    from benchmarks.longmemeval.benchmark import LongMemEvalBenchmark
    from memeval.loader import load_adapter_by_name
    from memeval.runner import EvalRunner, create_run_dir

    benchmark = LongMemEvalBenchmark()
    adapter   = load_adapter_by_name("simple_agent")
    dataset   = benchmark.load_dataset("oracle", limit=5)

    run_dir = create_run_dir("runs", adapter.name, benchmark.name, "oracle")
    runner  = EvalRunner(benchmark, adapter)
    metrics = runner.run_evaluation(dataset, run_dir)
"""

from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

from memeval.metrics import print_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Run-directory helper
# ---------------------------------------------------------------------------

def create_run_dir(
    base_dir: str | Path,
    system_name: str,
    benchmark_name: str,
    dataset_variant: str,
) -> Path:
    """Create a timestamped run directory.

    The directory name follows the pattern::

        <base_dir>/2025-06-28T14-30_simple_agent_longmemeval_oracle/

    Parent directories are created automatically.

    Parameters
    ----------
    base_dir:
        Root directory for all runs (typically ``"runs"``).
    system_name:
        Name of the memory system adapter.
    benchmark_name:
        Name of the benchmark.
    dataset_variant:
        Dataset variant identifier (e.g. ``"oracle"``).

    Returns
    -------
    Path
        The newly created directory (absolute path).
    """
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H-%M")
    dir_name = f"{timestamp}_{system_name}_{benchmark_name}_{dataset_variant}"
    run_dir = Path(base_dir).resolve() / dir_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "questions").mkdir(exist_ok=True)
    return run_dir


# ---------------------------------------------------------------------------
# EvalRunner
# ---------------------------------------------------------------------------

class EvalRunner:
    """Orchestrates a full evaluation run: ingest → answer → score → report.

    Parameters
    ----------
    benchmark:
        A benchmark instance (e.g. :class:`LongMemEvalBenchmark`).
    adapter:
        An initialised :class:`~memeval.types.MemorySystemAdapter`.
    judge_client:
        Optional ``openai.OpenAI`` or ``openai.AzureOpenAI`` client for
        LLM-as-judge scoring.  When *None*, scoring is skipped.
    judge_model:
        Model name to pass to the judge client.
    """

    def __init__(
        self,
        benchmark: Any,
        adapter: Any,
        judge_client: Any | None = None,
        judge_model: str | None = None,
    ) -> None:
        self.benchmark = benchmark
        self.adapter = adapter
        self.judge_client = judge_client
        self.judge_model = judge_model

    # -- Full evaluation run ------------------------------------------------

    def run_evaluation(
        self,
        dataset: list[dict[str, Any]],
        run_dir: str | Path,
    ) -> dict[str, Any]:
        """Run all questions through the adapter, score, and save results.

        For each question:

        1. Call ``benchmark.run_question(adapter, question)``
        2. Save per-question detail to ``run_dir/questions/<qid>.json``
        3. Collect prediction for scoring

        After all questions:

        4. Write ``predictions.jsonl``
        5. If a judge is configured, score and write ``eval_results.jsonl``
           and ``metrics.json``
        6. Print a summary to stdout

        Parameters
        ----------
        dataset:
            List of question instances (output of ``benchmark.load_dataset``).
        run_dir:
            Directory where all artefacts for this run are stored.

        Returns
        -------
        dict
            The aggregated metrics dict (empty if scoring was skipped).
        """
        run_dir = Path(run_dir)
        questions_dir = run_dir / "questions"
        questions_dir.mkdir(exist_ok=True)

        # ---- Persist run config ------------------------------------------
        run_config = {
            "system": self.adapter.name,
            "benchmark": self.benchmark.name,
            "dataset_size": len(dataset),
            "judge_model": self.judge_model,
            "started_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        _write_json(run_dir / "run_config.json", run_config)

        # ---- Per-question loop -------------------------------------------
        predictions: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for question in tqdm(dataset, desc="Evaluating"):
            qid = question.get("question_id", "unknown")
            try:
                result = self.benchmark.run_question(self.adapter, question)
                predictions.append(result)

                # Persist per-question detail
                _write_json(questions_dir / f"{qid}.json", result)

            except Exception:
                tb = traceback.format_exc()
                logger.error("Error on question %s:\n%s", qid, tb)
                errors.append({"question_id": qid, "traceback": tb})

        # ---- Write predictions.jsonl (LongMemEval-compatible) ------------
        predictions_path = run_dir / "predictions.jsonl"
        _write_jsonl(predictions_path, predictions)
        logger.info(
            "Wrote %d prediction(s) to %s", len(predictions), predictions_path
        )

        # ---- Write errors.log if any -------------------------------------
        if errors:
            errors_path = run_dir / "errors.log"
            with open(errors_path, "w", encoding="utf-8") as fh:
                for err in errors:
                    fh.write(f"=== {err['question_id']} ===\n")
                    fh.write(err["traceback"])
                    fh.write("\n")
            logger.warning(
                "%d question(s) failed — see %s", len(errors), errors_path
            )

        # ---- Score (optional) --------------------------------------------
        metrics: dict[str, Any] = {}
        if self.judge_client is not None and self.judge_model is not None:
            metrics = self._score_and_save(predictions, dataset, run_dir)
        else:
            logger.info(
                "No judge configured — skipping scoring.  "
                "Use `python run.py score` later to score predictions.jsonl."
            )

        # ---- Finalise config ---------------------------------------------
        run_config["finished_at"] = datetime.now(tz=timezone.utc).isoformat()
        run_config["total_predictions"] = len(predictions)
        run_config["total_errors"] = len(errors)
        _write_json(run_dir / "run_config.json", run_config)

        return metrics

    # -- Score an existing predictions file --------------------------------

    def score_file(
        self,
        input_path: str | Path,
        ref_data: list[dict[str, Any]],
        run_dir: str | Path,
    ) -> dict[str, Any]:
        """Score an existing predictions file (file-based mode).

        1. Load predictions from JSONL
        2. Score using the judge
        3. Write ``eval_results.jsonl`` and ``metrics.json``

        Parameters
        ----------
        input_path:
            Path to a ``predictions.jsonl`` file.
        ref_data:
            The reference dataset list.
        run_dir:
            Directory where scoring artefacts are written.

        Returns
        -------
        dict
            The aggregated metrics dict.

        Raises
        ------
        RuntimeError
            If no judge client / model is configured.
        """
        if self.judge_client is None or self.judge_model is None:
            raise RuntimeError(
                "Cannot score without a judge.  "
                "Pass --judge <name> to configure the LLM-as-judge."
            )

        input_path = Path(input_path)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        predictions = _read_jsonl(input_path)
        logger.info("Loaded %d prediction(s) from %s", len(predictions), input_path)

        return self._score_and_save(predictions, ref_data, run_dir)

    # -- Internal helpers ---------------------------------------------------

    def _score_and_save(
        self,
        predictions: list[dict[str, Any]],
        references: list[dict[str, Any]],
        run_dir: Path,
    ) -> dict[str, Any]:
        """Score predictions, aggregate metrics, persist, and print.

        Returns the aggregated metrics dict.
        """
        logger.info("Scoring %d prediction(s) with %s …", len(predictions), self.judge_model)

        scored = self.benchmark.score(
            predictions, references, self.judge_client, self.judge_model,
        )

        # Write eval_results.jsonl
        eval_path = run_dir / "eval_results.jsonl"
        _write_jsonl(eval_path, scored)
        logger.info("Wrote scored results to %s", eval_path)

        # Build efficiency data from predictions
        efficiency_data = _extract_efficiency_data(predictions)

        # Aggregate
        metrics = self.benchmark.aggregate(scored, references, efficiency_data)

        # Persist metrics.json
        _write_json(run_dir / "metrics.json", metrics)
        logger.info("Wrote metrics to %s", run_dir / "metrics.json")

        # Print human-readable summary
        print_metrics(metrics)

        return metrics


# ---------------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: Any) -> None:
    """Write *data* as pretty-printed JSON."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)


def _write_jsonl(path: Path, items: list[dict]) -> None:
    """Write one JSON object per line."""
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file and return a list of dicts."""
    items: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed line %d in %s: %s", line_no, path, exc)
    return items


def _extract_efficiency_data(
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract flat efficiency dicts from structured prediction records.

    Each prediction may contain ``ingest_metrics`` (a list of per-session
    :class:`IngestResult` dicts), ``answer_metrics`` (an :class:`AnswerResult`
    dict), and ``memory_stats`` (a :class:`MemoryStats` dict).

    For each prediction, this function produces one flat dict with:

    * ``total_ingest_time_ms`` — sum of all per-session ``ingest_time_ms``
    * ``answer_time_ms`` — from the answer metrics
    * ``memory_size`` — from the memory stats (or answer metrics)
    """
    efficiency: list[dict[str, Any]] = []

    for pred in predictions:
        row: dict[str, Any] = {}

        # Ingest timing — sum across sessions
        ingest_metrics = pred.get("ingest_metrics")
        if isinstance(ingest_metrics, list) and ingest_metrics:
            row["total_ingest_time_ms"] = sum(
                m.get("ingest_time_ms", 0.0) for m in ingest_metrics
            )
            row["num_sessions"] = len(ingest_metrics)

        # Answer timing
        answer_metrics = pred.get("answer_metrics")
        if isinstance(answer_metrics, dict):
            row["answer_time_ms"] = answer_metrics.get("answer_time_ms", 0.0)

        # Memory size — prefer memory_stats, fall back to answer_metrics
        stats = pred.get("memory_stats")
        if isinstance(stats, dict) and "memory_size" in stats:
            row["memory_size"] = stats["memory_size"]
        elif isinstance(answer_metrics, dict) and "memory_size" in answer_metrics:
            row["memory_size"] = answer_metrics["memory_size"]

        if row:
            efficiency.append(row)

    return efficiency if efficiency else []
