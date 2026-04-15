"""Metrics aggregation for MemEvalPlatform.

Consumes the scored output from :func:`memeval.scorer.score_predictions`
and computes per-type accuracy, task-averaged accuracy, overall accuracy,
abstention accuracy, and optional efficiency summaries.

The aggregation logic mirrors LongMemEval's ``print_qa_metrics.py`` so
that numbers are directly comparable.

Usage::

    from memeval.metrics import aggregate_metrics, print_metrics

    metrics = aggregate_metrics(scored, references)
    print_metrics(metrics)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# The canonical ordering used by LongMemEval's print_qa_metrics.py.
_TYPE_ORDER: list[str] = [
    "single-session-user",
    "single-session-preference",
    "single-session-assistant",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate_metrics(
    scored: list[dict[str, Any]],
    references: list[dict[str, Any]],
    efficiency_data: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute accuracy and efficiency metrics from scored predictions.

    Parameters
    ----------
    scored:
        Output of :func:`memeval.scorer.score_predictions`.  Each dict
        must have ``question_id`` and an ``autoeval_label`` sub-dict with
        a boolean ``label``.
    references:
        Raw dataset dicts, each with ``question_id`` and ``question_type``.
        Used to look up the task type for each scored entry.
    efficiency_data:
        Optional list of per-question dicts with timing / sizing fields
        such as ``ingest_time_ms``, ``answer_time_ms``, ``memory_size``.
        When provided, their means are included under the ``efficiency``
        key in the returned dict.

    Returns
    -------
    dict
        Structure::

            {
                "overall_accuracy": float,
                "task_averaged_accuracy": float,
                "abstention_accuracy": float,
                "per_type": {
                    "<type>": {"accuracy": float, "count": int},
                    ...
                },
                "efficiency": {
                    "<field>": float,  # mean across all questions
                    ...
                },
            }

        ``per_type`` contains an entry for every question type seen
        in the scored data (in the canonical LongMemEval order when
        possible).  ``efficiency`` is an empty dict when
        *efficiency_data* is ``None``.
    """
    ref_by_id: dict[str, dict[str, Any]] = {
        entry["question_id"]: entry for entry in references
    }

    # Buckets -----------------------------------------------------------
    type_to_scores: dict[str, list[int]] = {t: [] for t in _TYPE_ORDER}
    all_scores: list[int] = []
    abstention_scores: list[int] = []

    for entry in scored:
        qid: str = entry["question_id"]
        label_info = entry.get("autoeval_label")
        if label_info is None:
            # Entry was not scored (e.g. missing reference).
            continue

        score_val: int = 1 if label_info["label"] else 0

        ref = ref_by_id.get(qid)
        if ref is None:
            logger.warning(
                "Scored entry %s has no matching reference — skipping.", qid
            )
            continue

        qtype: str = ref["question_type"]

        # Ensure the bucket exists even for unexpected types.
        if qtype not in type_to_scores:
            type_to_scores[qtype] = []
        type_to_scores[qtype].append(score_val)

        all_scores.append(score_val)

        if "_abs" in qid:
            abstention_scores.append(score_val)

    # Per-type accuracy -------------------------------------------------
    per_type: dict[str, dict[str, Any]] = {}
    task_accuracies: list[float] = []

    # Iterate in canonical order first, then any extra types.
    seen: set[str] = set()
    ordered_types = list(_TYPE_ORDER)
    for t in type_to_scores:
        if t not in seen:
            if t not in ordered_types:
                ordered_types.append(t)
            seen.add(t)

    for t in ordered_types:
        scores = type_to_scores.get(t, [])
        if not scores:
            continue
        acc = float(np.mean(scores))
        per_type[t] = {"accuracy": round(acc, 4), "count": len(scores)}
        task_accuracies.append(acc)

    # Aggregate accuracy ------------------------------------------------
    overall_accuracy = round(float(np.mean(all_scores)), 4) if all_scores else 0.0
    task_averaged_accuracy = (
        round(float(np.mean(task_accuracies)), 4) if task_accuracies else 0.0
    )
    abstention_accuracy = (
        round(float(np.mean(abstention_scores)), 4) if abstention_scores else 0.0
    )

    # Efficiency --------------------------------------------------------
    efficiency: dict[str, Any] = {}
    if efficiency_data:
        efficiency = _aggregate_efficiency(efficiency_data)

    return {
        "overall_accuracy": overall_accuracy,
        "task_averaged_accuracy": task_averaged_accuracy,
        "abstention_accuracy": abstention_accuracy,
        "abstention_count": len(abstention_scores),
        "total_scored": len(all_scores),
        "per_type": per_type,
        "efficiency": efficiency,
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    """Pretty-print a metrics dict to stdout.

    The output format is designed to match LongMemEval's
    ``print_qa_metrics.py`` for easy visual comparison.
    """
    print("\nEvaluation results by task:")
    per_type = metrics.get("per_type", {})
    for task_type, info in per_type.items():
        print(f"\t{task_type}: {info['accuracy']} ({info['count']})")

    print(
        f"\nTask-averaged Accuracy: {metrics['task_averaged_accuracy']}"
    )
    print(f"Overall Accuracy: {metrics['overall_accuracy']}")
    print(
        f"Abstention Accuracy: {metrics['abstention_accuracy']}"
        f" ({metrics.get('abstention_count', '?')})"
    )

    efficiency = metrics.get("efficiency", {})
    if efficiency:
        print("\nEfficiency (averages):")
        for key, value in efficiency.items():
            if isinstance(value, float):
                print(f"\t{key}: {value:.2f}")
            else:
                print(f"\t{key}: {value}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _aggregate_efficiency(
    efficiency_data: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute mean of every numeric field across all entries."""
    if not efficiency_data:
        return {}

    # Collect all numeric keys.
    numeric_keys: set[str] = set()
    for entry in efficiency_data:
        for key, value in entry.items():
            if isinstance(value, (int, float)):
                numeric_keys.add(key)

    result: dict[str, Any] = {}
    for key in sorted(numeric_keys):
        values = [
            entry[key]
            for entry in efficiency_data
            if key in entry and isinstance(entry[key], (int, float))
        ]
        if values:
            result[key] = round(float(np.mean(values)), 2)

    return result
