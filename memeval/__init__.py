"""MemEvalPlatform — core evaluation framework for AI agent memory systems."""

from memeval.types import (
    AnswerResult,
    IngestResult,
    MemoryStats,
    MemorySystemAdapter,
)

__all__ = [
    "MemorySystemAdapter",
    "IngestResult",
    "AnswerResult",
    "MemoryStats",
]
