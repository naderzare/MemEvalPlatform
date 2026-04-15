# MemEvalPlatform — Copilot Instructions

MemEvalPlatform is a plug-in evaluation framework for comparing AI agent memory systems on standardized benchmarks. It is in active early development (Design 0 — minimal viable platform).

---

## Architecture Overview

The platform has three layers:

1. **`memeval/`** — Core framework (never changes when adding systems or benchmarks)
2. **`benchmarks/`** — Evaluation method definitions (one module per benchmark)
3. **`systems/`** — Memory system adapters (one folder per system)

### Core Package (`memeval/`)

| Module | Purpose |
|--------|---------|
| `types.py` | The 4-method `MemorySystemAdapter` ABC + dataclasses: `IngestResult`, `AnswerResult`, `MemoryStats` |
| `llm_config.py` | Loads `llm_config.yaml`, resolves `${ENV_VAR}` placeholders lazily (only when a config is used), creates OpenAI/Azure clients via `create_llm_client()` |
| `loader.py` | Discovers adapters by name (`systems/<name>/adapter.py`) or by path (any `.py` file) using `importlib`. Finds the first concrete `MemorySystemAdapter` subclass. |
| `scorer.py` | LLM-as-judge scoring engine. Exact port of LongMemEval's `evaluate_qa.py` — 6 prompt templates with per-type leniency rules. Uses `backoff` for rate limit retry. |
| `metrics.py` | Aggregates scored results into per-type accuracy, task-averaged accuracy, overall accuracy, abstention accuracy, and optional efficiency means. |
| `runner.py` | `EvalRunner` class orchestrates: loop questions → save per-question JSON → write predictions.jsonl → optionally score → write metrics.json. Also `create_run_dir()` helper. |
| `http_adapter.py` | `HttpMemoryAdapter` — translates the 4-method interface to HTTP calls: `POST /reset`, `POST /ingest`, `POST /answer`, `GET /stats`. Uses `httpx`. |

### The 4-Method Adapter Interface

Every memory system implements exactly 4 abstract methods:

```
reset()                              → clear all memory
ingest_session(session, date)        → feed one conversation → IngestResult
answer(question, question_date)      → answer from memory → AnswerResult
get_memory_stats()                   → memory snapshot → MemoryStats
```

Plus optional lifecycle hooks: `setup(config)` and `teardown()`.

All result dataclasses have an `extra: dict` field for system-specific metadata.

### Benchmark Layer (`benchmarks/`)

Currently only LongMemEval. The benchmark class provides:
- `load_dataset(variant, limit)` — loads question instances from JSON
- `run_question(adapter, question)` — drives the adapter through the eval workflow
- `score(predictions, references, judge_client, judge_model)` — delegates to `memeval.scorer`
- `aggregate(scored, references, efficiency_data)` — delegates to `memeval.metrics`

### System Layer (`systems/`)

Two built-in examples:
- `simple_agent/` — Pure Python baseline. Same prompts as LongMemEval's SimpleMemoryAgent. Uses `create_llm_client()` for LLM access.
- `simple_agent_api/` — FastAPI HTTP wrapper around `simple_agent`. Demonstrates the HTTP integration path. Has a `/setup` endpoint for remote LLM configuration.

---

## CLI (`run.py`)

Three subcommands:
- `eval` — full pipeline: load adapter → load dataset → run questions → score → save
- `score` — score an existing predictions.jsonl file
- `list` — show available systems and benchmarks

System selection is mutually exclusive: `--system NAME` | `--system-path PATH` | `--system-url URL`.

The `--judge` flag is optional for `eval` — omit to skip scoring (just produce predictions.jsonl).

---

## LLM Configuration (`llm_config.yaml`)

Named entries, each with `driver` (azure/openai/openai_compatible) plus driver-specific fields. Values can reference env vars with `${VAR}` syntax. Env vars are resolved **lazily** — only when `create_llm_client()` is called for that specific config, so unused entries with missing env vars don't cause errors.

---

## Key Design Decisions

1. **4 methods only** — reset, ingest_session, answer, get_memory_stats. Minimal barrier to entry.
2. **No profile/session IDs** — there's only one "user" at a time. Reset clears everything.
3. **Lazy env var resolution** — `load_llm_configs()` returns raw dicts; `create_llm_client()` resolves.
4. **Per-question JSON files** in `runs/<id>/questions/` — easy debugging, crash-resilient.
5. **Error isolation** — one failed question doesn't crash the run.
6. **Scorer preserves LongMemEval's exact prompts** — results comparable to published papers.
7. **`extra: dict` on all result types** — extensibility without interface changes.
8. **Adapter discovery via `importlib`** — researchers point at their adapter.py from anywhere on disk.

---

## Coding Conventions

- Python >= 3.10
- `from __future__ import annotations` at top of every file
- Type hints on all public methods
- Docstrings (NumPy-style) on all public classes and functions
- `logging` module for messages (not `print`, except final metrics display)
- `dataclasses` for all data structures
- `abc.ABC` for base classes
- Line length ~100 (ruff configured)
- Imports: stdlib → third-party → project, separated by blank lines

---

## File Map

```
run.py                              CLI entry point (argparse, 3 subcommands)
test_llm.py                         LLM connectivity diagnostic
llm_config.yaml                     User's LLM credentials (gitignored)
pyproject.toml                      Package metadata + dependencies
memeval/__init__.py                 Re-exports core types
memeval/types.py                    MemorySystemAdapter ABC + IngestResult/AnswerResult/MemoryStats
memeval/llm_config.py               YAML loader + client factory
memeval/loader.py                   Adapter discovery (by name / by path)
memeval/scorer.py                   LLM-as-judge (6 prompt templates from LongMemEval)
memeval/metrics.py                  Accuracy aggregation (per-type, overall, abstention)
memeval/runner.py                   EvalRunner orchestrator + run dir management
memeval/http_adapter.py             HttpMemoryAdapter (4 methods → 4 HTTP calls)
benchmarks/longmemeval/benchmark.py LongMemEvalBenchmark (load, run, score, aggregate)
systems/simple_agent/adapter.py     SimpleAgentAdapter (flat list, LLM fact extraction)
systems/simple_agent_api/server.py  FastAPI server wrapping SimpleAgentAdapter
systems/simple_agent_api/adapter.py Thin HTTP adapter for the FastAPI server
```

---

## How to Extend

### Adding a new memory system
1. Create `systems/<name>/__init__.py` + `systems/<name>/adapter.py`
2. Implement `MemorySystemAdapter` subclass with the 4 methods
3. Run with `--system <name>`

### Adding a new benchmark
1. Create `benchmarks/<name>/__init__.py` + `benchmarks/<name>/benchmark.py`
2. Implement `load_dataset()`, `run_question()`, `score()`, `aggregate()`
3. Register in `run.py`'s `_BENCHMARKS` dict

### External adapter (code lives outside the project)
Use `--system-path /path/to/adapter.py` — the loader uses `importlib` to load it.

---

## Design Documents

- `DESIGN_0.md` — Current implementation design (what was built)
- `DESIGN.md` — Full future vision (13-operation API, capability levels, comparison tables)
- `FUTURE_REQUIREMENTS.md` — Features deferred from DESIGN.md for later implementation
- `old_design/` — Previous README and copilot instructions (archived)
