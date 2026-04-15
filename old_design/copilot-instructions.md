# MemEvalPlatform — Copilot Instructions

MemEvalPlatform is a plug-in evaluation framework for comparing AI agent memory systems on standardized benchmarks. It is in the early stages of development.

## Project Goal

Build an independent experimental platform where any memory system can be evaluated by creating a folder under `systems/`, implementing an adapter against a standardized 13-operation API, and running one command. The platform produces paper-quality comparison tables showing both quality (accuracy per question type, retrieval recall) and efficiency (ingest time, storage size, LLM calls) metrics.

## Architecture

- **Standardized API:** 13 operations in 4 groups (Identity Management, Data Ingestion at 3 granularity levels, Retrieval & Answering, System Management). See README.md for full API spec.
- **Capability Levels:** Level 1 (Basic, 5 ops) → Level 2 (Retrieval-Aware, 7 ops) → Level 3 (Message-Granular, 9 ops) → Level 4 (Full, 13 ops). Each benchmark declares its minimum level.
- **Two adapter modes:** Python (in-process) and HTTP (REST API for Docker-isolated systems with conflicting dependencies)
- **Plug-in folders:** `systems/<name>/adapter.py` + `config.yaml` per memory system
- **Benchmark modules:** `benchmarks/<name>/benchmark.py` per benchmark
- **Evaluation modes:** `session` (whole session ingestion), `message` (turn-by-turn), `retrieve` (retrieval-only metrics)
- **Core package:** `memeval/` contains base classes, workflows, runner, HTTP adapter, scoring, metrics, comparison, reporting

## Key Design Principles

1. Platform dependencies are minimal (httpx, tqdm, pyyaml, numpy, openai for scoring)
2. Memory systems manage their own dependencies (in Docker or separate venvs)
3. Every adapter implements `MemorySystemAdapter` from `memeval/base.py`
4. Every benchmark implements `Benchmark` from `benchmarks/base.py`
5. Results are self-contained per run in `results/<timestamp>_<system>_<benchmark>/`

## What Exists in Neighboring Repos

- **AutoMem** (`../AutoMem/`) — Complex memory backend. Has `benchmarks/run_longmemeval.py` (572 lines, AutoMem-only, no scoring). Uses `/memory/save` and `/retrieval/search/text` APIs.
- **LongMemEval** (`../LongMemEval/`) — Primary benchmark. 500 questions, 6 types, scoring at `src/evaluation/evaluate_qa.py`, simple agent at `src/simple_agent/memory_agent.py`.
- **AutoMemFrontendDemo** (`../AutoMemFrontendDemo/`) — Chat UI layer. Not relevant for evaluation.

## Implementation Status

See `.github/instructions/initial-implementation.instructions.md` for the full phased implementation blueprint with code examples, API mappings, and file creation order.

## Coding Conventions

- Python >= 3.10
- Use `dataclasses` for all data structures
- Use `abc.ABC` for base classes
- Use `httpx` for HTTP calls (async-capable)
- Use `argparse` for CLI
- Use `pyyaml` for config
- Line length: 100
- Formatter: ruff or black
- Type hints on all public methods
- Docstrings on all public classes and methods
