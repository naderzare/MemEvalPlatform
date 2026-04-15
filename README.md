# MemEvalPlatform

A plug-in evaluation framework for comparing AI agent memory systems on standardized benchmarks.

One command evaluates any memory system on LongMemEval. Three ways to integrate: write a Python class, run an HTTP server, or just hand us a predictions file.

---

## Quick Start

```bash
# 1. Install
cd MemEvalPlatform
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e .

# 2. Configure LLM credentials
cp llm_config.example.yaml llm_config.yaml
# Edit llm_config.yaml — fill in your Azure/OpenAI keys

# 3. Download dataset
# Place longmemeval_oracle.json in benchmarks/longmemeval/data/
# From: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/

# 4. Test your LLM connection
python test_llm.py my_azure

# 5. Run evaluation (5 questions)
python run.py eval --system simple_agent --system-llm my_azure \
    --benchmark longmemeval --dataset oracle --judge my_azure --limit 5

# 6. Or just score an existing predictions file
python run.py score --input predictions.jsonl \
    --ref benchmarks/longmemeval/data/longmemeval_oracle.json --judge my_azure
```

---

## How It Works

### The 4-Function Interface

Every memory system implements exactly 4 methods:

```python
from memeval.types import MemorySystemAdapter, IngestResult, AnswerResult, MemoryStats

class MyMemorySystem(MemorySystemAdapter):
    name = "my_system"

    def reset(self) -> None:
        """Clear all memory. Called between questions."""

    def ingest_session(self, session: list[dict], date: str) -> IngestResult:
        """Feed one conversation session into memory.
        session = [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """

    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Answer a question from whatever is in memory."""

    def get_memory_stats(self) -> MemoryStats:
        """How big is memory right now?"""
```

### Evaluation Loop

For each LongMemEval question:
1. `reset()` — fresh start
2. `ingest_session()` x N — feed all conversation sessions
3. `get_memory_stats()` — snapshot memory size
4. `answer()` — answer the question
5. LLM-as-judge scores the answer

### Three Integration Modes

| Mode | You Provide | Command |
|------|------------|---------|
| **Python class** | `adapter.py` with 4 methods | `--system my_system` or `--system-path path/to/adapter.py` |
| **HTTP server** | FastAPI with 4 endpoints | `--system-url http://localhost:8000` |
| **File only** | predictions JSONL | `run.py score --input file.jsonl` |

---

## LLM Configuration

All LLM credentials live in `llm_config.yaml` (not committed — gitignored):

```yaml
my_azure:
  driver: azure                          # azure | openai | openai_compatible
  api_key: "${AZURE_OPENAI_API_KEY}"     # resolved from env vars
  endpoint: "${AZURE_OPENAI_ENDPOINT}"
  deployment: "gpt-4.1-mini"
  api_version: "2024-12-01-preview"

my_openai:
  driver: openai
  api_key: "${OPENAI_API_KEY}"
  model: "gpt-4o"

local_llm:
  driver: openai_compatible
  base_url: "http://localhost:8001/v1"
  api_key: "not-needed"
  model: "llama-3.1-70b-instruct"
```

Reference configs by name in CLI: `--judge my_azure`, `--system-llm my_azure`.

---

## CLI Reference

### `eval` — Full Evaluation

```bash
python run.py eval \
    --system simple_agent \           # built-in system name
    --system-llm my_azure \           # LLM config for the system
    --benchmark longmemeval \         # benchmark to run
    --dataset oracle \                # dataset variant: oracle | s | m
    --judge my_azure \                # LLM config for scoring (optional)
    --limit 20                        # first N questions only (optional)
```

System selection (pick one):
- `--system NAME` — built-in, from `systems/NAME/adapter.py`
- `--system-path PATH` — any adapter.py on disk
- `--system-url URL` — HTTP server

### `score` — Score Existing Predictions

```bash
python run.py score \
    --input predictions.jsonl \
    --ref benchmarks/longmemeval/data/longmemeval_oracle.json \
    --judge my_azure
```

### `list` — Show Available Systems and Benchmarks

```bash
python run.py list
```

---

## Output

Each run creates a timestamped directory under `runs/`:

```
runs/2025-06-28T14-30_simple_agent_longmemeval_oracle/
├── run_config.json        # settings snapshot
├── predictions.jsonl      # raw answers (LongMemEval-compatible)
├── eval_results.jsonl     # scored answers
├── metrics.json           # accuracy per type + efficiency
├── questions/             # per-question detail files
│   ├── gpt4_2655b836.json
│   └── ...
├── errors.log             # any failures
└── run.log                # full debug log
```

---

## How to Add a New Memory System

### Option A: Python Class (Simplest)

1. Create `systems/my_system/adapter.py`:

```python
from memeval.types import MemorySystemAdapter, IngestResult, AnswerResult, MemoryStats

class MySystemAdapter(MemorySystemAdapter):
    name = "my_system"

    def setup(self, config=None):
        # Initialize your system (LLM clients, DB, etc.)
        ...

    def reset(self):
        # Clear all memory
        ...

    def ingest_session(self, session, date):
        # Process a conversation session
        return IngestResult(ingest_time_ms=..., memory_size=...)

    def answer(self, question, question_date):
        # Answer from memory
        return AnswerResult(answer="...", answer_time_ms=...)

    def get_memory_stats(self):
        return MemoryStats(memory_size=...)
```

2. Create `systems/my_system/__init__.py` (empty file)
3. Run: `python run.py eval --system my_system --benchmark longmemeval --dataset oracle`

### Option B: External Adapter (Your Code Lives Elsewhere)

Write an `adapter.py` anywhere on your machine. Run:

```bash
python run.py eval --system-path "C:\my_research\adapter.py" \
    --system-llm my_azure --benchmark longmemeval --dataset oracle
```

### Option C: HTTP Server

Expose 4 endpoints:

| Endpoint | Method | Body | Response |
|----------|--------|------|----------|
| `/reset` | POST | — | `{"status": "ok"}` |
| `/ingest` | POST | `{"session": [...], "date": "..."}` | `{"ingest_time_ms": ..., "memory_size": ...}` |
| `/answer` | POST | `{"question": "...", "question_date": "..."}` | `{"answer": "...", "answer_time_ms": ...}` |
| `/stats` | GET | — | `{"memory_size": ...}` |

Run: `python run.py eval --system-url http://localhost:8000 --benchmark longmemeval --dataset oracle`

See `systems/simple_agent_api/` for a working FastAPI example.

---

## How to Add a New Benchmark

1. Create `benchmarks/my_benchmark/benchmark.py`:

```python
class MyBenchmark:
    name = "my_benchmark"

    def load_dataset(self, variant="default", limit=None):
        # Return list of question dicts
        ...

    def run_question(self, adapter, question):
        # Drive the adapter through your evaluation workflow
        adapter.reset()
        # ... ingest, answer, collect metrics ...
        return {"question_id": ..., "hypothesis": ..., ...}

    def score(self, predictions, references, judge_client, judge_model):
        # Score predictions using LLM-as-judge
        ...

    def aggregate(self, scored, references, efficiency_data=None):
        # Compute summary metrics
        ...
```

2. Register in `run.py`:
```python
_BENCHMARKS = {
    "longmemeval": LongMemEvalBenchmark(),
    "my_benchmark": MyBenchmark(),  # add here
}
```

---

## Project Structure

```
MemEvalPlatform/
├── run.py                          # CLI entry point
├── test_llm.py                     # LLM connectivity test
├── llm_config.yaml                 # Your LLM credentials (gitignored)
├── memeval/                        # Core platform
│   ├── types.py                    # 4-method adapter ABC + data types
│   ├── llm_config.py               # YAML config loader
│   ├── loader.py                   # Adapter discovery (by name / path)
│   ├── scorer.py                   # LLM-as-judge scoring engine
│   ├── metrics.py                  # Accuracy aggregation
│   ├── runner.py                   # Evaluation orchestrator
│   └── http_adapter.py             # Generic HTTP → adapter bridge
├── benchmarks/longmemeval/         # LongMemEval benchmark
│   └── benchmark.py
├── systems/                        # Memory system adapters
│   ├── simple_agent/               # Pure Python baseline
│   └── simple_agent_api/           # FastAPI HTTP example
└── runs/                           # Evaluation output
```

---

## Metrics

### Quality (from LLM-as-judge)
- Per-type accuracy (6 question types)
- Task-averaged accuracy
- Overall accuracy
- Abstention accuracy

### Efficiency (from adapter)
- Ingest time per question
- Answer time per question
- Memory size (items stored)
- Custom metrics via `extra` dict

---

## Requirements

- Python >= 3.10
- Dependencies: `openai`, `httpx`, `tqdm`, `pyyaml`, `numpy`, `python-dotenv`, `backoff`
- Optional (for HTTP agent example): `fastapi`, `uvicorn` — install with `pip install -e ".[api]"`
