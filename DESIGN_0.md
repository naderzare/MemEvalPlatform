# MemEvalPlatform — Design 0 (Minimal Viable Platform)

> The simplest version that actually works. One evaluation method (LongMemEval),
> 4-function adapter interface, two example agents, structured logging.
> Build this first, then grow toward the full DESIGN.md vision.

---

## 1. Core Idea

A researcher has a memory system. They want to evaluate it on LongMemEval.
They either:

1. **Write a Python class** with 4 methods → run one command → get results
2. **Run their system as a FastAPI server** → point our platform at it → get results
3. **Already have an output JSONL file** → run scoring only → get results

That is it. No Docker orchestration, no YAML endpoint mapping, no capability levels.

---

## 2. The 4-Function Interface

Every memory system adapter implements exactly 4 methods:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time


@dataclass
class IngestResult:
    """What happened during ingestion."""
    ingest_time_ms: float = 0.0     # How long ingestion took
    memory_size: int = 0            # Number of memory items after ingestion
    extra: dict = field(default_factory=dict)  # System-specific info


@dataclass
class AnswerResult:
    """What happened during answering."""
    answer: str = ""                # The answer text
    answer_time_ms: float = 0.0    # How long answering took
    memory_size: int = 0           # Memory items used/available
    extra: dict = field(default_factory=dict)


@dataclass
class MemoryStats:
    """Current state of the memory system."""
    memory_size: int = 0           # Number of memory items stored
    extra: dict = field(default_factory=dict)  # System-specific stats


class MemorySystemAdapter(ABC):
    """Base class. Implement these 4 methods to evaluate your memory system."""

    name: str = "unnamed"

    @abstractmethod
    def reset(self) -> None:
        """Clear ALL memory. Called between questions.
        After this, the system should be completely empty."""
        ...

    @abstractmethod
    def ingest_session(self, session: list[dict], date: str) -> IngestResult:
        """Feed one conversation session into memory.

        Args:
            session: List of turns. Each turn is {"role": "user"|"assistant", "content": "..."}.
            date: When this conversation happened (e.g. "2023/04/10 (Mon) 17:50").

        Returns:
            IngestResult with timing and memory state info.
        """
        ...

    @abstractmethod
    def answer(self, question: str, question_date: str) -> AnswerResult:
        """Answer a question using whatever is currently in memory.

        Args:
            question: The question text.
            question_date: The date from which the question is asked.

        Returns:
            AnswerResult with the answer and timing info.
        """
        ...

    @abstractmethod
    def get_memory_stats(self) -> MemoryStats:
        """Return current memory statistics.
        Called after all sessions are ingested, before answering."""
        ...
```

### Why This Shape

- **`reset()`** instead of `create_profile/delete_profile` — simpler. No IDs to track.
  Between each LongMemEval question, we call `reset()` and start fresh.
- **`ingest_session()`** takes the same format LongMemEval already uses — list of
  `{"role", "content"}` dicts. No transformation needed.
- **`answer()`** returns the answer plus timing. That is the core evaluation.
- **`get_memory_stats()`** tells us how big the memory grew. This is the efficiency
  metric that no other benchmark provides.
- **`IngestResult` / `AnswerResult`** carry timing automatically. The `extra` dict is
  a catch-all for system-specific info (e.g., AutoMem could put `llm_calls`, `schema_types`).

### No Profile ID, No Session ID

LongMemEval's actual workflow is: reset → ingest N sessions → answer → reset.
There is only ever one "user" at a time. We do not need multi-user isolation for
this evaluation. Keep it simple.

If a future benchmark needs multi-user support, we add `profile_id` parameters then.
The `extra` dict can carry session metadata if a system wants to track it internally.

---

## 3. LLM Configuration

A single YAML config file (`llm_config.yaml`) defines named LLM configurations.
Used for the judge model (scoring) and optionally by agents that need LLM access.

```yaml
# llm_config.yaml

# Each key is a name you can reference from CLI: --judge my_azure
# Value is everything needed to create an OpenAI-compatible client.

my_azure:
  driver: azure                              # "azure" | "openai" | "openai_compatible"
  api_key: "sk-..."                          # Or use env var: "${AZURE_OPENAI_API_KEY}"
  endpoint: "https://my-resource.openai.azure.com/"
  deployment: "gpt-4.1-mini"
  api_version: "2024-12-01-preview"

my_openai:
  driver: openai
  api_key: "${OPENAI_API_KEY}"               # Resolved from environment at runtime
  model: "gpt-4o"

local_llm:
  driver: openai_compatible                  # Any OpenAI-compatible server (vLLM, etc.)
  base_url: "http://localhost:8001/v1"
  api_key: "not-needed"
  model: "llama-3.1-70b-instruct"
```

### How It Works

1. Platform loads `llm_config.yaml` at startup
2. Values like `"${AZURE_OPENAI_API_KEY}"` are resolved from environment variables
3. CLI uses `--judge my_azure` to select which config to use for scoring
4. Systems that need LLM access can also reference configs: `--system-llm my_azure`

### Why a Config File Instead of Env Vars

- A researcher might have 3 different Azure endpoints (one for judge, one for agent, one for embedding)
- Env vars get messy with multiple LLMs; named configs are cleaner
- The config file is project-local, not global — different experiments can use different configs
- Sensitive values can still reference env vars with `${VAR_NAME}` syntax

---

## 4. Project Structure

```
MemEvalPlatform/
├── DESIGN.md                      # Full future vision
├── DESIGN_0.md                    # This file (minimal design)
├── README.md                      # User documentation
├── pyproject.toml                 # Dependencies
├── llm_config.yaml                # LLM configurations (gitignored, user creates)
├── llm_config.example.yaml        # Example config (committed)
│
├── memeval/                       # Core platform package
│   ├── __init__.py
│   ├── types.py                   # IngestResult, AnswerResult, MemoryStats, MemorySystemAdapter
│   ├── runner.py                  # The main evaluation loop
│   ├── scorer.py                  # LLM-as-judge (from LongMemEval)
│   ├── metrics.py                 # Aggregate accuracy per type, overall, abstention
│   ├── llm_config.py              # Load and resolve llm_config.yaml
│   ├── loader.py                  # Discover and load adapter classes from path
│   └── http_adapter.py            # Generic adapter that calls a FastAPI server
│
├── benchmarks/                    # Evaluation methods (one per benchmark)
│   ├── __init__.py
│   └── longmemeval/
│       ├── __init__.py
│       ├── benchmark.py           # Load dataset, define workflow, score, aggregate
│       └── data/
│           └── .gitkeep           # User downloads dataset here
│
├── systems/                       # Example memory systems
│   ├── __init__.py
│   ├── simple_agent/              # Function-based agent (pure Python)
│   │   ├── __init__.py
│   │   └── adapter.py             # SimpleAgentAdapter(MemorySystemAdapter)
│   │
│   └── simple_agent_api/          # FastAPI wrapper around simple_agent
│       ├── __init__.py
│       ├── server.py              # FastAPI app with 4 endpoints
│       └── adapter.py             # HttpSimpleAgentAdapter (calls the FastAPI server)
│
├── runs/                          # Output directory (one folder per run)
│   └── .gitkeep
│
└── run.py                         # CLI entry point
```

### Key Points

- **`memeval/`** is the platform core. Never changes when adding a new system or benchmark.
- **`benchmarks/`** is where evaluation methods live. Adding LoCoMo later = add `benchmarks/locomo/`.
- **`systems/`** is where example agents live. A researcher's own system can live ANYWHERE
  (see Section 5 for how external systems are loaded).
- **`runs/`** stores all output. Each run gets its own timestamped directory.

---

## 5. Agent Discovery (The Path Problem)

The user said: "I develop my system in a dir, now I want to bring it to this project."

### Solution: Two Ways to Specify a System

**Option A: Built-in system (lives in `systems/` folder)**
```bash
python run.py eval --system simple_agent --benchmark longmemeval --limit 5
```
The runner looks for `systems/simple_agent/adapter.py`, imports it, finds the
`MemorySystemAdapter` subclass.

**Option B: External system (lives anywhere on disk)**
```bash
python run.py eval --system-path "C:\my_research\my_memory\adapter.py" --benchmark longmemeval
```
The runner uses `importlib` to load the module from the given path, finds the
`MemorySystemAdapter` subclass.

**Option C: HTTP system (running as a server somewhere)**
```bash
python run.py eval --system-url "http://localhost:8000" --benchmark longmemeval
```
The runner uses the built-in `HttpMemoryAdapter` which translates the 4 methods
into HTTP calls to the server.

### How the Loader Works (`memeval/loader.py`)

```python
import importlib.util
import inspect
from pathlib import Path
from memeval.types import MemorySystemAdapter


def load_adapter_from_path(path: str) -> MemorySystemAdapter:
    """Load adapter from an arbitrary .py file path."""
    spec = importlib.util.spec_from_file_location("external_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Find the MemorySystemAdapter subclass in the module
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, MemorySystemAdapter) and obj is not MemorySystemAdapter:
            return obj()

    raise ValueError(f"No MemorySystemAdapter subclass found in {path}")


def load_adapter_by_name(name: str) -> MemorySystemAdapter:
    """Load adapter from systems/<name>/adapter.py."""
    path = Path(__file__).parent.parent / "systems" / name / "adapter.py"
    if not path.exists():
        raise FileNotFoundError(f"System '{name}' not found at {path}")
    return load_adapter_from_path(str(path))
```

### What This Means for a Researcher

A researcher developing their system at `C:\my_research\cool_memory\` just needs to:

1. Create one file: `adapter.py`
2. Import `MemorySystemAdapter` from memeval
3. Implement the 4 methods
4. Run: `python run.py eval --system-path "C:\my_research\cool_memory\adapter.py" ...`

They do NOT need to:
- Copy their code into the MemEvalPlatform project
- Restructure their project
- Register anything
- Write any configuration

---

## 6. The Two Example Agents

### Agent 1: `systems/simple_agent/` (Function-Based)

Direct Python implementation. Same logic as LongMemEval's SimpleMemoryAgent.

```python
# systems/simple_agent/adapter.py

import time
from memeval.types import MemorySystemAdapter, IngestResult, AnswerResult, MemoryStats


class SimpleAgentAdapter(MemorySystemAdapter):
    """LLM-based memory agent. Extracts facts from sessions, answers from facts."""

    name = "simple_agent"

    def __init__(self, llm_config: dict | None = None):
        self.memories: list[dict] = []
        self.client = None  # Initialized when setup is called with LLM config

    def setup(self, llm_config: dict) -> None:
        """Initialize the OpenAI client from LLM config."""
        # Create client based on driver type (azure/openai/openai_compatible)
        ...

    def reset(self) -> None:
        self.memories = []

    def ingest_session(self, session: list[dict], date: str) -> IngestResult:
        start = time.time()

        conversation_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in session
        )
        prompt = (
            f"The following is a past conversation that happened on {date}.\n\n"
            f"{conversation_text}\n\n"
            "Extract a concise list of facts about the user worth remembering.\n"
            "If nothing worth remembering, reply with: NOTHING\n"
            "Otherwise reply with a numbered list of short facts. Include dates."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=512,
        )
        result = response.choices[0].message.content.strip()

        if result.upper() != "NOTHING":
            self.memories.append({"date": date, "facts": result})

        elapsed = (time.time() - start) * 1000
        return IngestResult(
            ingest_time_ms=elapsed,
            memory_size=len(self.memories),
        )

    def answer(self, question: str, question_date: str) -> AnswerResult:
        start = time.time()

        if not self.memories:
            memory_block = "No memories stored."
        else:
            memory_block = "\n\n".join(
                f"[Session on {m['date']}]\n{m['facts']}" for m in self.memories
            )

        prompt = (
            f"You are a helpful assistant with memory of past conversations. "
            f"Today's date is {question_date}.\n\n"
            f"=== MEMORY ===\n{memory_block}\n\n"
            f"=== QUESTION ===\n{question}\n\n"
            "Answer based on your memory. If not in memory, say you don't know."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=256,
        )
        answer = response.choices[0].message.content.strip()
        elapsed = (time.time() - start) * 1000

        return AnswerResult(
            answer=answer,
            answer_time_ms=elapsed,
            memory_size=len(self.memories),
        )

    def get_memory_stats(self) -> MemoryStats:
        return MemoryStats(
            memory_size=len(self.memories),
            extra={
                "total_facts_text_length": sum(len(m["facts"]) for m in self.memories),
            },
        )
```

### Agent 2: `systems/simple_agent_api/` (FastAPI Wrapper)

A FastAPI server that wraps the function-based agent. Demonstrates the HTTP integration path.

**`systems/simple_agent_api/server.py`:**
```python
from fastapi import FastAPI
from pydantic import BaseModel

# Import the function-based agent
from systems.simple_agent.adapter import SimpleAgentAdapter

app = FastAPI(title="Simple Agent API")
agent = SimpleAgentAdapter()


class IngestRequest(BaseModel):
    session: list[dict]  # [{"role": "user", "content": "..."}]
    date: str


class AnswerRequest(BaseModel):
    question: str
    question_date: str


@app.post("/reset")
def reset():
    agent.reset()
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    result = agent.ingest_session(req.session, req.date)
    return {
        "status": "ok",
        "ingest_time_ms": result.ingest_time_ms,
        "memory_size": result.memory_size,
        "extra": result.extra,
    }


@app.post("/answer")
def answer(req: AnswerRequest):
    result = agent.answer(req.question, req.question_date)
    return {
        "answer": result.answer,
        "answer_time_ms": result.answer_time_ms,
        "memory_size": result.memory_size,
        "extra": result.extra,
    }


@app.get("/stats")
def stats():
    result = agent.get_memory_stats()
    return {
        "memory_size": result.memory_size,
        "extra": result.extra,
    }
```

**`systems/simple_agent_api/adapter.py`:**
This is the HTTP adapter — it calls the FastAPI server instead of running logic directly.
But we actually provide a generic one in `memeval/http_adapter.py` (see Section 7).

### HTTP Standard Endpoints

Any FastAPI-based memory system must expose these 4 endpoints:

| Method | Path | Request Body | Response |
|--------|------|-------------|----------|
| `POST` | `/reset` | — | `{"status": "ok"}` |
| `POST` | `/ingest` | `{"session": [...], "date": "..."}` | `{"status": "ok", "ingest_time_ms": ..., "memory_size": ..., "extra": {...}}` |
| `POST` | `/answer` | `{"question": "...", "question_date": "..."}` | `{"answer": "...", "answer_time_ms": ..., "memory_size": ..., "extra": {...}}` |
| `GET` | `/stats` | — | `{"memory_size": ..., "extra": {...}}` |

---

## 7. Generic HTTP Adapter

Built into the platform. Talks to any server implementing the 4 endpoints above.

```python
# memeval/http_adapter.py

import httpx
from memeval.types import MemorySystemAdapter, IngestResult, AnswerResult, MemoryStats


class HttpMemoryAdapter(MemorySystemAdapter):
    """Adapter that talks to a memory system running as an HTTP server."""

    name = "http"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.Client(timeout=300.0)

    def reset(self) -> None:
        resp = self.client.post(f"{self.base_url}/reset")
        resp.raise_for_status()

    def ingest_session(self, session: list[dict], date: str) -> IngestResult:
        resp = self.client.post(
            f"{self.base_url}/ingest",
            json={"session": session, "date": date},
        )
        resp.raise_for_status()
        data = resp.json()
        return IngestResult(
            ingest_time_ms=data.get("ingest_time_ms", 0.0),
            memory_size=data.get("memory_size", 0),
            extra=data.get("extra", {}),
        )

    def answer(self, question: str, question_date: str) -> AnswerResult:
        resp = self.client.post(
            f"{self.base_url}/answer",
            json={"question": question, "question_date": question_date},
        )
        resp.raise_for_status()
        data = resp.json()
        return AnswerResult(
            answer=data.get("answer", ""),
            answer_time_ms=data.get("answer_time_ms", 0.0),
            memory_size=data.get("memory_size", 0),
            extra=data.get("extra", {}),
        )

    def get_memory_stats(self) -> MemoryStats:
        resp = self.client.get(f"{self.base_url}/stats")
        resp.raise_for_status()
        data = resp.json()
        return MemoryStats(
            memory_size=data.get("memory_size", 0),
            extra=data.get("extra", {}),
        )
```

---

## 8. Evaluation Flow

### The Standard LongMemEval Workflow

```
Input: dataset JSON (500 questions), adapter (4 methods), judge config

For each question in dataset:
    ┌──────────────────────────────────────────────────────┐
    │ 1. adapter.reset()                                    │
    │    → Memory is empty                                  │
    │                                                       │
    │ 2. For each session in question.haystack_sessions:    │
    │        result = adapter.ingest_session(session, date) │
    │        → Log: ingest_time_ms, memory_size             │
    │                                                       │
    │ 3. stats = adapter.get_memory_stats()                 │
    │    → Log: final memory_size before answering          │
    │                                                       │
    │ 4. result = adapter.answer(question, question_date)   │
    │    → Log: answer, answer_time_ms                      │
    │                                                       │
    │ 5. Record everything to run log                       │
    └──────────────────────────────────────────────────────┘

After all questions:
    6. Score predictions using judge LLM (LLM-as-judge)
    7. Aggregate metrics (per-type accuracy, overall, abstention)
    8. Save everything to runs/<run_id>/
```

### File-Based Scoring (No Adapter Needed)

```bash
python run.py score \
    --input predictions.jsonl \
    --ref benchmarks/longmemeval/data/longmemeval_oracle.json \
    --judge my_azure
```

Just runs steps 6-8 on an existing predictions file.

---

## 9. Scorer Design

Extracted from LongMemEval's `evaluate_qa.py`. Preserves exact semantics.

### Prompt Templates (6 Types + Abstention)

| Question Type | Special Rule |
|---------------|-------------|
| `single-session-user` | Standard: yes if response contains correct answer |
| `single-session-assistant` | Standard (same template) |
| `multi-session` | Standard (same template) |
| `temporal-reasoning` | Standard + off-by-one day errors are OK |
| `knowledge-update` | Old answer OK if updated answer also present |
| `single-session-preference` | Partial rubric match OK |
| Abstention (`_abs` suffix) | "I don't know" is correct |

### Judge Client Creation

Uses the LLM config (Section 3) to create the appropriate client:

```python
def create_judge_client(llm_config: dict):
    driver = llm_config["driver"]
    if driver == "azure":
        return AzureOpenAI(
            azure_endpoint=llm_config["endpoint"],
            api_key=resolve_env(llm_config["api_key"]),
            api_version=llm_config.get("api_version", "2024-12-01-preview"),
            azure_deployment=llm_config["deployment"],
        )
    elif driver == "openai":
        return OpenAI(api_key=resolve_env(llm_config["api_key"]))
    elif driver == "openai_compatible":
        return OpenAI(
            api_key=llm_config.get("api_key", "not-needed"),
            base_url=llm_config["base_url"],
        )
```

### Metrics Aggregation

From LongMemEval's `print_qa_metrics.py`:

```python
{
    "overall_accuracy": 0.75,
    "task_averaged_accuracy": 0.73,
    "abstention_accuracy": 0.60,
    "per_type": {
        "single-session-user": {"accuracy": 0.85, "count": 100},
        "single-session-assistant": {"accuracy": 0.80, "count": 50},
        "single-session-preference": {"accuracy": 0.77, "count": 30},
        "multi-session": {"accuracy": 0.70, "count": 120},
        "temporal-reasoning": {"accuracy": 0.65, "count": 100},
        "knowledge-update": {"accuracy": 0.80, "count": 100},
    },
    "efficiency": {
        "avg_ingest_time_ms": 5500.0,
        "avg_answer_time_ms": 1200.0,
        "avg_memory_size": 4.2,
    },
}
```

---

## 10. Structured Logging (Runs Directory)

Every evaluation run creates a directory under `runs/`:

```
runs/
  2025-06-28T14-30_simple_agent_longmemeval_oracle/
  │
  ├── run_config.json              # Full configuration snapshot
  │   {
  │     "system": "simple_agent",
  │     "benchmark": "longmemeval",
  │     "dataset": "oracle",
  │     "judge": "my_azure",
  │     "limit": 20,
  │     "timestamp": "2025-06-28T14:30:00",
  │     "system_adapter_path": "systems/simple_agent/adapter.py"
  │   }
  │
  ├── predictions.jsonl            # Raw predictions (compatible with LongMemEval)
  │   {"question_id": "gpt4_2655b836", "hypothesis": "The user's car was a Honda."}
  │   ...
  │
  ├── eval_results.jsonl           # Scored predictions
  │   {"question_id": "...", "hypothesis": "...", "autoeval_label": {"model": "gpt-4.1-mini", "label": true}}
  │   ...
  │
  ├── metrics.json                 # Aggregated metrics (quality + efficiency)
  │
  ├── questions/                   # Per-question detailed logs
  │   ├── gpt4_2655b836.json      # One file per question
  │   │   {
  │   │     "question_id": "gpt4_2655b836",
  │   │     "question_type": "single-session-user",
  │   │     "question": "What was the user's first car?",
  │   │     "ground_truth": "Honda Civic",
  │   │     "hypothesis": "The user's car was a Honda Civic.",
  │   │     "sessions_ingested": 5,
  │   │     "ingest_results": [
  │   │       {"session_index": 0, "date": "2023/01/15", "ingest_time_ms": 1200, "memory_size": 1},
  │   │       {"session_index": 1, "date": "2023/02/20", "ingest_time_ms": 980, "memory_size": 2},
  │   │       ...
  │   │     ],
  │   │     "memory_stats_before_answer": {"memory_size": 5, "extra": {}},
  │   │     "answer_result": {"answer": "Honda Civic", "answer_time_ms": 850, "memory_size": 5},
  │   │     "eval_label": true,
  │   │     "total_ingest_time_ms": 5200,
  │   │     "total_time_ms": 6050
  │   │   }
  │   ├── gpt4_3a7c9f12.json
  │   └── ...
  │
  └── run.log                      # Plain text log (progress, errors, warnings)
```

### Why Per-Question Files

- Easy to inspect one question without parsing a huge JSONL
- Easy to debug: "question X failed — open `questions/X.json` and see everything"
- Can be loaded selectively for analysis
- If the run crashes at question 300, you already have 299 question files saved

### The `predictions.jsonl` Is LongMemEval-Compatible

You can take `predictions.jsonl` from any run and feed it directly to LongMemEval's
`evaluate_qa.py` — the format is identical: `{"question_id": ..., "hypothesis": ...}`.

---

## 11. CLI Design

One entry point: `run.py` with subcommands.

### `eval` — Full Evaluation (Adapter-Based)

```bash
# Function-based agent (built-in)
python run.py eval \
    --system simple_agent \
    --benchmark longmemeval \
    --dataset oracle \
    --judge my_azure \
    --limit 20

# Function-based agent (external path)
python run.py eval \
    --system-path "C:\my_research\my_memory\adapter.py" \
    --benchmark longmemeval \
    --dataset oracle \
    --judge my_azure

# HTTP-based agent
python run.py eval \
    --system-url "http://localhost:8000" \
    --benchmark longmemeval \
    --dataset oracle \
    --judge my_azure

# Agent needs its own LLM (e.g., simple_agent uses LLM for extraction)
python run.py eval \
    --system simple_agent \
    --system-llm my_azure \
    --benchmark longmemeval \
    --dataset oracle \
    --judge my_azure
```

### `score` — Score Existing Predictions (File-Based)

```bash
python run.py score \
    --input predictions.jsonl \
    --ref benchmarks/longmemeval/data/longmemeval_oracle.json \
    --judge my_azure
```

### `list` — Show Available Systems and Benchmarks

```bash
python run.py list
# Output:
# Systems (built-in):
#   simple_agent       — LLM-based fact extraction agent
#   simple_agent_api   — FastAPI wrapper around simple_agent
#
# Benchmarks:
#   longmemeval        — LongMemEval (500 questions, 6 types)
#     Datasets: oracle, s, m
```

### CLI Arguments Summary

| Argument | Description | Required |
|----------|-------------|----------|
| `--system NAME` | Built-in system name (looks in `systems/NAME/`) | One of these three |
| `--system-path PATH` | Path to external adapter.py file | is required |
| `--system-url URL` | URL of running HTTP system | for `eval` |
| `--system-llm NAME` | LLM config name for the system (from llm_config.yaml) | Optional |
| `--benchmark NAME` | Benchmark name (e.g., `longmemeval`) | Yes |
| `--dataset VARIANT` | Dataset variant (e.g., `oracle`, `s`, `m`) | Yes |
| `--judge NAME` | LLM config name for the judge (from llm_config.yaml) | Yes |
| `--limit N` | Only process first N questions | Optional |
| `--config PATH` | Path to llm_config.yaml (default: `./llm_config.yaml`) | Optional |
| `--run-name NAME` | Custom name for this run (default: auto-generated) | Optional |

---

## 12. Benchmark Plugin Pattern

Each benchmark is a module under `benchmarks/`. For Design 0, we only implement
LongMemEval. But the structure allows adding more later.

```python
# benchmarks/longmemeval/benchmark.py

class LongMemEvalBenchmark:
    """LongMemEval benchmark — 500 questions, 6 types, LLM-as-judge scoring."""

    name = "longmemeval"
    supported_datasets = ["oracle", "s", "m"]

    def load_dataset(self, variant: str = "oracle", limit: int | None = None) -> list[dict]:
        """Load the raw dataset JSON.

        Returns list of question instances, each with:
            question_id, question_type, question, answer, question_date,
            haystack_sessions, haystack_dates, haystack_session_ids,
            answer_session_ids
        """
        path = Path(__file__).parent / "data" / f"longmemeval_{variant}.json"
        with open(path) as f:
            data = json.load(f)
        if limit:
            data = data[:limit]
        return data

    def run_question(self, adapter, question: dict) -> dict:
        """Run one question through the adapter. Returns detailed result dict."""
        adapter.reset()

        ingest_results = []
        for i, (session, date) in enumerate(
            zip(question["haystack_sessions"], question["haystack_dates"])
        ):
            result = adapter.ingest_session(session, date)
            ingest_results.append({
                "session_index": i,
                "date": date,
                "ingest_time_ms": result.ingest_time_ms,
                "memory_size": result.memory_size,
                "extra": result.extra,
            })

        stats = adapter.get_memory_stats()
        answer_result = adapter.answer(question["question"], question["question_date"])

        return {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "question": question["question"],
            "ground_truth": question["answer"],
            "hypothesis": answer_result.answer,
            "ingest_results": ingest_results,
            "memory_stats_before_answer": {
                "memory_size": stats.memory_size,
                "extra": stats.extra,
            },
            "answer_result": {
                "answer": answer_result.answer,
                "answer_time_ms": answer_result.answer_time_ms,
                "memory_size": answer_result.memory_size,
                "extra": answer_result.extra,
            },
            "sessions_ingested": len(ingest_results),
            "total_ingest_time_ms": sum(r["ingest_time_ms"] for r in ingest_results),
        }

    def score(self, predictions, references, judge_client, judge_model) -> list[dict]:
        """Score predictions using LLM-as-judge. Returns scored entries."""
        # Uses memeval.scorer internally
        ...

    def aggregate(self, scored: list[dict], questions: list[dict]) -> dict:
        """Compute per-type accuracy, overall, abstention, efficiency."""
        # Uses memeval.metrics internally
        ...
```

### Adding a New Benchmark Later

1. Create `benchmarks/my_benchmark/benchmark.py`
2. Implement `load_dataset()`, `run_question()`, `score()`, `aggregate()`
3. Register in `benchmarks/__init__.py`
4. Done — `python run.py eval --benchmark my_benchmark` works

The key insight: the **adapter interface (4 methods) does not change** when you add a
benchmark. The benchmark defines how to CALL those 4 methods (how many sessions, what
order, what to measure). The adapter just implements them.

---

## 13. How `setup()` Works for Agents That Need LLM

Some agents (like `simple_agent`) need an LLM to do their work. The runner passes
the LLM config to the adapter:

```python
# In the runner
adapter = load_adapter(args.system)

# If --system-llm was specified, pass that config to the adapter
if args.system_llm:
    llm_config = load_llm_config(args.config)[args.system_llm]
    adapter.setup(llm_config)
```

The adapter's `setup()` method creates its LLM client from the config dict.
This means the adapter does NOT hardcode API keys or endpoints — they come from
the shared `llm_config.yaml`.

If `--system-llm` is not specified and the adapter needs it, the adapter should
fall back to environment variables or raise a clear error.

---

## 14. Dependencies

Minimal. Only what the platform core needs.

```toml
[project]
name = "memeval-platform"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "openai>=1.30.0",       # LLM judge + simple_agent
    "httpx>=0.27.0",        # HTTP adapter
    "tqdm>=4.66.0",         # Progress bars
    "pyyaml>=6.0",          # Config file
    "numpy>=1.24.0",        # Metrics
    "python-dotenv>=1.0.0", # Env var resolution
    "backoff>=2.2.0",       # Rate limit retry
]

[project.optional-dependencies]
api = [
    "fastapi>=0.100.0",    # For simple_agent_api example
    "uvicorn>=0.20.0",
]
```

---

## 15. Implementation Order

### Step 1: Types + Adapter ABC
- `memeval/__init__.py`
- `memeval/types.py` — `IngestResult`, `AnswerResult`, `MemoryStats`, `MemorySystemAdapter`

### Step 2: LLM Config
- `memeval/llm_config.py` — load YAML, resolve `${ENV_VAR}` placeholders
- `llm_config.example.yaml`

### Step 3: Scorer
- `memeval/scorer.py` — extract from LongMemEval's `evaluate_qa.py`
- `memeval/metrics.py` — aggregate accuracy by type

### Step 4: LongMemEval Benchmark
- `benchmarks/longmemeval/benchmark.py` — load dataset, `run_question()`, `score()`, `aggregate()`

### Step 5: Simple Agent Adapter
- `systems/simple_agent/adapter.py`

### Step 6: Runner + CLI
- `memeval/runner.py` — orchestrate: load → run → score → save
- `memeval/loader.py` — discover/import adapters
- `run.py` — argparse CLI

### Step 7: Logging
- Write per-question JSON, predictions.jsonl, metrics.json to `runs/<id>/`

### Step 8: HTTP Adapter + FastAPI Agent
- `memeval/http_adapter.py`
- `systems/simple_agent_api/server.py`
- `systems/simple_agent_api/adapter.py` (thin wrapper using http_adapter)

### Step 9: Score-Only Mode
- Add `score` subcommand to `run.py`

### Milestone: Everything Works
```bash
# Full eval
python run.py eval --system simple_agent --benchmark longmemeval --dataset oracle --judge my_azure --limit 5

# Score existing file
python run.py score --input predictions.jsonl --ref data/longmemeval_oracle.json --judge my_azure

# HTTP eval
uvicorn systems.simple_agent_api.server:app --port 8000
python run.py eval --system-url http://localhost:8000 --benchmark longmemeval --dataset oracle --judge my_azure --limit 5
```

---

## 16. What We Defer to Later (DESIGN.md Scope)

| Feature | Why Defer |
|---------|-----------|
| Profile ID / Session ID | Not needed for LongMemEval basic eval |
| 13-operation API | 4 methods are enough for now |
| Capability levels | Just try/except on optional methods |
| Docker auto-start | Researcher can start their server manually |
| Comparison tables | Focus on single-system eval first |
| Multiple benchmarks | LongMemEval only for now |
| Message-level ingestion | Session-level is the standard |
| Retrieval-only mode | Answer mode is the priority |
| LaTeX/CSV export | JSON + console output for now |

Each of these is a clean addition that does not require changing the 4-method interface
or the core evaluation loop. The design is extensible by construction.

---

## 17. Key Design Decisions Summary

| Decision | Rationale |
|----------|-----------|
| 4 methods only | Matches LongMemEval's actual needs. Lower barrier. |
| `reset()` not `create/delete profile` | Simpler. One user at a time. |
| Named LLM configs in YAML | Cleaner than env vars when multiple LLMs needed. |
| `importlib` for external adapters | Researcher points at their adapter.py, no copy needed. |
| Per-question JSON files in `runs/` | Easy to inspect, debug, survive crashes. |
| HTTP standard is 4 endpoints | Same 4 methods, just over HTTP. Trivial to implement. |
| Scorer preserves LongMemEval exactly | Results comparable to published papers. |
| `extra: dict` on all result types | Future-proof without changing the interface. |
| Benchmarks define their own workflow | New benchmarks can call the 4 methods differently. |
