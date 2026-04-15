# MemEvalPlatform

A plug-in evaluation framework for comparing AI agent memory systems on standardized benchmarks.

---

## The Problem

Researchers and engineers building long-term memory systems for AI agents lack a unified way to compare their systems against each other. Today:

- Each memory system (AutoMem, MemPalace, etc.) has its own ad-hoc benchmark harness
- There is no standardized interface — every system uses different APIs, formats, and conventions
- Running multiple memory systems on one machine is often impossible due to **dependency conflicts** (one system needs `torch 2.3`, another needs `torch 2.1`; one requires `sqlalchemy>=2.0`, another requires `<2.0`)
- Evaluation scripts produce raw JSONL files that require manual post-processing to get comparison tables
- No existing benchmark measures **efficiency** (storage size, ingestion time, LLM call count) — only answer quality
- There are no paper-ready comparison tables that a researcher can directly use in a publication

## The Solution

MemEvalPlatform provides:

1. **A comprehensive standardized memory system API** — 13 operations covering identity management, multi-granularity ingestion (message-level, session-level, document-level), retrieval, question answering, and system management. Each benchmark declares which subset of the API it requires.

2. **Two integration modes:**
   - **HTTP Adapter** — the memory system runs in its own Docker container with its own dependencies; the platform talks to it via REST API. **This solves dependency conflicts completely.**
   - **Python Adapter** — for lightweight systems that can share the platform's Python environment, import and call directly. Simpler, faster, no Docker needed.

3. **A plug-in folder pattern** — drop a new memory system into `systems/<name>/`, implement one adapter file, and the platform can evaluate it alongside all other systems.

4. **Integrated scoring** — benchmarks (LongMemEval, etc.) are built into the platform. One command runs ingest → query → score → metrics.

5. **Comparison tables** — one command generates paper-quality comparison tables across all evaluated systems.

6. **Efficiency metrics** — measures not just answer quality, but ingestion time, storage size, LLM call count, and retrieval latency per question.

---

## Standardized Memory System API

The API defines **everything a memory system can do**. Not every system needs to implement all operations — each benchmark declares which operations it requires (see [Capability Levels](#capability-levels)).

### The 13 Operations

Organized into four groups:

#### Group 1: Identity & Session Management

| # | Operation | Description |
|---|-----------|-------------|
| 1 | **`create_profile`** | Create a user/subject profile. A profile is the top-level namespace — all memories for one "person" live under one profile. Returns `profile_id`. |
| 2 | **`create_session`** | Start a new conversation session within a profile. A profile can have many sessions (like a user having many conversations over time). Returns `session_id`. |
| 3 | **`delete_session`** | Delete a single session and its memories from a profile. |
| 4 | **`delete_profile`** | Delete an entire profile and ALL its memories across all sessions. This is the hard reset for one user. |

**Why these matter:** LongMemEval needs profile-level isolation between questions. Future benchmarks may test session deletion (can the system forget a specific conversation?), or cross-profile queries.

#### Group 2: Data Ingestion (Three Granularity Levels)

| # | Operation | Description |
|---|-----------|-------------|
| 5 | **`ingest_message`** | Ingest a **single message** (one turn) into a session. The message has a role (`user`/`assistant`), content, and timestamp. This is the finest granularity — one chat bubble at a time. |
| 6 | **`ingest_session`** | Ingest an **entire session** (list of messages) at once into a profile. The system receives all turns together and can process them as a batch. |
| 7 | **`ingest_document`** | Ingest a **document or text block** into a profile. Not a conversation — a block of text the user wants the system to remember (an article, notes, a file). |

**Why three levels:** Different evaluation scenarios test different ingestion capabilities:

| Scenario | Uses | Tests |
|----------|------|-------|
| LongMemEval (standard) | `ingest_session` | Can the system extract important facts from a complete conversation? |
| Message-by-message mode | `ingest_message` | Can the system build memory incrementally as a conversation unfolds in real time? |
| Document ingestion | `ingest_document` | Can the system learn from non-conversational text (articles, notes)? |

#### Group 3: Memory Retrieval & Question Answering

| # | Operation | Description |
|---|-----------|-------------|
| 8 | **`retrieve`** | **Retrieval only.** Given a query, return a list of relevant memory items (facts, objects, text chunks). No answer generation — just search. |
| 9 | **`answer`** | **Full question answering.** Given a question + date, return a natural-language answer based on stored memories. This combines retrieval + generation internally. |
| 10 | **`get_session_memory`** | Get the current memory/context for a specific session (short-term / working memory). Returns whatever the system knows about this session. |
| 11 | **`get_profile_memory`** | Get all memories for a profile (long-term memory across all sessions). |

**Why separate `retrieve` and `answer`:**
- `retrieve` lets us evaluate **retrieval quality** independently (did the system find the right facts?) using metrics like Recall@k and NDCG@k
- `answer` evaluates the **end-to-end pipeline** (retrieval + generation) using LLM-as-judge accuracy
- Some systems may be great at retrieval but poor at generation (or vice versa) — measuring both separately reveals where the bottleneck is

#### Group 4: System Management

| # | Operation | Description |
|---|-----------|-------------|
| 12 | **`get_stats`** | Return current system statistics: total items stored, storage size in bytes, total LLM calls made, timing breakdowns. Used for efficiency comparison. |
| 13 | **`health`** | Liveness check. Returns OK if the system is running and ready. |

---

### API Detail — Python Interface

```python
from memeval.base import (
    MemorySystemAdapter,
    IngestResult, AnswerResult, RetrievalResult,
    MemoryItem, SystemStats,
    Message, Session
)

class MemorySystemAdapter(ABC):
    """Base class for all memory system adapters."""

    name: str = "unnamed"

    # ── Group 1: Identity & Session Management ──────────────────────

    def create_profile(self, profile_id: str) -> None:
        """Create a new profile (user namespace).
        All memories for this profile are isolated from other profiles."""
        ...

    def create_session(self, profile_id: str, session_id: str, date: str | None = None) -> None:
        """Start a new session within a profile.
        A session represents one conversation."""
        ...

    def delete_session(self, profile_id: str, session_id: str) -> None:
        """Delete a session and its memories."""
        ...

    def delete_profile(self, profile_id: str) -> None:
        """Delete a profile and ALL its memories. Hard reset for one user."""
        ...

    # ── Group 2: Data Ingestion ─────────────────────────────────────

    def ingest_message(self, profile_id: str, session_id: str,
                       message: Message, date: str) -> IngestResult:
        """Ingest a single message (one turn) into a session.

        Args:
            profile_id: Which user/subject
            session_id: Which conversation session
            message: {"role": "user"|"assistant", "content": "..."}
            date: Timestamp for this message

        Returns:
            IngestResult with timing and storage metrics.
        """
        ...

    def ingest_session(self, profile_id: str, session_id: str,
                       messages: list[Message], date: str) -> IngestResult:
        """Ingest an entire session (all turns) at once.

        Args:
            profile_id: Which user/subject
            session_id: Which conversation session
            messages: List of {"role": "user"|"assistant", "content": "..."}
            date: Timestamp for this session

        Returns:
            IngestResult with timing and storage metrics.
        """
        ...

    def ingest_document(self, profile_id: str,
                        title: str, content: str, date: str,
                        source_type: str = "DOCUMENT") -> IngestResult:
        """Ingest a document/text block into a profile's memory.

        Args:
            profile_id: Which user/subject
            title: Document title
            content: Full text content
            date: Document date
            source_type: Type of source (DOCUMENT, ARTICLE, NOTE, etc.)

        Returns:
            IngestResult with timing and storage metrics.
        """
        ...

    # ── Group 3: Retrieval & Answering ──────────────────────────────

    def retrieve(self, profile_id: str, query: str,
                 limit: int = 10, date: str | None = None) -> RetrievalResult:
        """Search memory and return relevant items (no answer generation).

        Args:
            profile_id: Which user/subject's memory to search
            query: Search query text
            limit: Max number of items to return
            date: Optional "as of" date for temporal queries

        Returns:
            RetrievalResult containing a list of MemoryItem objects.
        """
        ...

    def answer(self, profile_id: str, question: str,
               question_date: str) -> AnswerResult:
        """Answer a question from memory (retrieval + generation).

        Args:
            profile_id: Which user/subject's memory to use
            question: The question to answer
            question_date: The date from which the question is asked

        Returns:
            AnswerResult with the answer text and metrics.
        """
        ...

    def get_session_memory(self, profile_id: str, session_id: str) -> list[MemoryItem]:
        """Get the working/short-term memory for a specific session."""
        ...

    def get_profile_memory(self, profile_id: str) -> list[MemoryItem]:
        """Get all stored memories for a profile (long-term memory)."""
        ...

    # ── Group 4: System Management ──────────────────────────────────

    def get_stats(self, profile_id: str | None = None) -> SystemStats:
        """Return system statistics. If profile_id given, stats for that profile only."""
        ...

    def health(self) -> bool:
        """Return True if the system is operational."""
        return True
```

### API Detail — HTTP Interface

For systems running as HTTP services, these are the REST endpoints:

| # | Method | Path | Request Body | Response |
|---|--------|------|-------------|----------|
| 1 | `POST` | `/profiles` | `{"profile_id": "user_123"}` | `{"status": "ok", "profile_id": "user_123"}` |
| 2 | `POST` | `/profiles/{profile_id}/sessions` | `{"session_id": "sess_001", "date": "2023/04/10"}` | `{"status": "ok", "session_id": "sess_001"}` |
| 3 | `DELETE` | `/profiles/{profile_id}/sessions/{session_id}` | — | `{"status": "ok"}` |
| 4 | `DELETE` | `/profiles/{profile_id}` | — | `{"status": "ok"}` |
| 5 | `POST` | `/profiles/{profile_id}/sessions/{session_id}/messages` | `{"message": {"role": "user", "content": "..."}, "date": "..."}` | `{"status": "ok", "metrics": {...}}` |
| 6 | `POST` | `/profiles/{profile_id}/sessions/{session_id}/ingest` | `{"messages": [...], "date": "..."}` | `{"status": "ok", "metrics": {...}}` |
| 7 | `POST` | `/profiles/{profile_id}/documents` | `{"title": "...", "content": "...", "date": "..."}` | `{"status": "ok", "metrics": {...}}` |
| 8 | `POST` | `/profiles/{profile_id}/retrieve` | `{"query": "...", "limit": 10, "date": "..."}` | `{"items": [...], "metrics": {...}}` |
| 9 | `POST` | `/profiles/{profile_id}/answer` | `{"question": "...", "question_date": "..."}` | `{"answer": "...", "metrics": {...}}` |
| 10 | `GET` | `/profiles/{profile_id}/sessions/{session_id}/memory` | — | `{"items": [...]}` |
| 11 | `GET` | `/profiles/{profile_id}/memory` | — | `{"items": [...]}` |
| 12 | `GET` | `/stats` or `/profiles/{profile_id}/stats` | — | `{"total_items": ..., "storage_bytes": ..., ...}` |
| 13 | `GET` | `/health` | — | `{"status": "ok"}` |

---

## Capability Levels

Not every memory system needs to implement all 13 operations. Each benchmark declares a **required capability level** — a minimum subset of operations.

### Level 1: Basic (minimum for LongMemEval)

| Required Operations | Why |
|---|---|
| `create_profile` | Create isolated namespace per question |
| `delete_profile` | Clean reset between questions |
| `ingest_session` | Feed conversation sessions |
| `answer` | Answer questions from memory |
| `health` | Verify system is running |

**5 of 13 operations.** This is the minimum to evaluate on LongMemEval.

### Level 2: Retrieval-Aware (for retrieval quality evaluation)

Everything in Level 1, plus:

| Additional Operations | Why |
|---|---|
| `retrieve` | Return raw memory items for Recall@k / NDCG@k measurement |
| `get_stats` | Report efficiency metrics (storage size, LLM calls) |

**7 of 13 operations.** Enables both QA accuracy AND retrieval quality + efficiency comparison.

### Level 3: Message-Granular (for real-time ingestion testing)

Everything in Level 2, plus:

| Additional Operations | Why |
|---|---|
| `create_session` | Create sessions explicitly (needed for message-by-message mode) |
| `ingest_message` | Feed individual turns one at a time |

**9 of 13 operations.** Tests whether the system handles real-time, incremental memory building.

### Level 4: Full (complete memory system)

All 13 operations. Enables all current and future evaluation scenarios including document ingestion, session deletion testing, session-level memory inspection, and profile-level memory dumps.

### How Benchmarks Declare Requirements

Each benchmark specifies its minimum capability level:

```yaml
# benchmarks/longmemeval/config.yaml
name: "LongMemEval"
required_level: 1          # Minimum: Basic
optional_operations:        # Nicer if available, but not required
  - retrieve               # Enables retrieval metrics
  - get_stats              # Enables efficiency metrics
  - ingest_message         # Enables message-by-message mode variant
```

When you run an evaluation, the platform checks that the system's adapter implements all required operations. If an optional operation is available, it collects additional metrics.

---

## Evaluation Workflows

### Workflow A: LongMemEval Standard (per-question isolation)

This is how LongMemEval works. **Key point: you reset per QUESTION, not per session.** Each question is an independent test instance with its own conversation history.

```
Dataset: 500 question instances
Each instance has:
  - question + answer + question_date
  - N sessions with dates (N = 3-5 for oracle, 40+ for _s, 500+ for _m)
  - Some sessions contain the evidence, most are filler

For each of 500 question instances:
  ┌─────────────────────────────────────────────────────┐
  │ 1. CREATE PROFILE (profile_id = question_id)         │
  │    → Fresh, empty memory for this question           │
  │                                                      │
  │ 2. INGEST ALL SESSIONS (chronologically)             │
  │    for session_0, session_1, ... session_N:          │
  │        adapter.ingest_session(                       │
  │            profile_id = question_id,                 │
  │            session_id = f"sess_{i}",                 │
  │            messages = session_turns,                 │
  │            date = session_date                       │
  │        )                                             │
  │        # Memory accumulates across sessions          │
  │        # Sessions are NOT independent — they build   │
  │        # a user's full conversation history          │
  │                                                      │
  │ 3. ASK THE QUESTION                                  │
  │    answer = adapter.answer(                          │
  │        profile_id = question_id,                     │
  │        question = "What was my first car issue?",    │
  │        question_date = "2023/05/28"                  │
  │    )                                                 │
  │                                                      │
  │ 4. RECORD: {question_id, hypothesis: answer}         │
  │                                                      │
  │ 5. DELETE PROFILE (cleanup for next question)        │
  │    adapter.delete_profile(question_id)               │
  └─────────────────────────────────────────────────────┘
  → Next question (step 1 again with new question_id)

After all 500 questions:
  6. SCORE: LLM-as-judge per question → accuracy by type
  7. REPORT: comparison table
```

**Required operations:** `create_profile`, `delete_profile`, `ingest_session`, `answer`, `health` → **Level 1**

### Workflow B: Message-by-Message Mode (same dataset, finer granularity)

Same as Workflow A, but instead of feeding whole sessions, we feed individual messages one at a time:

```
For each question instance:
  1. CREATE PROFILE
  2. For each session:
     a. CREATE SESSION
     b. For each turn in the session:
        adapter.ingest_message(
            profile_id, session_id,
            message = {"role": "user", "content": "I got a new job at Google"},
            date = session_date
        )
     c. Wait for processing (the system builds memory incrementally)
  3. ASK THE QUESTION
  4. RECORD answer
  5. DELETE PROFILE
```

**Why this matters:** Some memory systems process each message differently than a batch session. This tests real-time incremental memory building, like what happens in an actual chat application. A system might score 80% on session-level ingestion but only 60% on message-level — revealing a weakness in incremental processing.

**Required operations:** Level 1 + `create_session` + `ingest_message` → **Level 3**

### Workflow C: Retrieval-Only Evaluation (diagnose retrieval vs. generation)

Same ingestion as Workflow A, but instead of asking for a full answer, we test retrieval quality:

```
For each question instance:
  1. CREATE PROFILE + INGEST ALL SESSIONS (same as Workflow A)
  2. RETRIEVE:
     items = adapter.retrieve(
         profile_id = question_id,
         query = question_text,
         limit = 20,
         date = question_date
     )
  3. CHECK: Are the evidence sessions represented in the returned items?
     → Compute Recall@k, NDCG@k
  4. DELETE PROFILE
```

**Why this matters:** If a system has 75% QA accuracy but 95% retrieval recall, the problem is in the generation step (not memory). If it has 75% QA accuracy but only 50% retrieval recall, the problem is in retrieval/storage. This diagnostic is crucial for improving systems.

**Required operations:** Level 2 (adds `retrieve` + `get_stats`)

### Workflow D: Cross-Session Persistence (future benchmark)

Instead of resetting between questions, maintain a single profile and ingest all sessions across multiple questions:

```
1. CREATE ONE PROFILE ("persistent_user")
2. Ingest ALL sessions from ALL questions chronologically
   (simulates a user who has been chatting for months)
3. For each question: adapter.answer(profile_id, question, date)
4. SCORE: Did the system handle the massive accumulated memory correctly?
```

**Why this matters:** Tests scalability. A system might work perfectly with 5 sessions per question but degrade when there are 2000+ sessions in one profile.

### Workflow E: Memory Inspection (future)

After ingestion, inspect what the system actually stored:

```
1. CREATE PROFILE + INGEST SESSIONS
2. items = adapter.get_profile_memory(profile_id)
3. Analyze: How many items stored? What was lost? What was distorted?
4. Compare stored items against ground-truth evidence from the dataset
```

**Required operations:** Level 4 (adds `get_profile_memory`, `get_session_memory`)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         MemEvalPlatform                                   │
│                                                                           │
│  run.py --system automem --benchmark longmemeval --mode session           │
│                                                                           │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │  Runner: selects workflow based on --mode                          │  │
│  │                                                                    │  │
│  │  mode=session  → Workflow A (ingest_session, standard LongMemEval) │  │
│  │  mode=message  → Workflow B (ingest_message, turn-by-turn)         │  │
│  │  mode=retrieve → Workflow C (retrieval-only, Recall@k)             │  │
│  └────────────────────────────┬───────────────────────────────────────┘  │
│                               │                                          │
│              Calls adapter (Python or HTTP)                               │
│                               │                                          │
│  ┌──────────┬─────────────────┴────────────┬───────────────┐            │
│  │          │                               │               │            │
│  ▼          ▼                               ▼               ▼            │
│  Python     HTTP                            HTTP            HTTP         │
│  Adapter    Adapter                         Adapter         Adapter      │
│  (in-proc)  (REST)                          (REST)          (REST)       │
└──┼──────────┼───────────────────────────────┼───────────────┼────────────┘
   │          │                               │               │
   ▼          ▼                               ▼               ▼
 simple     ┌──────────┐               ┌──────────┐    ┌──────────┐
 agent      │ AutoMem  │               │MemPalace │    │ Future   │
 (Python    │ Docker   │               │ Docker   │    │ System   │
  in-proc)  │ port 3000│               │ port 3001│    │ port 3002│
            │ own deps │               │ own deps │    │ own deps │
            └──────────┘               └──────────┘    └──────────┘
```

### Why Two Adapter Modes?

| Mode | When To Use | Pros | Cons |
|------|------------|------|------|
| **Python Adapter** | Simple/lightweight systems; no conflicting deps | Fast, no Docker overhead, easy to debug | Dependency conflicts if system needs different package versions |
| **HTTP Adapter** | Complex systems (AutoMem, MemPalace); conflicting deps; non-Python systems | **Complete dependency isolation** via Docker; language-agnostic | Requires Docker; slight network overhead |

---

## Directory Structure

```
MemEvalPlatform/
│
├── README.md                          # This file
├── pyproject.toml                     # Platform dependencies (minimal)
├── requirements.txt                   # Pip-installable deps
│
├── memeval/                           # Core platform package
│   ├── __init__.py
│   ├── base.py                        # Base classes: MemorySystemAdapter + all data types
│   ├── runner.py                      # Evaluation loop: load system → benchmark → run → score → report
│   ├── http_adapter.py                # Generic HTTPMemoryAdapter (wraps any HTTP system)
│   ├── workflows.py                   # Workflow implementations (A: session, B: message, C: retrieve)
│   ├── scoring.py                     # Integrated scoring (wraps LongMemEval evaluate_qa logic)
│   ├── metrics.py                     # Quality + efficiency metrics computation
│   ├── comparison.py                  # Cross-system comparison table generation
│   └── report.py                      # Output formatting: markdown, CSV, LaTeX
│
├── benchmarks/                        # Benchmark definitions (plug-in pattern)
│   ├── __init__.py
│   ├── base.py                        # Base class: Benchmark
│   ├── longmemeval/                   # LongMemEval benchmark
│   │   ├── __init__.py
│   │   ├── benchmark.py               # Dataset loading + question type mapping
│   │   ├── scorer.py                  # LLM-as-judge scoring (per-type prompts)
│   │   └── data/                      # Downloaded dataset files
│   │       └── .gitkeep
│   └── README.md                      # How to add a new benchmark
│
├── systems/                           # One folder per memory system (plug-in pattern)
│   ├── README.md                      # How to add a new memory system
│   ├── automem/                       # AutoMem adapter (HTTP mode)
│   │   ├── adapter.py                 # Maps standard API to AutoMem's REST endpoints
│   │   ├── config.yaml                # Connection settings, endpoint mapping
│   │   └── docker-compose.eval.yaml   # Optional: auto-start AutoMem for evaluation
│   │
│   ├── simple_agent/                  # LongMemEval's SimpleMemoryAgent (Python mode, baseline)
│   │   ├── adapter.py
│   │   └── config.yaml
│   │
│   └── raw_bm25/                      # Raw text + BM25 retrieval (Python mode, baseline)
│       ├── adapter.py
│       └── config.yaml
│
├── results/                           # Structured results per run
│   └── .gitkeep
│
├── run.py                             # CLI: evaluate one system on one benchmark
├── compare.py                         # CLI: compare multiple runs → tables
└── download_data.py                   # CLI: download benchmark datasets
```

---

## Usage

### 1. Install the Platform

```bash
cd MemEvalPlatform
pip install -e .
```

Platform dependencies are minimal:
- `httpx` — HTTP calls to memory systems
- `requests` — HTTP fallback
- `tqdm` — progress bars
- `pyyaml` — config files
- `numpy` — metrics computation
- `tabulate` — table formatting
- `openai` — LLM-as-judge scoring
- `python-dotenv` — env var loading
- `backoff` — retry logic on rate limits

### 2. Download Benchmark Data

```bash
python download_data.py --benchmark longmemeval --variant oracle
```

### 3. Evaluate a Memory System

```bash
# Standard session-level evaluation (Workflow A)
python run.py \
    --system simple_agent \
    --benchmark longmemeval \
    --dataset oracle \
    --mode session \
    --judge-model gpt-4.1-mini \
    --limit 20

# Message-by-message evaluation (Workflow B)
python run.py \
    --system automem \
    --benchmark longmemeval \
    --dataset oracle \
    --mode message \
    --judge-model gpt-4.1-mini

# Retrieval-only evaluation (Workflow C)
python run.py \
    --system automem \
    --benchmark longmemeval \
    --dataset oracle \
    --mode retrieve
```

### 4. Compare Systems

```bash
python compare.py \
    --runs results/automem_session/ results/simple_agent_session/ results/raw_bm25_session/ \
    --format markdown latex
```

Output:
```
## QA Accuracy Comparison

| System        | Overall | Single-User | Multi-Sess | Temporal | Knowledge | Preference | Abstention |
|---------------|---------|-------------|------------|----------|-----------|------------|------------|
| AutoMem       |  72.4%  |    80.0%    |   68.0%    |  61.5%   |   78.2%   |   73.3%    |   66.7%    |
| SimpleAgent   |  75.0%  |    85.0%    |   70.0%    |  65.0%   |   80.0%   |   76.7%    |   60.0%    |
| Raw BM25      |  65.3%  |    72.0%    |   55.0%    |  42.0%   |   71.0%   |   60.0%    |   53.3%    |

## Efficiency Comparison

| System        | Avg Ingest/Q | Avg Answer/Q | Storage/Q  | LLM Calls/Q |
|---------------|--------------|--------------|------------|--------------|
| AutoMem       |     45.2s    |     3.1s     |  12.3 KB   |     8.4      |
| SimpleAgent   |      5.5s    |     1.2s     |  28.0 KB   |     3.0      |
| Raw BM25      |      0.2s    |     0.8s     | 340.0 KB   |     1.0      |
```

---

## How to Add a New Memory System

### Step 1: Create a folder

```bash
mkdir -p systems/my_system/
```

### Step 2: Choose adapter mode and implement

**Python Adapter** — inherit from `MemorySystemAdapter` and implement the operations your system supports:

```python
# systems/my_system/adapter.py
from memeval.base import MemorySystemAdapter, IngestResult, AnswerResult

class MySystemAdapter(MemorySystemAdapter):
    name = "my_system"
    supported_level = 2   # Supports Level 1 + retrieve + get_stats

    def create_profile(self, profile_id):
        self.engine = MyMemoryEngine()

    def delete_profile(self, profile_id):
        self.engine.clear()

    def ingest_session(self, profile_id, session_id, messages, date):
        start = time.time()
        self.engine.process_session(messages, date)
        return IngestResult(ingest_time_ms=(time.time()-start)*1000, ...)

    def answer(self, profile_id, question, question_date):
        result = self.engine.query(question, question_date)
        return AnswerResult(answer=result, ...)

    def retrieve(self, profile_id, query, limit=10, date=None):
        items = self.engine.search(query, limit)
        return RetrievalResult(items=items, ...)

    def get_stats(self, profile_id=None):
        return SystemStats(total_items=self.engine.count(), ...)
```

**HTTP Adapter** — configure endpoint mapping in `config.yaml`:

```yaml
# systems/my_system/config.yaml
name: "My System"
mode: "http"
base_url: "http://localhost:5000"
supported_level: 2
docker:
  compose_file: "docker-compose.eval.yaml"
  health_endpoint: "/health"
  startup_timeout: 30
endpoints:
  create_profile:
    method: POST
    path: "/profiles"
  delete_profile:
    method: DELETE
    path: "/profiles/{profile_id}"
  ingest_session:
    method: POST
    path: "/profiles/{profile_id}/sessions/{session_id}/ingest"
  answer:
    method: POST
    path: "/profiles/{profile_id}/answer"
  retrieve:
    method: POST
    path: "/profiles/{profile_id}/retrieve"
  get_stats:
    method: GET
    path: "/stats"
```

### Step 3: Run

```bash
python run.py --system my_system --benchmark longmemeval --dataset oracle --mode session
```

---

## How to Add a New Benchmark

Create a folder under `benchmarks/`:

```python
# benchmarks/my_benchmark/benchmark.py
from benchmarks.base import Benchmark, QuestionInstance

class MyBenchmark(Benchmark):
    name = "my_benchmark"
    required_level = 1         # Minimum capability level needed
    supported_modes = ["session", "message"]   # Which workflows this benchmark supports

    def load_dataset(self, variant: str, limit: int = None) -> list[QuestionInstance]:
        """Load and return question instances."""
        ...

    def score(self, predictions: list[dict], judge_model: str) -> list[dict]:
        """Score predictions."""
        ...

    def aggregate_metrics(self, scored: list[dict]) -> dict:
        """Compute per-category and overall metrics."""
        ...
```

---

## Metrics Tracked

### Quality Metrics (from benchmark scorer)
- **Overall accuracy** — fraction of questions answered correctly
- **Per-category accuracy** — accuracy per question type
- **Task-averaged accuracy** — unweighted mean of per-category accuracies
- **Abstention accuracy** — accuracy on unanswerable questions
- **Retrieval Recall@k** — all evidence items in top-k results (when `retrieve` is available)
- **Retrieval NDCG@k** — normalized discounted cumulative gain (when `retrieve` is available)

### Efficiency Metrics (from adapter)
- **Ingest time** — seconds to process all sessions for one question
- **Answer time** — seconds to retrieve + generate the answer
- **Storage size** — bytes stored in memory per question
- **LLM calls** — number of LLM API calls per question
- **Items stored** — number of memory objects created per question
- **Items retrieved** — number of memory items returned per query

### Run Metadata (automatic)
- Timestamp, system name, benchmark, dataset variant, mode
- System capability level
- Question count (total, passed, failed, errored)
- Platform version, Python version
- System config snapshot

---

## Results Directory Structure

Each run produces a self-contained results folder:

```
results/2025-06-28T14-30_automem_longmemeval_oracle_session/
├── run_metadata.json          # System config, timestamp, mode, versions
├── predictions.jsonl          # Raw: {"question_id": ..., "hypothesis": ...}
├── eval_results.jsonl         # Scored: + "autoeval_label": {model, label}
├── metrics.json               # Aggregated quality + efficiency metrics
├── per_question.jsonl         # Per-question detail (timing, storage, label)
└── errors.log                 # Any errors during the run
```

---

## Environment Variables

| Variable | Required By | Purpose |
|----------|-------------|---------|
| `AZURE_OPENAI_API_KEY` | Scoring (Azure judge) | Azure OpenAI authentication |
| `AZURE_OPENAI_ENDPOINT` | Scoring (Azure judge) | Azure endpoint URL |
| `OPENAI_API_KEY` | Scoring (OpenAI judge) | Standard OpenAI API key |

Only needed for scoring. Memory systems manage their own API keys in their containers.

---

## Design Principles

1. **Comprehensive but layered API** — 13 operations cover all evaluation scenarios. Each benchmark requires only a subset (capability levels).
2. **Dependency isolation** — Platform is minimal. Memory systems bring their own deps in Docker.
3. **System-agnostic** — The platform does not know how a memory system works internally.
4. **Multiple evaluation modes** — Same dataset, different workflows (session, message, retrieve).
5. **Reproducible** — Every run captures full metadata. Results are self-contained.
6. **Paper-ready** — Markdown, CSV, and LaTeX comparison tables.
7. **Incremental** — Run one system, then another later, then compare.
8. **Fair** — All systems evaluated on same questions, same scorer, same metrics.

---

## FAQ

**Q: What if my system doesn't support `create_profile` / `delete_profile`?**
A: For LongMemEval (Level 1), the platform can simulate profile isolation using unique session IDs or subject IDs. The adapter's `create_profile` can internally map to whatever isolation mechanism the system uses.

**Q: What if my system only supports session-level ingestion, not message-level?**
A: That's fine — your system is Level 1-2. You can run Workflow A (session mode) and Workflow C (retrieve mode). Message-by-message mode (Workflow B) requires Level 3.

**Q: Can I evaluate a system written in Go / Java / Rust?**
A: Yes. Use the HTTP adapter. The platform only talks REST API — the system can be in any language.

**Q: How does the message-level mode differ from session-level in practice?**
A: In session mode, the system receives all turns of a conversation at once and can process them together. In message mode, it receives turns one at a time (like a real chat), and must build memory incrementally. This tests different capabilities and may produce different accuracy scores for the same system.

**Q: Why does the platform need `retrieve` as a separate operation from `answer`?**
A: Because it lets us diagnose WHERE a system fails. If retrieval is 90% accurate but QA accuracy is 60%, the problem is generation. If retrieval is 50% but QA is also 50%, the problem is memory storage/retrieval. This insight is crucial for improving systems.
