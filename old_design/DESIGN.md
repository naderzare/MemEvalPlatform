# MemEvalPlatform — Design Document

> Living design document. Captures architecture decisions, implementation plan, and
> rationale grounded in analysis of LongMemEval, AutoMem, and the research goals.

---

## 1. Problem Statement

Researchers building long-term memory systems for AI agents have no unified way to
compare their systems. Today:

- **AutoMem** has a 572-line hardcoded benchmark harness (`benchmarks/run_longmemeval.py`)
  that only works with AutoMem, uses the deprecated `/memory/events` endpoint, and
  does NOT score — you must manually run LongMemEval's `evaluate_qa.py` afterward.
- **LongMemEval** provides a "bring your own output" pattern — any system can produce a
  JSONL file and run the scorer — but there is no adapter abstraction, no efficiency
  metrics, and no comparison tables.
- Every new memory system reinvents the benchmark integration from scratch.
- No existing harness measures **efficiency** (ingest time, storage size, LLM call count)
  alongside answer quality.

**Goal:** Build a framework where any memory system can be evaluated by dropping in an
adapter (or just an output file) and running one command. The platform produces
paper-quality comparison tables showing both quality and efficiency.

---

## 2. Three Integration Modes

This is the core architectural idea. Researchers have different levels of integration
effort they are willing to invest. We support three tiers, each progressively richer:

### Tier 1: File-Based (lowest barrier)

The researcher already ran their system externally and produced a JSONL output file.
They just want scoring and comparison.

```bash
python run.py score \
    --input my_predictions.jsonl \
    --benchmark longmemeval \
    --ref-data data/longmemeval_oracle.json \
    --judge gpt-4.1-mini
```

**What they provide:** A JSONL file where each line is:
```json
{"question_id": "gpt4_2655b836", "hypothesis": "The user's first car was a Honda Civic."}
```

**What they get:**
- LLM-as-judge scoring with per-question-type accuracy
- Task-averaged, overall, and abstention accuracy
- Scored output file (with `autoeval_label` per question)
- Can be used in `compare` command alongside other runs

**Why this matters:** This is how LongMemEval already works. Many researchers already
have output files from their systems. Zero code integration needed.

### Tier 2: Python Adapter (medium effort)

The researcher implements a Python class that wraps their memory system. The platform
handles the full pipeline: dataset loading → ingestion → querying → scoring → metrics.

```bash
python run.py eval \
    --system simple_agent \
    --benchmark longmemeval \
    --dataset oracle \
    --mode session \
    --judge gpt-4.1-mini \
    --limit 20
```

**What they provide:** A Python class in `systems/<name>/adapter.py` that extends
`MemorySystemAdapter` (see Section 4 for the interface).

**What they get:** Everything from Tier 1, plus:
- Automated ingest → query → score pipeline
- Efficiency metrics (ingest time, answer time, LLM calls, storage) per question
- Multiple evaluation modes (session, message, retrieve)
- Fully reproducible runs with metadata

### Tier 3: HTTP Adapter (maximum isolation)

The memory system runs as a REST API server (typically in Docker). The platform talks
to it over HTTP. This solves dependency conflicts completely.

```bash
python run.py eval \
    --system automem \
    --benchmark longmemeval \
    --dataset oracle \
    --mode session
```

**What they provide:** A running HTTP server + a config file mapping standard operations
to their API endpoints.

**What they get:** Everything from Tier 2, plus:
- Complete dependency isolation (the system can use any Python version, any libraries)
- Language-agnostic (the system can be in Go, Java, Rust — anything with HTTP)
- Docker auto-start support (optional)

### Summary

| Tier | Integration Mode | Researcher Provides | Barrier to Entry | Efficiency Metrics |
|------|-----------------|---------------------|------------------|--------------------|
| **File** | Score existing output | JSONL file | ~5 minutes | No (quality only) |
| **Python** | In-process adapter | Python class | ~1 hour | Yes |
| **HTTP** | REST API server | Docker container + config | ~half a day | Yes |

---

## 3. What We Learn From Existing Code

### LongMemEval's SimpleMemoryAgent (99 lines)

Source: `LongMemEval/src/simple_agent/memory_agent.py`

The simplest possible memory system:
- `reset()` — clears `self.memories = []`
- `ingest_session(session, date)` — LLM extracts facts → appends to list
- `answer_question(question, date)` — concatenates all facts → LLM answers

Key observations:
- Uses Azure OpenAI `gpt-4.1-mini` (hardcoded)
- No vector DB, no embeddings, no semantic retrieval
- Stores `{"date": str, "facts": str}` — raw LLM output
- This is our **baseline reference** — every other system should beat it

### LongMemEval's Scorer (142 lines)

Source: `LongMemEval/src/evaluation/evaluate_qa.py`

The LLM-as-judge with 6 different prompt templates:

| Question Type | Special Leniency Rule |
|---------------|----------------------|
| `single-session-user` | Standard equivalence check |
| `single-session-assistant` | Standard equivalence check |
| `single-session-preference` | Partial rubric match acceptable |
| `multi-session` | Standard equivalence check |
| `temporal-reasoning` | Off-by-one day errors acceptable |
| `knowledge-update` | Old answer OK if updated answer also present |
| Abstention (`_abs` suffix) | "I don't know" is the correct answer |

**Critical:** These rules MUST be preserved exactly in our scorer, or results will not
be comparable to published LongMemEval papers.

Additional scorer notes:
- Supports Azure OpenAI, standard OpenAI, and local vLLM as judge backends
- Uses `backoff` library for rate limit retry
- Output format: original entry + `autoeval_label: {model, label}` per line
- `print_qa_metrics.py` computes per-type accuracy, task-averaged, overall, abstention

### AutoMem's Benchmark Harness (572 lines)

Source: `AutoMem/benchmarks/run_longmemeval.py`

How AutoMem currently integrates with LongMemEval:
- Uses `subject_id = question_id` for isolation (no profile creation/deletion)
- Session ID format: `lme_{question_id}_s{index:04d}`
- User turns → `USER_STATEMENT`, assistant turns → `USER_OBSERVATION`
- Uses deprecated `/memory/events` endpoint (synchronous ingest)
- Date conversion: `"2023/04/10 (Mon) 17:50"` → ISO-8601 `"2023-04-10T17:50:00+00:00"`
- Supports two query paths: integrated (`/retrieval/search/text`) and two-stage
  (raw retrieval → external vLLM reading)
- Has a 2-second delay between sessions for async processing
- Does NOT score — requires manual `evaluate_qa.py` run afterward

**Lessons for our AutoMem adapter:**
- Use `/memory/save` instead of deprecated `/memory/events`
- Preserve the subject_id isolation strategy
- Preserve the date format conversion
- Add inter-session delay (configurable)
- Handle working memory readiness polling

---

## 4. MVP Adapter Interface (Lean)

The README describes 13 operations across 4 capability levels. For the MVP, we need
far fewer. The minimum viable interface for LongMemEval evaluation:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# ── Data Types ──────────────────────────────────────────────────────

Message = dict  # {"role": "user"|"assistant", "content": str}
Session = list[Message]


@dataclass
class IngestResult:
    """Metrics from an ingestion operation."""
    ingest_time_ms: float = 0.0
    items_stored: int = 0
    storage_bytes: int = 0
    llm_calls: int = 0


@dataclass
class AnswerResult:
    """Result from a question-answering operation."""
    answer: str = ""
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    items_retrieved: int = 0
    llm_calls: int = 0


@dataclass
class MemoryItem:
    """A single memory item returned by retrieval."""
    item_id: str = ""
    content: str = ""
    item_type: str = ""
    source_session_id: str = ""
    date: str = ""
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result from a retrieval operation."""
    items: list[MemoryItem] = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    total_candidates: int = 0


@dataclass
class SystemStats:
    """System efficiency statistics."""
    total_items_stored: int = 0
    total_storage_bytes: int = 0
    total_llm_calls: int = 0
    total_ingest_time_ms: float = 0.0
    total_retrieval_time_ms: float = 0.0
    extra: dict = field(default_factory=dict)


# ── Adapter Interface ───────────────────────────────────────────────

class MemorySystemAdapter(ABC):
    """Base class for all memory system adapters.

    Required methods (must implement for any evaluation):
        - setup()           — initialize the system
        - teardown()        — cleanup resources
        - create_profile()  — create an isolated memory namespace
        - delete_profile()  — destroy a namespace and all its data
        - ingest_session()  — feed a full conversation session
        - answer()          — answer a question from memory

    Optional methods (override for richer evaluation):
        - retrieve()        — search memory without answer generation
        - get_stats()       — report efficiency metrics
        - create_session()  — explicit session creation (for message-level mode)
        - ingest_message()  — ingest a single turn (for message-level mode)
        - ingest_document() — ingest non-conversation text
        - get_session_memory() — inspect session-level memory
        - get_profile_memory() — inspect all memory for a profile
        - health()          — liveness check
    """

    name: str = "unnamed"

    # ── Lifecycle ───────────────────────────────────────────────

    def setup(self, config: dict) -> None:
        """Initialize the system. Called once before evaluation starts."""
        pass

    def teardown(self) -> None:
        """Cleanup resources. Called once after evaluation ends."""
        pass

    # ── Required: Profile Management ────────────────────────────

    @abstractmethod
    def create_profile(self, profile_id: str) -> None:
        """Create a fresh, isolated memory namespace for this profile_id.
        For simple systems, this can just clear internal state."""
        ...

    @abstractmethod
    def delete_profile(self, profile_id: str) -> None:
        """Delete all data for this profile_id.
        For simple systems, this can just clear internal state."""
        ...

    # ── Required: Core Operations ───────────────────────────────

    @abstractmethod
    def ingest_session(
        self,
        profile_id: str,
        session_id: str,
        messages: list[dict],
        date: str,
    ) -> IngestResult:
        """Ingest an entire conversation session into memory.

        Args:
            profile_id: The user/subject namespace.
            session_id: Unique ID for this session.
            messages: List of {"role": "user"|"assistant", "content": "..."}.
            date: Timestamp for the session (e.g. "2023/04/10 (Mon) 17:50").

        Returns:
            IngestResult with timing and storage metrics.
        """
        ...

    @abstractmethod
    def answer(
        self,
        profile_id: str,
        question: str,
        question_date: str,
    ) -> AnswerResult:
        """Answer a question using stored memories.

        Args:
            profile_id: Whose memory to search.
            question: The question text.
            question_date: The date from which the question is asked.

        Returns:
            AnswerResult with the answer text and timing metrics.
        """
        ...

    # ── Optional: Retrieval ─────────────────────────────────────

    def retrieve(
        self,
        profile_id: str,
        query: str,
        limit: int = 10,
        date: str | None = None,
    ) -> RetrievalResult:
        """Search memory and return relevant items (no answer generation).
        Override to enable retrieval-only evaluation (Recall@k, NDCG@k)."""
        raise NotImplementedError(f"{self.name} does not support retrieve()")

    # ── Optional: Efficiency ────────────────────────────────────

    def get_stats(self, profile_id: str | None = None) -> SystemStats:
        """Return system statistics. Override for efficiency metrics."""
        return SystemStats()

    # ── Optional: Message-Level Ingestion ───────────────────────

    def create_session(
        self, profile_id: str, session_id: str, date: str | None = None
    ) -> None:
        """Explicitly create a session. Required for message-level mode."""
        raise NotImplementedError(f"{self.name} does not support create_session()")

    def delete_session(self, profile_id: str, session_id: str) -> None:
        """Delete a session."""
        raise NotImplementedError(f"{self.name} does not support delete_session()")

    def ingest_message(
        self, profile_id: str, session_id: str, message: dict, date: str
    ) -> IngestResult:
        """Ingest a single message turn. Required for message-level mode."""
        raise NotImplementedError(f"{self.name} does not support ingest_message()")

    # ── Optional: Document Ingestion ────────────────────────────

    def ingest_document(
        self,
        profile_id: str,
        title: str,
        content: str,
        date: str,
        source_type: str = "DOCUMENT",
    ) -> IngestResult:
        """Ingest a document/text block."""
        raise NotImplementedError(f"{self.name} does not support ingest_document()")

    # ── Optional: Memory Inspection ─────────────────────────────

    def get_session_memory(self, profile_id: str, session_id: str) -> list[MemoryItem]:
        """Get working/short-term memory for a session."""
        raise NotImplementedError(f"{self.name} does not support get_session_memory()")

    def get_profile_memory(self, profile_id: str) -> list[MemoryItem]:
        """Get all stored memories for a profile."""
        raise NotImplementedError(f"{self.name} does not support get_profile_memory()")

    # ── Optional: Health ────────────────────────────────────────

    def health(self) -> bool:
        """Liveness check. Returns True if the system is operational."""
        return True
```

### Why This Shape

1. **Only 4 abstract methods** — `create_profile`, `delete_profile`, `ingest_session`,
   `answer`. This is the minimum to run LongMemEval session-mode evaluation. Everything
   else has a sensible default (raise NotImplementedError or return empty).

2. **`setup()` / `teardown()`** — lifecycle hooks for initialization (API clients,
   connections) and cleanup. Called once per evaluation run, not per question.

3. **`create_profile` / `delete_profile` instead of `reset()`** — using explicit profile
   lifecycle (rather than a single `reset()`) because:
   - HTTP-based systems need to create/destroy namespaces via API calls
   - Some systems (like AutoMem) use subject_id isolation and need the profile_id
   - It maps cleanly to the LongMemEval per-question isolation pattern

4. **All optional methods raise `NotImplementedError`** — the runner checks
   `hasattr`/`try-except` to determine capabilities at runtime. No capability level
   numbers needed for MVP — just try the method and handle the exception.

---

## 5. Benchmark Interface

```python
from abc import ABC, abstractmethod

@dataclass
class QuestionInstance:
    """One evaluation instance from a benchmark dataset."""
    question_id: str
    question_type: str
    question: str
    answer: str                     # Ground truth
    question_date: str
    sessions: list[list[dict]]      # List of sessions, each a list of messages
    session_ids: list[str]
    session_dates: list[str]
    answer_session_ids: list[str]   # Ground truth for retrieval evaluation


class Benchmark(ABC):
    """Base class for benchmark definitions."""

    name: str = "unnamed"
    supported_modes: list[str] = ["session"]

    @abstractmethod
    def load_dataset(
        self, variant: str, limit: int | None = None
    ) -> list[QuestionInstance]:
        """Load and return question instances from the dataset."""
        ...

    @abstractmethod
    def score(
        self,
        predictions: list[dict],
        references: list[QuestionInstance],
        judge_model: str,
    ) -> list[dict]:
        """Score predictions using LLM-as-judge.

        Args:
            predictions: List of {"question_id": ..., "hypothesis": ...}
            references: The original QuestionInstance objects
            judge_model: Which LLM to use as judge (e.g. "gpt-4.1-mini")

        Returns:
            Scored predictions with autoeval_label added.
        """
        ...

    @abstractmethod
    def aggregate_metrics(self, scored: list[dict]) -> dict:
        """Compute per-category and overall metrics from scored predictions.

        Returns:
            Dict with keys like "overall_accuracy", "per_type", "abstention_accuracy",
            "task_averaged_accuracy".
        """
        ...
```

---

## 6. Evaluation Workflows

### Workflow A: Session Mode (MVP)

The standard LongMemEval evaluation. Per-question isolation.

```
For each of N question instances:
    1. adapter.create_profile(question_id)
    2. For each session in question.sessions:
           result = adapter.ingest_session(question_id, session_id, messages, date)
           → collect IngestResult metrics
    3. answer_result = adapter.answer(question_id, question, question_date)
    4. stats = adapter.get_stats(question_id)  # optional, best-effort
    5. Record prediction + all metrics
    6. adapter.delete_profile(question_id)

After all questions:
    7. benchmark.score(predictions, references, judge_model)
    8. benchmark.aggregate_metrics(scored)
    9. Save results to results/<run_id>/
```

### Workflow B: Message Mode (Phase 3+)

Same as Workflow A, but step 2 becomes:
```
    2. For each session:
           adapter.create_session(question_id, session_id, date)
           For each message in session:
               adapter.ingest_message(question_id, session_id, message, date)
```

### Workflow C: Retrieve Mode (Phase 3+)

Same ingestion as Workflow A, but step 3 becomes:
```
    3. retrieval_result = adapter.retrieve(question_id, question, limit=20, date)
    4. Compute Recall@k, NDCG@k against answer_session_ids
```

### Workflow D: File Mode (Phase 1)

No adapter needed. The user provides a JSONL file:
```
    1. Load predictions from JSONL
    2. Load references from benchmark dataset
    3. benchmark.score(predictions, references, judge_model)
    4. benchmark.aggregate_metrics(scored)
    5. Save results
```

---

## 7. Scorer Design

The scorer is the most valuable component. It must preserve LongMemEval's exact
evaluation semantics while being cleaner and more configurable.

### Prompt Templates (from LongMemEval's evaluate_qa.py)

Six templates, one per question type, each with different leniency instructions:

1. **Standard** (`single-session-user`, `single-session-assistant`, `multi-session`):
   "Answer yes if the response contains the correct answer. If equivalent or contains
   all intermediate steps, also yes. If only a subset, no."

2. **Temporal** (`temporal-reasoning`):
   Same as standard PLUS: "Do not penalize off-by-one errors for the number of days."

3. **Knowledge Update** (`knowledge-update`):
   "If the response contains some previous information along with an updated answer,
   the response should be considered correct as long as the updated answer is present."

4. **Preference** (`single-session-preference`):
   "The model does not need to reflect all points in the rubric. Correct as long as it
   recalls and utilizes the user's personal information correctly."

5. **Abstention** (any question with `_abs` in question_id):
   "Answer yes if the model correctly identifies the question as unanswerable."

### Judge Backend Support

- **Azure OpenAI** — uses `AzureOpenAI` client with deployment name
- **Standard OpenAI** — uses `OpenAI` client with API key
- **Local vLLM** — uses `OpenAI` client pointed at `localhost:8001`

### Rate Limit Handling

Use `backoff.on_exception(backoff.expo, (RateLimitError, APIError))` for automatic
retry with exponential backoff — same as LongMemEval's approach.

### Metrics Aggregation

From `print_qa_metrics.py`:
- **Per-type accuracy**: fraction correct per question type (6 types)
- **Task-averaged accuracy**: unweighted mean of the 6 per-type accuracies
- **Overall accuracy**: flat accuracy across all questions
- **Abstention accuracy**: accuracy on the ~30 questions with `_abs` suffix

---

## 8. Project Structure

```
MemEvalPlatform/
├── DESIGN.md                          # This file
├── README.md                          # User-facing documentation (already exists)
├── pyproject.toml                     # Package metadata + minimal dependencies
├── .env.example                       # Template for API keys
│
├── memeval/                           # Core platform package
│   ├── __init__.py
│   ├── types.py                       # All dataclasses (IngestResult, AnswerResult, etc.)
│   ├── adapter.py                     # MemorySystemAdapter ABC
│   ├── benchmark.py                   # Benchmark ABC + QuestionInstance
│   ├── scorer.py                      # LLM-as-judge (extracted from evaluate_qa.py)
│   ├── workflows.py                   # Session, message, retrieve workflow implementations
│   ├── runner.py                      # Orchestrator: load adapter + benchmark → run → score → save
│   ├── metrics.py                     # Quality + efficiency aggregation
│   ├── comparison.py                  # Cross-run comparison tables (Phase 4)
│   └── http_adapter.py               # Generic HTTP adapter (Phase 3)
│
├── benchmarks/                        # Benchmark definitions
│   ├── __init__.py
│   └── longmemeval/
│       ├── __init__.py
│       ├── benchmark.py               # LongMemEvalBenchmark (load dataset, score, aggregate)
│       └── data/                      # Downloaded dataset files
│           └── .gitkeep
│
├── systems/                           # One folder per memory system
│   ├── __init__.py
│   ├── simple_agent/
│   │   ├── __init__.py
│   │   └── adapter.py                 # Wraps LongMemEval's SimpleMemoryAgent
│   └── automem/                       # Phase 3
│       ├── __init__.py
│       ├── adapter.py                 # HTTP calls to AutoMem
│       └── config.yaml
│
├── results/                           # Output directory for runs
│   └── .gitkeep
│
├── run.py                             # CLI entry point
└── compare.py                         # CLI for cross-run comparison (Phase 4)
```

### Results Directory Per Run

```
results/2025-06-28T14-30_simple_agent_longmemeval_oracle_session/
├── run_metadata.json          # System name, benchmark, mode, timestamp, config
├── predictions.jsonl          # Raw: {"question_id": ..., "hypothesis": ...}
├── eval_results.jsonl         # Scored: + "autoeval_label": {model, label}
├── metrics.json               # Aggregated quality + efficiency metrics
├── per_question.jsonl         # Per-question detail (timing, storage, label)
└── errors.log                 # Any errors during the run
```

---

## 9. CLI Design

### `run.py` — Main Entry Point

```bash
# Mode 1: Score an existing file (Tier 1 — file-based)
python run.py score \
    --input predictions.jsonl \
    --benchmark longmemeval \
    --ref-data benchmarks/longmemeval/data/longmemeval_oracle.json \
    --judge gpt-4.1-mini

# Mode 2: Full evaluation (Tier 2/3 — adapter-based)
python run.py eval \
    --system simple_agent \
    --benchmark longmemeval \
    --dataset oracle \
    --mode session \
    --judge gpt-4.1-mini \
    --limit 20

# Mode 3: Just run (no scoring) — useful for debugging
python run.py run \
    --system simple_agent \
    --benchmark longmemeval \
    --dataset oracle \
    --mode session \
    --limit 5
```

### `compare.py` — Cross-Run Comparison (Phase 4)

```bash
python compare.py \
    --runs results/simple_agent_session/ results/automem_session/ \
    --format markdown csv latex
```

---

## 10. Implementation Phases

### Phase 0: Project Skeleton (This Phase)

**Goal:** Working package structure, importable types, design document.

Files to create:
1. `pyproject.toml` + `.env.example`
2. `memeval/__init__.py` + `memeval/types.py`
3. `memeval/adapter.py` (ABC)
4. `memeval/benchmark.py` (ABC + QuestionInstance)
5. `benchmarks/__init__.py` + `benchmarks/longmemeval/__init__.py`

**Test:** `from memeval.types import IngestResult, AnswerResult` works.

### Phase 1: Scorer + File-Based Mode

**Goal:** `python run.py score --input file.jsonl --benchmark longmemeval --judge gpt-4.1-mini` works.

Files to create:
1. `memeval/scorer.py` — extract and generalize from LongMemEval's `evaluate_qa.py`
2. `benchmarks/longmemeval/benchmark.py` — dataset loading + scoring integration
3. `memeval/metrics.py` — quality metric aggregation
4. `run.py` — CLI with `score` subcommand

**Key decisions:**
- Scorer supports Azure OpenAI, standard OpenAI, and local vLLM (same as LongMemEval)
- Per-question-type prompt templates preserved exactly from LongMemEval
- Output format compatible with LongMemEval's `evaluate_qa.py` output

**Test:** Score the existing `LongMemEval/my_output.jsonl` and verify results match
`my_output.jsonl.eval-results-gpt-4.1-mini`.

### Phase 2: Simple Agent Adapter + Session Workflow

**Goal:** `python run.py eval --system simple_agent --benchmark longmemeval --mode session --limit 5` works end-to-end.

Files to create:
1. `memeval/workflows.py` — session workflow implementation
2. `memeval/runner.py` — orchestrator (discover adapter + benchmark → workflow → score)
3. `systems/simple_agent/adapter.py` — wraps SimpleMemoryAgent
4. Update `run.py` with `eval` subcommand

**The SimpleAgent adapter is trivial** (~60 lines):
```python
class SimpleAgentAdapter(MemorySystemAdapter):
    name = "simple_agent"

    def setup(self, config):
        # Initialize OpenAI client
        self.memories = []
        self.client = AzureOpenAI(...)

    def create_profile(self, profile_id):
        self.memories = []

    def delete_profile(self, profile_id):
        self.memories = []

    def ingest_session(self, profile_id, session_id, messages, date):
        # Same logic as LongMemEval's SimpleMemoryAgent.ingest_session
        start = time.time()
        conversation_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in messages
        )
        prompt = f"Past conversation on {date}:\n{conversation_text}\n\n..."
        response = self.client.chat.completions.create(...)
        result = response.choices[0].message.content.strip()
        if result.upper() != "NOTHING":
            self.memories.append({"date": date, "facts": result})
        elapsed = (time.time() - start) * 1000
        return IngestResult(ingest_time_ms=elapsed, items_stored=len(self.memories), llm_calls=1)

    def answer(self, profile_id, question, question_date):
        start = time.time()
        memory_block = "\n\n".join(f"[{m['date']}] {m['facts']}" for m in self.memories)
        prompt = f"Memory:\n{memory_block}\n\nQuestion: {question}\n..."
        response = self.client.chat.completions.create(...)
        elapsed = (time.time() - start) * 1000
        return AnswerResult(
            answer=response.choices[0].message.content.strip(),
            generation_time_ms=elapsed,
            llm_calls=1,
        )
```

**Test:** Run on 5 questions, verify output matches LongMemEval's `run_simple_agent.py` output.

### Phase 3: AutoMem HTTP Adapter

**Goal:** `python run.py eval --system automem --benchmark longmemeval --mode session --limit 5` works.

Files to create:
1. `memeval/http_adapter.py` — generic HTTP-to-adapter bridge
2. `systems/automem/adapter.py` — AutoMem-specific mapping
3. `systems/automem/config.yaml` — endpoint configuration

**AutoMem API mapping:**

| Standard Operation | AutoMem Implementation |
|---|---|
| `create_profile(pid)` | No-op (AutoMem uses subject_id namespace) |
| `delete_profile(pid)` | No direct endpoint; use subject_id isolation |
| `ingest_session(pid, sid, msgs, date)` | Per-turn `POST /memory/save` with `kind: user_statement` / `user_observation` |
| `answer(pid, q, date)` | `POST /retrieval/search/text` with `subject_id=pid`, `as_of_event_time=date` |
| `retrieve(pid, query, limit, date)` | `POST /retrieval/search` |
| `health()` | `GET /health` |

**AutoMem-specific concerns:**
- Use `/memory/save` (NOT the deprecated `/memory/events`)
- Assistant turns must be `kind: "user_observation"` (not agent output)
- Date format conversion: `"2023/04/10 (Mon) 17:50"` → `"2023-04-10T17:50:00+00:00"`
- Inter-session delay (2s default) for async wake cycle processing
- Working memory readiness polling before querying

### Phase 4: Comparison + Reporting

**Goal:** `python compare.py --runs results/run1/ results/run2/ --format markdown` produces paper tables.

Files to create:
1. `memeval/comparison.py` — load metrics.json from multiple runs, align by metric
2. `compare.py` — CLI entry point

**Output example:**
```
## QA Accuracy Comparison

| System      | Overall | Single-User | Multi-Sess | Temporal | Knowledge | Preference | Abstention |
|-------------|---------|-------------|------------|----------|-----------|------------|------------|
| SimpleAgent |  75.0%  |    85.0%    |   70.0%    |  65.0%   |   80.0%   |   76.7%    |   60.0%    |
| AutoMem     |  72.4%  |    80.0%    |   68.0%    |  61.5%   |   78.2%   |   73.3%    |   66.7%    |

## Efficiency Comparison

| System      | Avg Ingest/Q | Avg Answer/Q | LLM Calls/Q |
|-------------|--------------|--------------|--------------|
| SimpleAgent |      5.5s    |     1.2s     |     3.0      |
| AutoMem     |     45.2s    |     3.1s     |     8.4      |
```

### Phase 5+: Future

- Message-level workflow (Workflow B)
- Retrieval-only workflow (Workflow C) with Recall@k, NDCG@k
- Raw BM25 baseline system
- Additional benchmarks (LoCoMo)
- Cross-session persistence workflow (Workflow D)
- Memory inspection workflow (Workflow E)

---

## 11. Dependencies

Intentionally minimal. Memory systems manage their own dependencies.

```toml
[project]
name = "memeval-platform"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "openai>=1.30.0",       # LLM-as-judge scoring + simple_agent
    "httpx>=0.27.0",        # HTTP adapter calls
    "tqdm>=4.66.0",         # Progress bars
    "pyyaml>=6.0",          # Config files
    "numpy>=1.24.0",        # Metrics computation
    "tabulate>=0.9.0",      # Table formatting
    "python-dotenv>=1.0.0", # Environment variable loading
    "backoff>=2.2.0",       # Rate limit retry
]
```

---

## 12. Key Design Decisions

### D1: File mode is a first-class citizen

Not an afterthought. Many researchers already have output files from their systems.
The scorer + file-based evaluation should work before any adapter is built.

### D2: Efficiency metrics are collected automatically

The adapter returns `IngestResult` and `AnswerResult` with timing/count fields.
The runner collects these per question. No extra work for the adapter author —
just fill in the dataclass fields.

### D3: No capability level enforcement in MVP

Instead of numbered levels, the runner uses try/except on optional methods.
If `adapter.retrieve()` raises `NotImplementedError`, skip retrieval metrics.
This is simpler and more Pythonic than level validation.

### D4: Scorer preserves LongMemEval's exact semantics

The prompt templates, leniency rules, and output format are preserved exactly.
This ensures results from our platform are directly comparable to published papers.

### D5: Each run is self-contained

Everything about a run (predictions, scores, metrics, metadata, errors) lives in
one results directory. Comparison is done after the fact by loading metrics from
multiple directories.

### D6: Adapters are discovered by convention

`systems/<name>/adapter.py` must contain a class that extends `MemorySystemAdapter`.
The runner imports it dynamically. No registration needed.

---

## 13. Open Questions

1. **Should the scorer run inline or as a separate step?**
   - Inline: `run.py eval` does ingest + query + score in one command
   - Separate: `run.py eval` produces predictions, then `run.py score` evaluates them
   - **Current decision:** Support both. `eval` does everything; `score` works standalone.

2. **Should we support concurrent question processing?**
   - AutoMem's harness uses `ThreadPoolExecutor` for parallel ingestion
   - Simple systems process sequentially
   - **Current decision:** Sequential by default. Add `--workers N` flag later.

3. **How to handle dataset download?**
   - LongMemEval datasets are on HuggingFace
   - **Current decision:** `download_data.py` helper script. Also document manual download.

4. **Should the HTTP adapter be generic or per-system?**
   - Generic: YAML config maps operations to endpoints (flexible, more complex)
   - Per-system: Each system writes its own HTTP adapter (simpler, some duplication)
   - **Current decision:** Start with per-system (AutoMem adapter is custom). Generalize
     later if patterns emerge.
