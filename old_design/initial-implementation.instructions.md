---
applyTo: '**'
---

# MemEvalPlatform — Implementation Blueprint

This instruction provides the complete implementation plan grounded in actual code from AutoMem, LongMemEval, and the research goals discussed with the supervisor (Wuga).

---

## Context: What Exists Today

### AutoMem's current benchmark harness (`AutoMem/benchmarks/run_longmemeval.py`)
- 572-line single script, hardcoded to AutoMem only
- Uses AutoMem's deprecated `/memory/events` endpoint for synchronous ingestion
- Subject-based isolation: `subject_id = question_id` per question
- Session ID format: `lme_{question_id}_s{index:04d}`
- Two query paths: integrated (`/retrieval/search/text`) and two-stage (raw retrieval + vLLM reading)
- Outputs JSONL but does NOT score — must manually run LongMemEval's `evaluate_qa.py`

### LongMemEval's de facto interface (`src/simple_agent/memory_agent.py`)
- 3 methods: `reset()`, `ingest_session(session, date)`, `answer_question(question, date) -> str`
- Evaluation loop in `run_simple_agent.py`: reset per question → ingest all sessions → answer → next question
- Scoring in `evaluate_qa.py`: LLM-as-judge with per-task-type prompt templates and different leniency rules
- 500 questions, 6 types, 3 dataset variants (oracle, _s, _m)

### LongMemEval scoring rules (MUST preserve in platform scorer)
| Question Type | Judge Leniency |
|---|---|
| `temporal-reasoning` | Off-by-one day errors acceptable |
| `knowledge-update` | Old answer OK if updated answer also present |
| `single-session-preference` | Partial rubric match acceptable |
| Abstention (`_abs` in question_id) | "I don't know" is correct |
| Others | Standard equivalence check |

---

## API Design: 13 Operations, 4 Groups

See README.md for full detail. Summary:

### Group 1: Identity & Session Management
1. `create_profile(profile_id)` — create user namespace
2. `create_session(profile_id, session_id, date)` — start a session
3. `delete_session(profile_id, session_id)` — remove a session
4. `delete_profile(profile_id)` — hard delete everything for a user

### Group 2: Data Ingestion
5. `ingest_message(profile_id, session_id, message, date) -> IngestResult` — single turn
6. `ingest_session(profile_id, session_id, messages, date) -> IngestResult` — whole session
7. `ingest_document(profile_id, title, content, date) -> IngestResult` — document/text

### Group 3: Retrieval & Answering
8. `retrieve(profile_id, query, limit, date) -> RetrievalResult` — search memory items
9. `answer(profile_id, question, question_date) -> AnswerResult` — full QA
10. `get_session_memory(profile_id, session_id) -> list[MemoryItem]` — short-term
11. `get_profile_memory(profile_id) -> list[MemoryItem]` — long-term dump

### Group 4: System Management
12. `get_stats(profile_id) -> SystemStats` — efficiency metrics
13. `health() -> bool` — liveness

### Capability Levels
- **Level 1 (Basic):** ops 1, 4, 6, 9, 13 — minimum for LongMemEval
- **Level 2 (Retrieval-Aware):** Level 1 + ops 8, 12 — adds retrieval metrics + efficiency
- **Level 3 (Message-Granular):** Level 2 + ops 2, 5 — adds message-by-message mode
- **Level 4 (Full):** all 13 — all evaluation scenarios

---

## Data Types

```python
from dataclasses import dataclass, field
from typing import Literal

# Input types
Message = dict  # {"role": "user"|"assistant", "content": str}
Session = list[Message]

# Metrics types
@dataclass
class IngestResult:
    ingest_time_ms: float = 0.0
    items_stored: int = 0
    storage_bytes: int = 0
    llm_calls: int = 0

@dataclass
class AnswerResult:
    answer: str = ""
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    items_retrieved: int = 0
    llm_calls: int = 0

@dataclass
class MemoryItem:
    item_id: str = ""
    content: str = ""
    item_type: str = ""           # e.g., "fact", "entity", "event"
    source_session_id: str = ""
    date: str = ""
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)

@dataclass
class RetrievalResult:
    items: list[MemoryItem] = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    total_candidates: int = 0

@dataclass
class SystemStats:
    total_items_stored: int = 0
    total_storage_bytes: int = 0
    total_llm_calls: int = 0
    total_ingest_time_ms: float = 0.0
    total_retrieval_time_ms: float = 0.0
    extra: dict = field(default_factory=dict)  # System-specific additional stats

# Benchmark types
@dataclass
class QuestionInstance:
    question_id: str
    question_type: str
    question: str
    answer: str                          # Ground truth
    question_date: str
    sessions: list[Session]              # haystack_sessions
    session_ids: list[str]               # haystack_session_ids
    session_dates: list[str]             # haystack_dates
    answer_session_ids: list[str]        # For retrieval evaluation
```

---

## Implementation Plan — Phased

### Phase 1: Core Framework (MVP)

**Goal:** `python run.py --system simple_agent --benchmark longmemeval --mode session --limit 5` works.

#### Step 1.1: Base classes (`memeval/base.py`)

Implement `MemorySystemAdapter` ABC with all 13 operations. Non-required operations raise `NotImplementedError` by default — adapters override what they support.

```python
class MemorySystemAdapter(ABC):
    name: str = "unnamed"
    supported_level: int = 1  # Override in subclass

    # Required for Level 1 (abstract)
    @abstractmethod
    def create_profile(self, profile_id: str) -> None: ...
    @abstractmethod
    def delete_profile(self, profile_id: str) -> None: ...
    @abstractmethod
    def ingest_session(self, profile_id: str, session_id: str,
                       messages: list[dict], date: str) -> IngestResult: ...
    @abstractmethod
    def answer(self, profile_id: str, question: str,
               question_date: str) -> AnswerResult: ...

    # Optional — override to support higher levels
    def create_session(self, profile_id, session_id, date=None): raise NotImplementedError
    def delete_session(self, profile_id, session_id): raise NotImplementedError
    def ingest_message(self, profile_id, session_id, message, date): raise NotImplementedError
    def ingest_document(self, profile_id, title, content, date, source_type="DOCUMENT"): raise NotImplementedError
    def retrieve(self, profile_id, query, limit=10, date=None): raise NotImplementedError
    def get_session_memory(self, profile_id, session_id): raise NotImplementedError
    def get_profile_memory(self, profile_id): raise NotImplementedError
    def get_stats(self, profile_id=None): return SystemStats()
    def health(self) -> bool: return True

    # Lifecycle hooks
    def setup(self, config: dict) -> None: pass
    def teardown(self) -> None: pass
```

#### Step 1.2: Benchmark base (`benchmarks/base.py`)

```python
class Benchmark(ABC):
    name: str = "unnamed"
    required_level: int = 1
    supported_modes: list[str] = ["session"]

    @abstractmethod
    def load_dataset(self, variant: str, limit: int = None) -> list[QuestionInstance]: ...

    @abstractmethod
    def score(self, predictions: list[dict], references: list[QuestionInstance],
              judge_model: str) -> list[dict]: ...

    @abstractmethod
    def aggregate_metrics(self, scored: list[dict]) -> dict: ...
```

#### Step 1.3: LongMemEval benchmark (`benchmarks/longmemeval/`)

**`benchmark.py`** — Load dataset:
```python
class LongMemEvalBenchmark(Benchmark):
    name = "longmemeval"
    required_level = 1
    supported_modes = ["session", "message", "retrieve"]

    def load_dataset(self, variant="oracle", limit=None):
        path = Path(__file__).parent / "data" / f"longmemeval_{variant}.json"
        with open(path) as f:
            data = json.load(f)
        if limit:
            data = data[:limit]
        return [
            QuestionInstance(
                question_id=item["question_id"],
                question_type=item["question_type"],
                question=item["question"],
                answer=item["answer"],
                question_date=item["question_date"],
                sessions=item["haystack_sessions"],
                session_ids=item["haystack_session_ids"],
                session_dates=item["haystack_dates"],
                answer_session_ids=item["answer_session_ids"],
            )
            for item in data
        ]
```

**`scorer.py`** — Adapt from LongMemEval's `evaluate_qa.py`:
- 6 different judge prompt templates (one per question type)
- Special leniency rules (temporal off-by-one, knowledge update overlap, etc.)
- Support Azure OpenAI, standard OpenAI, and local vLLM as judge backends
- Rate limit handling with `backoff` library

#### Step 1.4: Workflow implementations (`memeval/workflows.py`)

```python
def run_session_workflow(adapter, dataset, benchmark):
    """Workflow A: Standard session-level evaluation."""
    predictions = []
    for instance in tqdm(dataset):
        # 1. Fresh profile
        adapter.create_profile(instance.question_id)

        # 2. Ingest all sessions
        all_ingest_metrics = []
        for i, (session, date) in enumerate(zip(instance.sessions, instance.session_dates)):
            session_id = f"sess_{i:04d}"
            result = adapter.ingest_session(
                instance.question_id, session_id, session, date
            )
            all_ingest_metrics.append(result)

        # 3. Answer
        answer_result = adapter.answer(
            instance.question_id, instance.question, instance.question_date
        )

        # 4. Collect stats
        stats = adapter.get_stats(instance.question_id)

        # 5. Record
        predictions.append({
            "question_id": instance.question_id,
            "hypothesis": answer_result.answer,
            "ingest_metrics": [asdict(m) for m in all_ingest_metrics],
            "answer_metrics": asdict(answer_result),
            "system_stats": asdict(stats),
        })

        # 6. Cleanup
        adapter.delete_profile(instance.question_id)

    return predictions


def run_message_workflow(adapter, dataset, benchmark):
    """Workflow B: Message-by-message evaluation."""
    predictions = []
    for instance in tqdm(dataset):
        adapter.create_profile(instance.question_id)

        all_ingest_metrics = []
        for i, (session, date) in enumerate(zip(instance.sessions, instance.session_dates)):
            session_id = f"sess_{i:04d}"
            adapter.create_session(instance.question_id, session_id, date)

            for message in session:
                result = adapter.ingest_message(
                    instance.question_id, session_id, message, date
                )
                all_ingest_metrics.append(result)

        answer_result = adapter.answer(
            instance.question_id, instance.question, instance.question_date
        )
        stats = adapter.get_stats(instance.question_id)

        predictions.append({
            "question_id": instance.question_id,
            "hypothesis": answer_result.answer,
            "ingest_metrics": [asdict(m) for m in all_ingest_metrics],
            "answer_metrics": asdict(answer_result),
            "system_stats": asdict(stats),
        })

        adapter.delete_profile(instance.question_id)

    return predictions


def run_retrieve_workflow(adapter, dataset, benchmark):
    """Workflow C: Retrieval-only evaluation."""
    predictions = []
    for instance in tqdm(dataset):
        adapter.create_profile(instance.question_id)

        for i, (session, date) in enumerate(zip(instance.sessions, instance.session_dates)):
            adapter.ingest_session(instance.question_id, f"sess_{i:04d}", session, date)

        retrieval_result = adapter.retrieve(
            instance.question_id, instance.question, limit=20, date=instance.question_date
        )
        stats = adapter.get_stats(instance.question_id)

        predictions.append({
            "question_id": instance.question_id,
            "retrieved_items": [asdict(item) for item in retrieval_result.items],
            "retrieval_metrics": asdict(retrieval_result),
            "system_stats": asdict(stats),
        })

        adapter.delete_profile(instance.question_id)

    return predictions
```

#### Step 1.5: Simple Agent adapter (`systems/simple_agent/adapter.py`)

```python
class SimpleAgentAdapter(MemorySystemAdapter):
    name = "simple_agent"
    supported_level = 1

    def setup(self, config):
        self.memories = []

    def create_profile(self, profile_id):
        self.memories = []

    def delete_profile(self, profile_id):
        self.memories = []

    def ingest_session(self, profile_id, session_id, messages, date):
        start = time.time()
        # Same logic as LongMemEval's SimpleMemoryAgent.ingest_session
        conversation_text = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in messages
        )
        prompt = f"Past conversation on {date}:\n{conversation_text}\n\nExtract facts..."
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
            generation_time_ms=elapsed, llm_calls=1
        )
```

#### Step 1.6: Runner + CLI (`memeval/runner.py` + `run.py`)

The runner:
1. Discovers adapters from `systems/` folder (import `adapter.py`, look for `MemorySystemAdapter` subclass)
2. Discovers benchmarks from `benchmarks/` folder
3. Validates capability level (system.supported_level >= benchmark.required_level)
4. Selects workflow based on `--mode`
5. Runs evaluation loop
6. Scores predictions
7. Aggregates metrics
8. Saves results to `results/<timestamp>_<system>_<benchmark>_<variant>_<mode>/`

### Phase 2: HTTP Adapter + AutoMem

#### Step 2.1: Generic HTTP adapter (`memeval/http_adapter.py`)

Reads `config.yaml` and translates each operation to an HTTP call. Supports:
- Path parameter substitution (`{profile_id}`, `{session_id}`)
- Optional payload transform functions (for systems with non-standard API shapes)
- Docker auto-start (run `docker compose up -d` before evaluation)
- Health check polling on startup

#### Step 2.2: AutoMem adapter (`systems/automem/`)

**How AutoMem maps to the standard API:**

| Standard Operation | AutoMem Implementation |
|---|---|
| `create_profile(pid)` | No-op (use pid as subject_id namespace, AutoMem doesn't need explicit profile creation) |
| `delete_profile(pid)` | No direct endpoint. Use subject_id isolation — next question gets fresh subject_id, old data is ignored |
| `ingest_session(pid, sid, messages, date)` | Per-turn `POST /memory/save`: user turns as `kind: "user_statement"`, assistant turns as `kind: "user_observation"`. Set `speaker_id=pid`, `subject_id=pid`, `session_id=lme_{pid}_{sid}` |
| `answer(pid, question, date)` | `POST /retrieval/search/text` with `query=question`, `subject_id=pid`, `style="DETAILED"`, `limit=10`, `as_of_event_time=date` |
| `retrieve(pid, query, limit, date)` | `POST /retrieval/search` with same params → returns raw `MemoryItem` list |
| `get_stats(pid)` | No native endpoint. Estimate from timing metrics collected during ingest/query calls |
| `health()` | `GET /health` |

**Important AutoMem-specific notes:**
- AutoMem uses deprecated `/memory/events` in the old harness. The adapter should use `/memory/save` instead.
- Assistant turns MUST be ingested as `kind: "user_observation"` (not agent output) so they land under `subject_id = pid`, not `AGENT_SELF`.
- Session delay (2s) between sessions recommended to let async wake cycle process.
- Date format conversion: LongMemEval `"2023/04/10 (Mon) 17:50"` → ISO-8601 `"2023-04-10T17:50:00Z"`.

### Phase 3: Comparison + Reporting

- `memeval/comparison.py` — load `metrics.json` from multiple runs, align by metric/category
- `memeval/report.py` — format as markdown table, CSV, LaTeX `\begin{table}...\end{tabular}`
- `compare.py` CLI

### Phase 4: Additional Systems

- **Raw BM25 baseline** (`systems/raw_bm25/`): Store raw turns as text, retrieve with `rank_bm25.BM25Okapi`, answer with LLM. Pure Python, Level 2.
- **MemPalace** (`systems/mempalace/`): HTTP adapter, Docker container. Map to standard API once its interface is understood.

### Phase 5: Multi-Benchmark

- Add LoCoMo benchmark (`benchmarks/locomo/`)
- Ensure all benchmarks use the same `QuestionInstance` format
- `compare.py` should support multi-benchmark comparison tables

---

## File Creation Order

1. `pyproject.toml` + `requirements.txt`
2. `memeval/__init__.py` + `memeval/base.py` (all dataclasses + ABC)
3. `benchmarks/__init__.py` + `benchmarks/base.py`
4. `benchmarks/longmemeval/__init__.py` + `benchmarks/longmemeval/benchmark.py` (dataset loading)
5. `benchmarks/longmemeval/scorer.py` (LLM-as-judge, per-type prompts)
6. `memeval/workflows.py` (session workflow first)
7. `systems/simple_agent/adapter.py` + `config.yaml`
8. `memeval/runner.py` (orchestrator)
9. `run.py` (CLI)
10. **TEST:** `python run.py --system simple_agent --benchmark longmemeval --mode session --limit 5`
11. `memeval/http_adapter.py`
12. `systems/automem/adapter.py` + `config.yaml` + `transforms.py`
13. **TEST:** `python run.py --system automem --benchmark longmemeval --mode session --limit 5`
14. `memeval/comparison.py` + `memeval/report.py` + `compare.py`
15. `systems/raw_bm25/adapter.py`
16. **TEST:** Full run + comparison table

---

## Dependencies

```toml
[project]
name = "memeval-platform"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "httpx>=0.27.0",
    "requests>=2.31.0",
    "tqdm>=4.66.0",
    "pyyaml>=6.0",
    "numpy>=1.24.0",
    "tabulate>=0.9.0",
    "openai>=1.30.0",
    "python-dotenv>=1.0.0",
    "backoff>=2.2.0",
]

[project.optional-dependencies]
baselines = [
    "rank-bm25>=0.2.2",
    "nltk>=3.9.0",
]
```

---

## Testing Strategy

- **Unit:** Test each adapter's interface compliance (returns correct types, handles reset)
- **Integration:** Run simple_agent on 5 questions, verify JSONL output format
- **Scoring:** Verify scorer matches LongMemEval's `evaluate_qa.py` output on known predictions
- **HTTP:** Mock HTTP server implementing standard API, verify HTTPMemoryAdapter calls
- **Comparison:** Run 2 adapters, then `compare.py`, verify table structure
