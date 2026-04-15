# MemEvalPlatform — Future Requirements

> Features deliberately deferred from the initial implementation (Design 0).
> Each can be added incrementally without breaking the existing 4-method interface.

---

## Priority 1 — High Value, Low Effort

### 1.1 Comparison Tables (`compare.py`)

**What:** A CLI tool that loads `metrics.json` from multiple run directories and produces side-by-side comparison tables.

**Why:** The whole point of the platform is comparing systems. Right now you must manually compare metrics.json files.

**Output formats:** Markdown table (for papers/README), CSV (for spreadsheets), console pretty-print.

**Example:**
```bash
python compare.py \
    --runs runs/simple_agent_session/ runs/automem_session/ \
    --format markdown csv
```

**Estimated effort:** 1-2 files, ~200 lines.

---

### 1.2 AutoMem HTTP Adapter

**What:** An adapter in `systems/automem/` that talks to a running AutoMem instance.

**How AutoMem maps to our 4 methods:**

| Our Method | AutoMem Implementation |
|---|---|
| `reset()` | Use fresh `subject_id` per question (AutoMem doesn't have a delete endpoint) |
| `ingest_session()` | Per-turn `POST /memory/save` with `kind: user_statement` / `user_observation` |
| `answer()` | `POST /retrieval/search/text` with `subject_id`, `as_of_event_time` |
| `get_memory_stats()` | Collect timing metrics during ingest/answer calls |

**Key concerns:**
- Use `/memory/save` (not deprecated `/memory/events`)
- Assistant turns → `kind: "user_observation"` (not agent output)
- Date format: `"2023/04/10 (Mon) 17:50"` → `"2023-04-10T17:50:00+00:00"`
- Inter-session delay (2s) for async wake cycle
- Working memory readiness polling

**Reference:** See `AutoMem/benchmarks/run_longmemeval.py` (572 lines) for the existing AutoMem-specific harness.

**Estimated effort:** 1 adapter file + config, ~200-300 lines.

---

### 1.3 Resume Failed Runs

**What:** If a run crashes at question 300/500, be able to resume from where it stopped instead of starting over.

**How:** The runner already saves per-question JSON files. Add a `--resume` flag that checks which questions already have result files and skips them.

**Estimated effort:** ~50 lines in `runner.py`.

---

## Priority 2 — Medium Value, Medium Effort

### 2.1 Profile/Session ID Support

**What:** Extend the adapter interface with optional `profile_id` and `session_id` parameters.

**Why:** Some systems (like AutoMem) use subject-based isolation instead of a simple reset. Multi-user benchmarks will need this.

**How:** Add optional parameters to existing methods (backward compatible):
```python
def reset(self, profile_id: str | None = None) -> None: ...
def ingest_session(self, session, date, profile_id=None, session_id=None) -> IngestResult: ...
def answer(self, question, question_date, profile_id=None) -> AnswerResult: ...
```

Existing adapters that ignore these parameters continue to work.

---

### 2.2 Message-Level Ingestion Mode

**What:** Instead of feeding whole sessions, feed individual messages one at a time.

**Why:** Tests whether a system can build memory incrementally (like a real chat app). A system might score 80% on session-level but only 60% on message-level.

**New optional method:**
```python
def ingest_message(self, message: dict, date: str, session_id: str | None = None) -> IngestResult: ...
```

**New CLI mode:** `--mode message` (default remains `--mode session`).

---

### 2.3 Retrieval-Only Evaluation

**What:** Instead of asking for a full answer, test retrieval quality separately.

**Why:** Diagnoses WHERE a system fails. If retrieval is 90% accurate but QA is 60%, the problem is generation. If retrieval is 50%, the problem is storage.

**New optional method:**
```python
def retrieve(self, query: str, limit: int = 10, date: str | None = None) -> RetrievalResult: ...
```

**Metrics:** Recall@k, NDCG@k (already computed by LongMemEval's `eval_utils.py`).

**New CLI mode:** `--mode retrieve`.

---

### 2.4 Raw BM25 Baseline

**What:** A pure-Python baseline that stores raw conversation text and retrieves with BM25 keyword matching.

**Why:** Lower bound — shows what you get with zero LLM processing during ingestion.

**Dependencies:** `rank-bm25`, `nltk` (already in DESIGN.md's optional dependencies).

---

## Priority 3 — High Value, High Effort

### 3.1 Additional Benchmarks

#### LoCoMo
Long-context conversation memory benchmark. Different question types and evaluation methodology than LongMemEval.

**Effort:** New benchmark module under `benchmarks/locomo/`. Needs its own dataset loader, scorer, and metrics.

#### Custom Benchmarks
Allow users to define benchmarks from their own conversation data + questions without writing code.

---

### 3.2 Document Ingestion

**What:** Test memory systems on non-conversational text (articles, notes, reports).

**New method:**
```python
def ingest_document(self, title: str, content: str, date: str) -> IngestResult: ...
```

**Needs:** A benchmark that includes documents, not just conversations.

---

### 3.3 Cross-Session Persistence Testing

**What:** Instead of resetting between questions, maintain one profile and ingest ALL sessions across ALL questions.

**Why:** Tests scalability. A system might work with 5 sessions but degrade with 2000+.

**New workflow mode:** `--mode persistent`.

---

### 3.4 Memory Inspection

**What:** After ingestion, inspect what the system actually stored.

**New method:**
```python
def get_all_memories(self) -> list[MemoryItem]: ...
```

**Metrics:** Information loss, distortion, compression ratio.

---

## Priority 4 — Nice to Have

### 4.1 Docker Auto-Start

Automatically run `docker compose up -d` before evaluating an HTTP-based system. Health-check polling until the server is ready.

### 4.2 Concurrent Question Processing

`--workers N` flag for parallel question evaluation. Useful for HTTP-based systems that can handle concurrent requests.

### 4.3 LaTeX Export

Generate LaTeX `\begin{table}...\end{tabular}` output for direct inclusion in papers.

### 4.4 Web Dashboard

Simple HTML report with charts showing accuracy per type and efficiency breakdowns.

### 4.5 Benchmark Dataset Manager

`python run.py download --benchmark longmemeval --variant oracle` to auto-download datasets from HuggingFace.

---

## Implementation Notes

### Backward Compatibility

All future additions should follow this pattern:
- New adapter methods are **optional** (raise `NotImplementedError` by default)
- New CLI flags have sensible **defaults** (existing commands keep working)
- New dataclass fields have **default values** (existing result files remain valid)
- The core 4-method interface does NOT change — it gets extended, not replaced

### The `extra: dict` Pattern

Every result type (`IngestResult`, `AnswerResult`, `MemoryStats`) already has an `extra` dict. Use it for system-specific metrics before adding new fields to the dataclasses. This avoids interface churn.

### Extension Points

| What to Add | Where to Add It |
|---|---|
| New memory system | `systems/<name>/adapter.py` |
| New benchmark | `benchmarks/<name>/benchmark.py` + register in `run.py` |
| New CLI subcommand | `run.py` (add parser + handler function) |
| New workflow mode | `benchmarks/<name>/benchmark.py` (modify `run_question`) |
| New metrics | `memeval/metrics.py` |
| New output format | New module in `memeval/` (e.g. `report.py`) |
