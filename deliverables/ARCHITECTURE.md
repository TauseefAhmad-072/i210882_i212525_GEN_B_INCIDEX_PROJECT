# INCIDEX System Architecture (AI-4009 Rubric F1–F3)

**Product:** INCIDEX — Structured, Provenance-Backed Incident Report Intelligence  
**Team:** Tauseef Ahmad (21i-0882) & Shehbaz Karim (21i-2525) | **Supervisor:** Dr. Akhtar Jamil  
**Design Invariant:** *AI proposes structured JSON candidates; deterministic Python code verifies spans, enforces schemas, triggers abstention, aggregates counts, and mutates state.*

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    U["Web SPA / REST Client (index.html, app.js)"] --> API["FastAPI Router (cases, batch, admin)"]
    API --> AUTH["Identity & RBAC (deps.py: API Keys / X-Role)"]
    API --> DEDUP["SHA-256 Deduplication & Guard (db.py, guard.py)"]
    API --> YOLO["Optional Scene Vision X2 (detector.py: YOLOv11s)"]

    DEDUP --> PIPE["Orchestrator (pipeline.py)"]
    YOLO --> PIPE

    PIPE --> RAG["Hybrid RAG (retrieval.py: BM25 + BGE-small RRF)"]
    RAG --> CORPUS["Knowledge Corpus (taxonomy_v1.yaml, safety_docs.yaml, train_index.jsonl)"]

    PIPE --> OLLAMA["Local LLM (llm_client.py -> Ollama qwen2.5:3b-instruct)"]
    PIPE -. "Fallback if Ollama unreachable" .-> RULES["Deterministic Baseline (rules.py: rules-v1)"]

    OLLAMA --> SPAN["Deterministic Span & Schema Guard (guard.py, spans.py)"]
    RULES --> SPAN
    SPAN --> ABSTAIN["Abstention Gate (pipeline.py, review.py)"]
    ABSTAIN --> DB["SQLite Storage + Triggers (db.py: incidex.db)"]
    PIPE --> OBS["AI Observability (provenance.py -> SQLite + ai_observability.jsonl)"]
    DB --> EXP["Analytics & Outbox (aggregation.py, notify.py)"]
```

---

## 2. Three-Stage AI + Deterministic Verification Pipeline

```mermaid
flowchart TD
    IN["Raw Report Text (+ Optional Image)"] --> SCAN["1. Prompt-Injection Scan (guard.scan)"]
    SCAN --> RET["2. Hybrid RAG Retrieve (BM25 + BGE-small, k_rrf=60)"]
    RET --> EXT["3. Stage 1 LLM: Extract Fields + Verbatim Evidence (ExtractionOut)"]
    EXT --> FAC["4. Stage 2 LLM: Causal Factors + Verbatim Justification (FactorsOut)"]
    FAC --> CLS["5. Stage 3 LLM: Classify with Top-3 Neighbours & Safety Docs (ClassOut)"]

    CLS --> V1["6a. Verify Field Spans & Future Dates (guard.verify_extracted_fields)"]
    V1 --> V2["6b. Verify Factor Spans & Strip Ungrounded (guard.verify_factors)"]
    V2 --> CONF["6c. Blend Confidence: 0.5 * c_llm + 0.5 * s_nbr"]
    CONF --> GATE{"7. Confidence < 0.60 OR\nRetrieval Sim < Threshold?"}

    GATE -- "Yes" --> ABS["decision = ABSTAIN\nstatus = NEEDS_REVIEW"]
    GATE -- "No" --> BLK{"Blocking Issues?\n(injection, invalid_date, schema)"}
    BLK -- "Yes" --> NR["status = NEEDS_REVIEW"]
    BLK -- "No" --> RDY["status = READY_FOR_ANALYST"]
```

---

## 3. Case Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> NEEDS_REVIEW : "Blocking issue (abstain, injection, invalid_date, schema_invalid)"
    [*] --> READY_FOR_ANALYST : "No blocking issues"

    NEEDS_REVIEW --> UNDER_REVIEW : "PATCH /cases/{id} (analyst edit / confirm / acknowledge)"
    READY_FOR_ANALYST --> UNDER_REVIEW : "PATCH /cases/{id} (analyst edit)"
    UNDER_REVIEW --> UNDER_REVIEW : "Subsequent PATCH edits"

    READY_FOR_ANALYST --> APPROVED : "POST /approve (supervisor/admin, 0 blocking issues)"
    UNDER_REVIEW --> APPROVED : "POST /approve (supervisor/admin, 0 blocking issues)"

    NEEDS_REVIEW --> RETURNED : "POST /return"
    READY_FOR_ANALYST --> RETURNED : "POST /return"
    UNDER_REVIEW --> RETURNED : "POST /return"
    RETURNED --> UNDER_REVIEW : "PATCH /cases/{id}"
    RETURNED --> NEEDS_REVIEW : "POST /reprocess"
    READY_FOR_ANALYST --> NEEDS_REVIEW : "POST /reprocess"
    UNDER_REVIEW --> READY_FOR_ANALYST : "POST /reprocess?force=true"

    APPROVED --> [*] : "Locked (HTTP 409 on edit/reprocess/return)"
```

---

## 4. Database Schema (`apps/api/app/db.py`)

INCIDEX persists operational, workflow, and observability records in SQLite (`data/incidex.db`), with trigger-enforced audit immutability:

| Table / Trigger | Columns & Constraints | Purpose |
|---|---|---|
| **`cases`** | `id TEXT PK`, `source_id TEXT`, `text TEXT NOT NULL`, `status TEXT NOT NULL`, `record_json TEXT NOT NULL`, `created_at TEXT NOT NULL`, `updated_at TEXT NOT NULL`, `text_hash TEXT`, `assignee TEXT` (`idx_cases_hash` on `text_hash`) | Stores raw narrative, current workflow state, normalized SHA-256 hash for duplicate detection (`HTTP 409`), and serialized `IncidentRecord` JSON. |
| **`audit`** | `id INTEGER PK AUTOINCREMENT`, `case_id TEXT NOT NULL`, `ts TEXT NOT NULL`, `actor TEXT NOT NULL`, `role TEXT NOT NULL`, `action TEXT NOT NULL`, `prev_state TEXT`, `new_state TEXT`, `detail_json TEXT` | Complete history of `created`, `edited`, `reprocessed`, `assigned`, `approved`, `returned` transitions. |
| **`audit_no_update` / `audit_no_delete`** | `BEFORE UPDATE ON audit` / `BEFORE DELETE ON audit` $\rightarrow$ `RAISE(ABORT, 'audit log is append-only')` | Database-level immutability guard; prevents modification or deletion of compliance logs even outside the API. |
| **`jobs`** | `id TEXT PK`, `status TEXT NOT NULL`, `total INTEGER`, `done INTEGER`, `skipped INTEGER`, `failed INTEGER`, `case_ids TEXT`, `errors TEXT`, `actor TEXT`, `created_at TEXT`, `updated_at TEXT` | Tracks asynchronous CSV/JSONL/JSON batch processing jobs (`queued`, `running`, `completed`, `failed`). |
| **`outbox`** | `id INTEGER PK AUTOINCREMENT`, `ts TEXT`, `to_addr TEXT`, `subject TEXT`, `body TEXT`, `status TEXT`, `error TEXT`, `case_id TEXT` | Stores email assignment and digest dispatches (`sent`, `not_configured`, `failed`). |
| **`ai_observability`** | `id INTEGER PK AUTOINCREMENT`, `ts TEXT NOT NULL`, `case_id TEXT`, `component TEXT NOT NULL`, `model_name TEXT NOT NULL`, `prompt_version TEXT`, `latency_ms INTEGER NOT NULL`, `cost_usd REAL DEFAULT 0.0`, `status TEXT NOT NULL`, `error TEXT` (`idx_ai_obs_case`) | Records every LLM, embedding, and YOLO inference call; mirrored in append-only [`logs/ai_observability.jsonl`](file:///e:/GenProject/incidex/logs/ai_observability.jsonl). |

---

## 5. AI vs. Deterministic Responsibility Matrix

| Component | AI Module & Behaviour | Deterministic Code & Module | Failure Mode & Fallback |
|---|---|---|---|
| **Intake & Security** | *None* | `cases.py` (length, PDF text-layer check), `db.text_hash` (dedup), `guard.scan` (5 prompt-injection regexes). | Scanned PDF $\rightarrow$ HTTP 422; Duplicate $\rightarrow$ HTTP 409; Injection $\rightarrow$ `possible_prompt_injection` lock. |
| **Scene Vision (X2)** | `detector.py`: YOLOv11s (`industrial_best.pt`, `traffic_best.pt`) predicts bounding boxes & class scores. | `_domain_score` picks domain (`auto` + traffic keyword prior `+0.05`); saves annotated JPEG; logs `Provenance(method="yolo")`. | Missing `.pt` weights or invalid image $\rightarrow$ graceful `yolo_available=false` fallback; narrative pipeline still runs. |
| **Hybrid Retrieval** | `retrieval.py`: `BAAI/bge-small-en-v1.5` encodes 384-d unit-norm dense vectors. | `BM25Okapi` lexical scoring; `reciprocal_rank_fusion(k_rrf=60)`; `retrieve()` enforces cosine abstention threshold. | Offline Hugging Face / missing embedder $\rightarrow$ seamless fallback to BM25-only scoring (`bm25_score > 0`). |
| **Field Extraction** | `llm_client.py` + `prompts.py`: `qwen2.5:3b-instruct` returns JSON-schema constrained `ExtractionOut`. | `_structured()` retries once on `ValidationError`; `guard.verify_extracted_fields()` runs `spans.locate_span()` + future-date check. | Ollama unreachable $\rightarrow$ `rules.run()` (`rules_fallback`); unverified span $\rightarrow$ field nulled + `evidence_not_found`. |
| **Causal Factors** | `qwen2.5:3b-instruct` proposes `FactorsOut` conditioned on top-6 retrieved factor definitions. | `guard.verify_factors()` requires verbatim substring match in report text and deduplicates codes. | Ungrounded factor $\rightarrow$ stripped to `rejected_factors[]` + `factor_rejected`; invalid JSON $\rightarrow$ `factor_stage_failed`. |
| **Classification & Abstention** | `qwen2.5:3b-instruct` proposes `ClassOut` conditioned on top-3 neighbours & top-3 safety docs. | Confidence blended (`0.5 * c_llm + 0.5 * s_nbr`); `pipeline.py` & `review.py` enforce confidence (`<0.60`) and retrieval thresholds. | Low confidence or low similarity $\rightarrow$ `decision="ABSTAIN"`, `status="NEEDS_REVIEW"`. |
| **Review, Analytics & Export** | *None* | `review.apply_edit()` revalidates edits & records `method="human"`; `aggregation.py` computes counts, CSV, and Parquet. | Blocking issues present $\rightarrow$ `POST /approve` returns HTTP 409. |
