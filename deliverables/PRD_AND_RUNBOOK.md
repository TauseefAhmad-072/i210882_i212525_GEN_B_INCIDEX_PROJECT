# INCIDEX Product Requirements Document (PRD), User Guide & Deployment Runbook (AI-4009 Rubric E5)

**Product:** INCIDEX — Multimodal Incident Document Extraction & eXplanation (`v0.2.0`)  
**Team:** Tauseef Ahmad (21i-0882) & Shehbaz Karim (21i-2525) | **Supervisor:** Dr. Akhtar Jamil  
**Course:** FAST-NUCES AI-4009 Generative AI (Pure Product Track)

---

## Part 1: Product Requirements Document (PRD)

### 1.1 Product Vision & Scope
INCIDEX transforms unstructured safety incident narratives (and optional scene photographs) into schema-validated, span-grounded, taxonomy-classified records with deterministic abstention, human-in-the-loop review, immutable audit trails, and aggregated analytics—running 100% locally on open-weight models (`qwen2.5:3b-instruct`, `BAAI/bge-small-en-v1.5`, YOLOv11s) at `$0.00` per-request API cost.

### 1.2 Target Personas

| Persona | Role Header / Key Scope | Primary Goals | Key Pain Points Solved |
|---|---|---|---|
| **Safety Analyst** | `analyst` | Intake text/PDF/CSV/photo reports, verify extracted fields and highlighted spans, correct or confirm abstained classifications, resolve prompt-injection flags, assign cases. | Eliminates manual copy-paste coding; surfaces verbatim source quotes and top-5 similar historical cases. |
| **Safety Supervisor** | `supervisor` | Triage `READY_FOR_ANALYST` / `UNDER_REVIEW` queues, enforce blocking-issue resolution, lock `APPROVED` compliance records, review daily digests, inspect audit logs. | Prevents unverified AI hallucinations or prompt-injected records from entering official safety statistics. |
| **Platform Admin** | `admin` | Configure `INCIDEX_*` runtime thresholds, manage API keys/CORS/SMTP, monitor `/health`, `/metrics`, `/observability`, and batch job queues. | Provides deterministic fallback (`rules-v1`), per-call AI latency/cost logging, and single-command Docker/Cloudflare deployment. |

### 1.3 Functional Requirements & Acceptance Criteria

#### Core Features (F1–F9 — Implemented & Verified)

| ID | Feature | Requirement & Deterministic Acceptance Criteria | Status |
|---|---|---|---|
| **F1** | **Single & Batch Intake** | Analysts submit plain text (`>= 20` and `<= 20,000` chars), `.txt`, text-layer `.pdf`, JSON batch, or `.csv`/`.jsonl` files (up to `max_batch=500`). Duplicate narratives (normalized SHA-256 `text_hash`) return `HTTP 409` unless `allow_duplicate=true`. Scanned PDFs lacking a text layer return `HTTP 422` citing X1. | **Built & Tested** |
| **F2** | **Structured Field Extraction + Evidence Spans** | Extracts `summary` (20–400 chars), `event_date` (ISO `YYYY-MM-DD`), `location`, `activity`, and `injury_or_damage` (`nature`, `body_part`, `severity`). Code computes character offsets (`start`, `end`, `quote`) via `locate_span()` and verifies `text[start:end] == quote`. Ungrounded fields are cleared to `null` with `evidence_not_found`. | **Built & Tested** |
| **F3** | **Schema & Invariant Validation** | Validates outputs against strict Pydantic schemas (`ExtractionOut`, `FactorsOut`, `ClassOut`, `Incident`) and `taxonomy_v1.yaml` enums (`6` incident types, `10` event categories, `9` causal factors, `4` severities). Future dates trigger blocking `invalid_date` and null the date. Schema failures retry once with validation error feedback. | **Built & Tested** |
| **F4** | **Causal Factor Inference with Span Guard** | Infers contributing factors from the 9-code taxonomy (`factors.py`/`pipeline.py`) paired with verbatim `justification` strings. Any factor lacking a verbatim substring match in the source text is stripped into `rejected_factors[]` and logged with `factor_rejected`. | **Built & Tested** |
| **F5** | **Hybrid RAG Classification & Abstention** | Classifies `incident_type` and `event_category` conditioned on Hybrid BM25 + `BAAI/bge-small-en-v1.5` RRF ($k=60$) retrieval over `taxonomy_v1.yaml`, `safety_docs.yaml`, and 1,690 disjoint cases (`train_index.jsonl`). Blends LLM confidence with neighbour agreement (`0.5 * c_llm + 0.5 * s_nbr`). Sets `decision="ABSTAIN"` and `status="NEEDS_REVIEW"` if confidence `< 0.60` (`low_confidence`) or top cosine similarity `< threshold` (`low_retrieval_similarity`). | **Built & Tested** |
| **F6** | **Side-by-Side Review UI & Human Edits** | Built-in SPA (`apps/api/app/static/`) renders original narrative with clickable `<mark>` evidence highlights beside editable form fields, factor add/remove (added factors require verbatim quote), issue badges, and similar cases. `PATCH /api/v1/cases/{id}` revalidates edits, appends `method="human"` provenance, and sets `UNDER_REVIEW`. | **Built & Tested** |
| **F7** | **Supervisor Approval & Immutable Audit Log** | Only `supervisor` or `admin` can `POST /api/v1/cases/{id}/approve`. Approval returns `HTTP 409` if any blocking issue (`schema_invalid`, `invalid_date`, `low_confidence`, `low_retrieval_similarity`, `possible_prompt_injection`) remains unresolved. `APPROVED` cases are locked against edits. SQLite triggers (`audit_no_update`, `audit_no_delete`) enforce append-only audit rows. | **Built & Tested** |
| **F8** | **Aggregates & Exports** | `GET /api/v1/aggregate?scope=approved|all` computes deterministic counts by `incident_type`, `event_category`, `severity`, `factor`, `month`, and `status`. `GET /api/v1/export.csv` and `GET /api/v1/export.parquet` export flat tabular datasets. | **Built & Tested** |
| **F9** | **Assignment & Digest Notifications** | `POST /api/v1/cases/{id}/assign` and `POST /api/v1/notifications/digest` dispatch via SMTP when `INCIDEX_SMTP_HOST` is configured, or persist cleanly in SQLite `outbox` with status `not_configured`. | **Built & Tested** |

#### Extended Features (X1–X4)

| ID | Feature | Scope & Current Implementation Status |
|---|---|---|
| **X1** | **Scanned PDF OCR + VLM** | **Not Implemented (Roadmap).** Scanned/image-only PDFs (`< 20` extracted text chars) are deterministically rejected with `HTTP 422`: *"PDF has no text layer. Scanned PDFs need the Extended OCR path (X1)."* |
| **X2** | **Scene Photograph Hazard & Damage Detection** | **Implemented & Verified.** `POST /api/cases/analyze-multimodal` (and `/api/v1/cases/analyze-multimodal`) runs local YOLOv11s detectors (`industrial_best.pt`: 5 hazard classes, mAP@50 `0.6538`; `traffic_best.pt`: 5 damage tiers, mAP@50 `0.6780`), saves annotated JPEGs to `/uploads/`, and injects `<visual_evidence>` context into LLM prompts without relaxing text-span verification. |
| **X3** | **Role-Aware Conversational Assistant** | **Future Extension.** Interactive tool-calling chat over approved aggregates. |
| **X4** | **Video Clip Keyframe Summarisation** | **Future Extension.** Keyframe extraction + scene detection on incident video clips. |

### 1.4 Non-Functional Requirements
- **Latency SLA:** End-to-end text pipeline `p95 < 30 s` (achieved `5.53 s` p95 with `fewshot_3b`; `0.06 s` with `rules-v1`; `4.1–6.5 ms` GPU inference for YOLOv11s).
- **Cost & Sovereignty:** `$0.00` external API cost; zero data leaves localhost unless explicitly exposed via tunnel/proxy.
- **Security:** Regex guard scans 5 prompt-injection families (`ignore_instructions`, `role_override`, `template_tokens`, `output_hijack`, `approval_pressure`); UI renders all text as DOM text nodes (`textContent`) to prevent XSS; optional `INCIDEX_API_KEYS` enforces key-bound RBAC (`HTTP 401` on missing/invalid key).

---

## Part 2: REST API Contract Summary (`v0.2.0`)

Base URL: `http://127.0.0.1:8000` | Interactive Swagger: `/docs` | OpenAPI JSON: `/openapi.json`  
Full contract reference: [`docs/API.md`](file:///e:/GenProject/incidex/docs/API.md).

| Method | Path | Role | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Engine status (`effective_backend`: `llm`/`rules`, `ollama_reachable`, `models_missing`, `taxonomy`). |
| `GET` | `/api/v1/taxonomy` | Any | Controlled codes for `incident_types`, `event_categories`, `factors`, `severities`. |
| `GET` | `/api/v1/me` | Any | Resolved `{user, role}` from `X-API-Key` or demo headers (`X-Role`, `X-User`). |
| `POST` | `/api/v1/extract` | Any | Stateless pipeline run returning `IncidentRecord` (no DB write). |
| `POST` | `/api/v1/cases` | Any | Create & process single report (`?allow_duplicate=false`); `409` on duplicate. |
| `POST` | `/api/v1/cases/upload` | Any | Multipart `.txt` or text-layer `.pdf` intake (`422` on scanned PDF). |
| `POST` | `/api/cases/analyze-multimodal` | Any | Multipart form (`text`, optional `image`, `domain=auto\|industrial\|traffic`) running YOLOv11s + text pipeline. Also mounted at `/api/v1/cases/analyze-multimodal`. |
| `POST` | `/api/v1/cases/batch` | Any | Queue async JSON batch job (`max 500` items) $\rightarrow$ `Job` ID. |
| `POST` | `/api/v1/cases/batch/upload` | Any | Upload `.csv` (`text_col`, `id_col`) or `.jsonl` $\rightarrow$ async `Job` ID. |
| `GET` | `/api/v1/jobs`, `/api/v1/jobs/{id}` | Any | Poll batch job progress (`queued \| running \| completed \| failed`). |
| `GET` | `/api/v1/cases` | Any | Search & paginate (`status`, `event_category`, `incident_type`, `assignee`, `q`, `limit`, `offset`, `sort`). |
| `GET` | `/api/v1/cases/{id}` | Any | Full `Case` + `record` + append-only `audit[]`. |
| `GET` | `/api/v1/cases/{id}/similar?k=5` | Any | Top-`k` reference training cases, `hybrid_docs` (RRF scores), and local DB matches. |
| `PATCH` | `/api/v1/cases/{id}` | Any | Analyst edit (`confirm_classification`, `acknowledge_flags`, `add_factors`, `remove_factors`, fields); `409` if `APPROVED`. |
| `POST` | `/api/v1/cases/{id}/reprocess` | Any | Re-run pipeline (`?force=true` to overwrite `UNDER_REVIEW` edits); `409` if `APPROVED`. |
| `POST` | `/api/v1/cases/{id}/assign` | Any | Assign email `{email}` + queue/send outbox notification. |
| `POST` | `/api/v1/cases/{id}/approve` | `supervisor`, `admin` | Lock case (`APPROVED`); `409` if blocking issues remain. |
| `POST` | `/api/v1/cases/{id}/return` | Any | Return case with `{reason}` (`RETURNED`). |
| `GET` | `/api/v1/aggregate` | Any | Aggregated counts (`?scope=approved\|all`). |
| `GET` | `/api/v1/export.csv`, `/export.parquet` | Any | Download flat CSV or Apache Parquet (`?scope=approved\|all`). |
| `GET` | `/api/v1/metrics` | Any | Live DB metrics (`abstention_rate`, `approved_without_edits_rate`, `mean_human_field_edits`, latency p50/p95). |
| `GET` | `/api/v1/observability` | Any | Query per-call AI observability logs (`case_id`, `component`, `limit`). |
| `POST` | `/api/v1/notifications/digest` | `supervisor`, `admin` | Trigger review digest email/outbox entry. |
| `GET` | `/api/v1/notifications`, `/audit.csv` | `supervisor`, `admin` | View outbox queue and download full append-only audit CSV. |

---

## Part 3: End-User Guide

1. **Check Engine & Role (Header Bar):** Confirm the top-right status pill reads `LLM` (when Ollama is running) or `Rules fallback` (offline fallback). Use **Settings** to switch demo roles (`analyst`, `supervisor`, `admin`), set API keys if enabled, or configure backend URL.
2. **Submit a Single or Multimodal Report (`#/new`):**
   - Paste an incident narrative (minimum 20 characters), upload a `.txt`/text-layer `.pdf`, or attach an optional scene photograph (selecting `auto`, `industrial`, or `traffic` domain).
   - Click **Analyse report**. You are redirected to `#/case/{id}` upon completion.
   - For bulk ingestion, upload a `.csv` or `.jsonl` batch and watch the live progress bar (`GET /api/v1/jobs/{id}`).
3. **Review Evidence, Resolve Issues & Edit (`#/case/{id}`):**
   - Inspect the left pane for the raw narrative with color-coded `<mark>` evidence highlights and any annotated YOLOv11s scene bounding boxes.
   - Check the **Issues** banner:
     - `low_confidence` / `low_retrieval_similarity` (`ABSTAIN`): Review top-5 similar reference cases, adjust `event_category` / `incident_type` if needed, or tick **Confirm classification**.
     - `possible_prompt_injection`: Read the raw text carefully for embedded instructions, then tick **Acknowledge flags** once verified safe.
     - `factor_rejected` / `evidence_not_found`: Informational alerts showing AI proposals that failed verbatim span verification.
   - Press **`Ctrl+S`** or click **Save edits** to revalidate and record human provenance (`UNDER_REVIEW`).
4. **Approve & Lock (Supervisor Only):** Once all blocking issues are cleared, click **Approve** to lock the record (`APPROVED`) and append an immutable audit event.
5. **Analytics & Compliance Export (`#/dashboard` & `#/admin`):** Inspect category/severity/factor distributions (`Approved only` vs `All`), export CSV or Parquet reports, inspect the email outbox, and download the full `incidex_audit.csv`.

---

## Part 4: Step-by-Step Deployment Runbook

### Option A: Local Bare-Metal Run (Windows PowerShell & Linux/macOS/WSL)

1. **Prerequisites:** Python 3.12, Ollama (`https://ollama.com`), and optional NVIDIA GPU (6–12 GB VRAM for local LLM + YOLO).
2. **Initial Setup & Model Pull:**
   ```powershell
   # Windows PowerShell
   .\setup.ps1
   # Linux / macOS / WSL
   ./setup.sh
   ```
   *(Add `-ML` on Windows or `--ml` on Linux to install PyTorch CUDA + `peft`/`bitsandbytes` for QLoRA/vision training.)*
3. **Configure Environment:**
   ```powershell
   Copy-Item .env.example .env
   # Recommended Stage D calibrated abstention threshold:
   # INCIDEX_RETRIEVAL_SIMILARITY_THRESHOLD=0.65
   ```
4. **Start Ollama & API Server:**
   ```powershell
   ollama serve               # in terminal 1 (ensure qwen2.5:3b-instruct is pulled)
   .\run.ps1                  # in terminal 2 (or ./run.sh on Linux/macOS)
   ```
5. **Verify Health & Tests:**
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   .\.venv\Scripts\python.exe -m pytest apps\api\tests -v
   ```

### Option B: Docker Compose Production Stack

Defined in [`docker-compose.yml`](file:///e:/GenProject/incidex/docker-compose.yml) and [`apps/api/Dockerfile`](file:///e:/GenProject/incidex/apps/api/Dockerfile):

1. **Ensure Host Ollama is Listening (Recommended for Windows RTX 3060 Host):**
   Set `OLLAMA_HOST=0.0.0.0` if needed and start `ollama serve` on the host. The container connects via `INCIDEX_OLLAMA_URL=http://host.docker.internal:11434`.
   *(Alternatively, run a containerized GPU Ollama sidecar via `docker compose --profile bundled-ollama up --build`.)*
2. **Build & Launch:**
   ```bash
   docker compose up -d --build
   ```
   Persistent volumes mount `./data:/data`, `./logs:/logs`, `./ml/models:/models:ro`, `./apps/api/app/static/uploads:/srv/app/static/uploads`, and `hf_cache:/root/.cache/huggingface`.
3. **Verify Container Health:**
   ```bash
   docker compose ps
   curl http://127.0.0.1:8000/health
   ```

### Option C: Public HTTPS Tunnel Deployment (`cloudflared` / `ngrok`)

Use [`scripts/deploy_public.ps1`](file:///e:/GenProject/incidex/scripts/deploy_public.ps1) to expose the local Docker or uvicorn stack over HTTPS for live grading/evaluation:

```powershell
# Install cloudflared once (no account required):
winget install --id Cloudflare.cloudflared -e

# Mode 1: Start Docker Compose stack (if not healthy) and open Cloudflare Quick Tunnel
.\scripts\deploy_public.ps1

# Mode 2: Start local .venv uvicorn server and open Cloudflare Quick Tunnel
.\scripts\deploy_public.ps1 -StartMode local

# Mode 3: Use ngrok on an already-running port 8000 stack
.\scripts\deploy_public.ps1 -Provider ngrok -StartMode none
```

**Production Hardening Checklist Before Public Exposure:**
1. Set `INCIDEX_API_KEYS="analyst-secret:analyst:ana,sup-secret:supervisor:sam"` in `.env` so demo `X-Role` headers are disabled and unauthenticated requests receive `HTTP 401`.
2. Restrict `INCIDEX_CORS_ORIGINS` to trusted frontend origins rather than `*`.
3. Set `INCIDEX_RETRIEVAL_SIMILARITY_THRESHOLD=0.65` for 100% OOS abstention.
4. Set `INCIDEX_PUBLIC_URL` to the assigned HTTPS URL so email assignment links point to the live host.
5. Verify `GET /health` returns `"status": "ok"` and `"effective_backend": "llm"`.
