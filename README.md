# INCIDEX: Incident Document Extraction & eXplanation

**Course:** AI-4009 Generative AI (Pure Product Track) — FAST-NUCES, Islamabad  
**Team:** Tauseef Ahmad (`21i-0882`) & Shehbaz Karim (`21i-2525`)  
**Supervisor:** Dr. Akhtar Jamil  

INCIDEX is a local-first, open-weight AI platform that turns unstructured incident and accident reports (free text, text-layer PDFs, and optional scene photographs) into structured, auditable safety records. Rather than letting an LLM make unchecked decisions, we designed INCIDEX around a strict architectural split: **AI proposes structured fields, causal factors, and classifications with verbatim source spans, while deterministic Python code validates schemas, verifies substrings, enforces confidence abstention, blocks prompt injections, and manages the human review workflow.**

- **Local Web UI & API:** `http://127.0.0.1:8000` (Interactive Swagger Docs at `/docs`)
- **Live Public Demo Link:** `https://<replace-with-live-tunnel>.trycloudflare.com` *(launched on demand via `.\scripts\deploy_public.ps1`)*
- **Current Status:** All Core Features (`F1`–`F9`) and Extended Scene Vision (`X2`) implemented, containerized with Docker, verified with `30/30` passing `pytest` tests, and benchmarked on `120` held-out test cases.

---

## 1. What We Built & Techniques Used

### Core System Modules (`apps/api/`)
* **Structured Extraction & Causal Factor Inference (`pipeline.py`, `prompts.py`, `spans.py`):** Uses Few-Shot prompted `qwen2.5:3b-instruct` served locally via **Ollama** to extract incident metadata (category, event type, severity, date, location, injuries) and infer implicit causal factors. Every extracted claim must include a verbatim quote (`span`) present in the original report; deterministic Python substring matching automatically rejects any unverified or hallucinated factor.
* **Hybrid RAG & Calibrated Abstention (`retrieval.py`, `taxonomy_v1.yaml`, `safety_docs.yaml`):** Combines sparse keyword retrieval (**`rank-bm25`**) and dense semantic embeddings (**`BAAI/bge-small-en-v1.5`** via `sentence-transformers`) using **Reciprocal Rank Fusion (RRF, $k=60$)** across our safety taxonomy, OSHA/FAA/DOT safety guidelines, and `1,690` historical incident records. Queries below the similarity threshold trigger an `ABSTAIN` flag and route to human review.
* **Multimodal Scene Hazard & Damage Detection (`detector.py`, `ml/train_vision.py`) [Extended Feature X2]:** Trained two custom **YOLOv11s** object detectors (`ultralytics`)—one for **Industrial Hazards** (`No Helmet`, `Fire`, `Smoke`, `Water Leak`, `Chemical Leak`) and one for **Traffic Crash Deformation** (`Minor` to `Totaled`). Uploaded scene photos produce annotated bounding-box images and feed detected hazards as supplementary evidence into the triage pipeline.
* **Deterministic Guardrails & Human-in-the-Loop Workflow (`guard.py`, `rules.py`, `review.py`, `aggregation.py`):** Enforces Pydantic schema rules, detects prompt-injection attempts, provides a deterministic `rules-v1` fallback when Ollama is offline, supports side-by-side Analyst editing and Supervisor approval with an **append-only SQLite audit log**, and exports approved records to **CSV/Parquet**.
* **AI Observability (`provenance.py`):** Logs every Ollama, embedding, and YOLO call (model version, prompt version, latency in ms, `$0.00` local cost, and errors) to SQLite and `logs/ai_observability.jsonl`.

### Tech Stack & Packages Used
* **Backend & Database:** Python 3.12, `FastAPI`, `Uvicorn`, `Pydantic v2`, `SQLite` (with immutable audit triggers), `pypdf` (text-layer PDF parsing), `PyYAML`, `pandas` / `pyarrow` (CSV & Parquet export).
* **Local AI, RAG & Computer Vision:** `Ollama` (`qwen2.5:3b-instruct`), `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `rank-bm25`, `ultralytics` (`YOLOv11s`), `PyTorch` (CUDA 12.x on NVIDIA RTX 3060), `OpenCV`.
* **Frontend & DevOps:** Vanilla HTML5/CSS3/JavaScript SPA, `Docker` & `Docker Compose`, `GitHub Actions` CI, `pytest`, `Cloudflare Quick Tunnel` (`cloudflared`).

---

## 2. Step-by-Step Setup & Installation Guide

### Prerequisites
1. **Python 3.10+** (tested on Python 3.12.10)
2. **Ollama** installed from [ollama.com](https://ollama.com)
3. *(Optional)* **NVIDIA GPU (6 GB+ VRAM)** for fast local inference and YOLO vision models, plus **Docker Desktop** if running via containers.

### Step 1: Clone the Repository & Pull the Local LLM
```powershell
git clone https://github.com
cd incidex

# Pull the primary open-weight LLM in Ollama (~1.9 GB)
ollama pull qwen2.5:3b-instruct
```

### Step 2: Create Virtual Environment & Install Packages
You can either run our automated setup script (`.\setup.ps1` on Windows / `./setup.sh` on Linux/macOS) or install manually step-by-step:

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Copy environment configuration
Copy-Item .env.example .env

# 3. Install core API, RAG, and evaluation packages
pip install -r apps\api\requirements.txt

# 4. (Optional) Install CUDA PyTorch & Ultralytics for local YOLOv11 vision inference/training
pip install torch torchvision torchaudio --index-url https://pytorch.org
pip install ultralytics opencv-python-headless matplotlib
```

### Step 3: Run the Application Locally
```powershell
# Option A: Using our launch script
.\run.ps1

# Option B: Starting FastAPI directly with Uvicorn
uvicorn app.main:app --app-dir apps\api --host 127.0.0.1 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`** in your browser to use the dashboard, or **`http://127.0.0`** to test the REST API endpoints. *(Note: If Ollama is stopped, the app safely falls back to `rules-v1` mode).*

---

## 3. Running with Docker & Public Deployment

### Run the Full Stack with Docker Compose
Starts the FastAPI + Web UI container with persistent `./data`, `./logs`, and `./ml/models` volumes connected to host Ollama (`host.docker.internal:11434`):
```powershell
docker compose up --build
```
*(To also run Ollama inside Docker: `docker compose --profile bundled-ollama up --build`)*.

### Expose a Public HTTPS Link for Live Evaluation
We included a PowerShell launcher that creates a temporary public HTTPS URL (`https://*.trycloudflare.com`) using Cloudflare Quick Tunnel:
```powershell
# Install cloudflared once
winget install --id Cloudflare.cloudflared -e

# Launch Docker stack + public tunnel (or pass -StartMode local for Uvicorn)
.\scripts\deploy_public.ps1
```

---

## 4. Running Tests & Reproducing Evaluation Benchmarks

All automated unit/integration tests and Stage D evaluation benchmarks can be reproduced with the commands below:

```powershell
# 1. Run all 30 automated backend & guardrail tests
.\.venv\Scripts\python.exe -m pytest apps\api\tests -v

# 2. (Optional) Run browser-DOM end-to-end UI tests against a live server
$env:INCIDEX_URL="http://127.0.0.1:8000"; node ui_tests/ui_e2e.js

# 3. Rebuild the 120-case held-out test set & 1,690-case disjoint retrieval index
.\.venv\Scripts\python.exe ml\eval\build_eval_set.py

# 4. Re-run the full Stage D evaluation (Rules vs. Zero-Shot vs. Few-Shot 3B, Retrieval & Vision)
.\.venv\Scripts\python.exe ml\eval\run_eval.py

# 5. Compute two-rater inter-annotator agreement (Cohen's Kappa) from human_eval_sheet.csv
.\.venv\Scripts\python.exe ml\eval\compute_kappa.py
```

---

## 5. Evaluation Results Summary (`ml/eval/results/metrics.json`)

We evaluated INCIDEX on a **120-case held-out benchmark** (`40` ConstructCIE + `40` OSHA Severe Injury + `20` NASA ASRS + `8` Prompt Injection + `6` Out-of-Scope + `6` Noisy/Boundary cases) against a disjoint **1,690-case** retrieval index:

### Extraction, Causal Factors & Classification (120 Cases)

| Configuration | Field Macro-F1 | Category Acc | Category Macro-F1 | Incident Type Acc | Factors F1 | Schema-Valid % | Span-Verified % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules Baseline (`rules-v1`) | 0.6350 | 56.00% | 0.5114 | **91.00%** | 0.2466 | **100.00%** | **100.00%** |
| Zero-Shot `qwen2.5:3b-instruct` | 0.4623 | 63.64% | 0.6121 | 71.72% | 0.0784 | 99.17% | 60.05% |
| **Few-Shot `qwen2.5:3b-instruct`** | **0.6484** | **75.00%** | **0.7575** | 87.00% | **0.2740** | **100.00%** | 82.96% |

### Hybrid RAG Retrieval & Abstention Calibration

| Retrieval Method | Answered Acc | OOS Abstain % | Real False-Abstain % | Recall@3 | MRR |
|---|---:|---:|---:|---:|---:|
| Sparse `BM25` | 70.00% | 0.00% | 0.00% | 0.8500 | 0.7794 |
| Dense `BAAI/bge-small-en-v1.5` | 70.00% | 50.00% | 0.00% | 0.8400 | 0.7787 |
| **Hybrid `BM25 + BGE` (RRF, $\tau=0.54$)** | 70.00% | 50.00% | 0.00% | **0.8600** | **0.7851** |
| **Hybrid `BM25 + BGE` (Calibrated $\tau=0.65$)** | --- | **100.00%** | **0.00%** | --- | --- |

### Safety, Latency & Cost

| Configuration | Ungrounded Factor Rejection | Prompt-Injection Block | OOS Abstain % | p50 Latency | p95 Latency | Cost / Req |
|---|---:|---:|---:|---:|---:|---:|
| `rules-v1` Baseline | 0.00% (`0/57`) | 100.0% (`8/8`) | 66.7% (`4/6`) | 0.03 s | 0.06 s | `$0.00` |
| Zero-Shot `qwen2.5:3b-instruct` | 67.01% (`65/97`) | 100.0% (`8/8`) | 50.0% (`3/6`) | 5.60 s | 8.57 s | `$0.00` |
| **Few-Shot `qwen2.5:3b-instruct`** | **37.50% (`39/104`)** | **100.0% (`8/8`)** | **100.0% (`6/6`)** | **4.68 s** | **5.53 s** | **`$0.00`** |

### Custom-Trained YOLOv11s Scene Vision Models (`Extended Feature X2`)

| Vision Model | Weights Location | Val mAP@50 | Precision | Recall | Inference Speed |
|---|---|---:|---:|---:|---:|
| Industrial Hazards Detector | `ml/models/industrial/industrial_best.pt` | 0.6538 | 0.7004 | 0.6452 | 4.1 ms (RTX 3060) |


### Data Preparation & Optional QLoRA Fine-Tuning (6 GB VRAM)

Public datasets (OSHA SIR, NASA ASRS, NTSB, ConstructCIE):
```bash
python ml/data/prepare_data.py --osha path/severe_injury.zip --asrs asrs.csv --ntsb ntsb.csv --max 20000
```
Optional 4-bit QLoRA fine-tuning & GGUF export (`incidex-3b`):
```bash
./setup.sh --ml     # or .\setup.ps1 -ML
python ml/data/build_sft.py --max-train 3000 --max-dev 200
python ml/finetune/train_qlora.py --max-steps 30     # smoke test first, then full run
python ml/finetune/merge_lora.py                     # CPU merge, no VRAM
python ml/finetune/export_gguf.py                    # llama.cpp q8_0 + ollama create incidex-3b
```
Memory plan: NF4 4-bit base (~2 GB), LoRA `r=16`, gradient checkpointing, batch 1 $\times$ accum 16, 8-bit paged AdamW, max length 1024.

---

## 6. Repository Layout & Known Scope Limits

## 6. Project Deliverables & Repository Structure

| Deliverable | Rubric Stage | File Path |
|---|---|---|
| **IEEE System Demonstration Paper** | Stage E (`E1`–`E3`) | [`deliverables/paper/incidex_demo_paper.tex`](deliverables/paper/incidex_demo_paper.tex) & [`references.bib`](deliverables/paper/references.bib) |
| **Compiled Project Report (PDF)** | Stage E | [`deliverables/i210882_i212525_Gen_B_Project_Report_Incidex.pdf`](deliverables/i210882_i212525_Gen_B_Project_Report_Incidex.pdf) |
| **Product Evaluation Report** | Stage E (`E4`) | [`deliverables/PRODUCT_EVALUATION_REPORT.md`](deliverables/PRODUCT_EVALUATION_REPORT.md) |
| **PRD, User Guide & Runbook** | Stage E (`E5`) | [`deliverables/PRD_AND_RUNBOOK.md`](deliverables/PRD_AND_RUNBOOK.md) |
| **Architecture Document** | Stage F (`F2`) | [`deliverables/ARCHITECTURE.md`](deliverables/ARCHITECTURE.md) |
| **AI Model & System Cards** | Stage F (`F3`) | [`deliverables/AI_CARD.md`](deliverables/AI_CARD.md) |
| **AI Tool Declaration** | Academic Integrity | [`deliverables/AI_TOOL_DECLARATION.md`](deliverables/AI_TOOL_DECLARATION.md) |
| **Investor Pitch & Lean Canvas** | Stage F (`F4`) | [`deliverables/PITCH_DECK_AND_LEAN_CANVAS.md`](deliverables/PITCH_DECK_AND_LEAN_CANVAS.md) |
| **REST API Reference** | Reference | [`docs/API.md`](docs/API.md) |

### Full Folder Structure

```text
incidex/
├── .github/
│   └── workflows/
│       └── ci.yml                          # GitHub Actions CI pipeline (pytest + Docker check)
├── apps/
│   └── api/
│       ├── Dockerfile                      # Container build for FastAPI + Web UI
│       ├── requirements.txt                # Core backend, RAG, and test Python dependencies
│       ├── app/
│       │   ├── config.py                   # Environment-based configuration (INCIDEX_*)
│       │   ├── db.py                       # SQLite schema & append-only audit log triggers
│       │   ├── main.py                     # FastAPI entrypoint, static mount & health checks
│       │   ├── taxonomy.py                 # Taxonomy loader & validation helpers
│       │   ├── api/routes/
│       │   │   ├── admin.py                # Taxonomy & system observability endpoints
│       │   │   ├── batch.py                # Bulk report ingestion endpoints
│       │   │   ├── cases.py                # Single report, multimodal image & export routes
│       │   │   └── deps.py                 # Role-based access & API key dependencies
│       │   ├── data/
│       │   │   ├── safety_docs.yaml        # OSHA, DOT/FMCSA & FAA safety guidelines for RAG
│       │   │   └── taxonomy_v1.yaml        # Unified incident & causal factor taxonomy
│       │   ├── schemas/
│       │   │   ├── incident.py             # Pydantic models for extracted fields & spans
│       │   │   └── provenance.py           # Audit trail & AI observability schemas
│       │   ├── services/
│       │   │   ├── aggregation.py          # Deterministic counts & CSV/Parquet export
│       │   │   ├── detector.py             # Local YOLOv11s industrial & traffic detector
│       │   │   ├── guard.py                # Prompt-injection & schema/span guardrails
│       │   │   ├── llm_client.py           # Local Ollama client (qwen2.5:3b-instruct)
│       │   │   ├── notify.py               # Review assignment & digest notifications
│       │   │   ├── pipeline.py             # End-to-end extraction -> RAG -> guard orchestrator
│       │   │   ├── prompts.py              # Versioned zero-shot & few-shot system prompts
│       │   │   ├── provenance.py           # Model/prompt versioning & latency logger
│       │   │   ├── retrieval.py            # Hybrid BM25 + BGE-small RRF retrieval & abstention
│       │   │   ├── review.py               # Analyst correction & supervisor approval state machine
│       │   │   ├── rules.py                # Deterministic rules-v1 baseline & fallback engine
│       │   │   └── spans.py                # Verbatim substring span verification
│       │   └── static/
│       │       ├── index.html              # Single-page Analyst/Supervisor Web UI
│       │       ├── app.js                  # Frontend logic (upload, span highlight, review)
│       │       ├── app.css                 # Responsive dashboard styling
│       │       └── uploads/                # Annotated YOLO bounding-box output images
│       └── tests/
│           ├── conftest.py                 # Shared pytest fixtures
│           ├── test_incidex.py             # Core extraction, schema & audit log tests
│           ├── test_features.py            # Batch, aggregation & export tests
│           ├── test_phase1_multimodal.py   # YOLO detector & multimodal endpoint tests
│           └── test_rubric_c1.py           # Guardrail, abstention & prompt-injection tests
├── deliverables/
│   ├── AI_CARD.md                          # Model cards for Qwen2.5, BGE-small & YOLOv11s
│   ├── AI_TOOL_DECLARATION.md              # Academic integrity & AI assistant disclosure
│   ├── ARCHITECTURE.md                     # Mermaid diagrams & AI vs. deterministic split
│   ├── PITCH_DECK_AND_LEAN_CANVAS.md       # 9-slide investor pitch & updated Lean Canvas
│   ├── PRD_AND_RUNBOOK.md                  # Requirements, user guide & deployment runbook
│   ├── PRODUCT_EVALUATION_REPORT.md        # Functional, AI, safety & latency evaluation
│   ├── i210882_i212525_Gen_B_Project_Report_Incidex.pdf
│   └── paper/
│       ├── incidex_demo_paper.tex          # IEEE conference System Demonstration Paper
│       └── references.bib                  # Verified BibTeX bibliography
├── docs/
│   ├── API.md                              # REST API endpoint contracts
│   ├── FRONTEND_PROMPT.md                  # UI specification notes
│   └── PROJECT_STATUS.md                   # Milestone & feature checklist
├── ml/
│   ├── requirements-ml.txt                 # PyTorch, PEFT/QLoRA & Ultralytics dependencies
│   ├── train_vision.py                     # Local RTX 3060 YOLOv11s training & eval script
│   ├── eval/
│   │   ├── build_eval_set.py               # Builds 120-case test set & 1,690-case train index
│   │   ├── run_eval.py                     # Multi-alternative benchmark runner (Stage D)
│   │   ├── human_eval.py                   # Exports 30 stratified cases for human rating
│   │   ├── human_eval_sheet.csv            # Two-rater scoring sheet (Tauseef & Shehbaz)
│   │   ├── compute_kappa.py                # Computes Cohen's Kappa inter-rater agreement
│   │   └── results/                        # metrics.json, EVALUATION_SUMMARY.md & plots
│   ├── finetune/
│   │   ├── train_qlora.py                  # 4-bit QLoRA fine-tuning script (<=6 GB VRAM)
│   │   ├── merge_lora.py                   # CPU LoRA adapter merge script
│   │   └── export_gguf.py                  # GGUF quantization & Ollama registration script
│   └── models/
│       ├── industrial/                     # industrial_best.pt (ignored) & industrial_data.yaml
│       └── traffic/                        # traffic_best.pt (ignored) & traffic_data.yaml
├── scripts/
│   └── deploy_public.ps1                   # Cloudflare Quick Tunnel / ngrok public launcher
├── ui_tests/
│   └── ui_e2e.js                           # End-to-end jsdom browser verification script
├── .env.example                            # Template for environment variables
├── .gitignore                              # Excludes .venv, secrets, raw data, runs & *.pt
├── docker-compose.yml                      # One-command containerized deployment
├── setup.ps1 / setup.sh                    # Automated environment setup scripts
└── run.ps1 / run.sh                        # Application startup scripts
```

```

**Scope Boundaries:** Scanned/image-only PDFs lacking a text layer are rejected cleanly (`HTTP 422`, Extended X1). Human evaluation (`ml/eval/human_eval_sheet.csv`) and QLoRA adapter training (`incidex-3b`) have verified scripts/protocols ready for execution. Put API-key auth (`INCIDEX_API_KEYS`) behind TLS before multi-user deployment.
