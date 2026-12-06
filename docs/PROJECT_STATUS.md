# INCIDEX: Project Status, Structure and Roadmap

AI-4009 Generative AI, Pure Product track. Tauseef Ahmad and Shehbaz Karim, supervisor Dr. Akhtar Jamil, Section B.
Version of the code covered here: API v0.2 with the built-in front end.

## 1. What INCIDEX is

Free-text incident or accident report in, validated and evidence-backed record out. The pipeline extracts fields, infers causal
factors (each must quote the report), classifies the incident with retrieval, abstains when unsure, then hands the case to an analyst
and a supervisor. Everything runs locally on open-weight models (Ollama, Qwen2.5-3B, LoRA fine-tuned in 6 GB VRAM). No paid APIs,
no synthetic data, public datasets only. Image, vision and video are Extended features and are not built.

Design rule: the LLM proposes, deterministic code decides. Code validates schemas, finds evidence offsets, applies thresholds,
counts, aggregates and changes case state.

## 2. Quick start

| Step | Linux / macOS / WSL | Windows PowerShell |
|---|---|---|
| Install | `./setup.sh` | `.\setup.ps1` |
| Run | `./run.sh` | `.\run.ps1` |
| Open | http://127.0.0.1:8000 (UI), `/docs` (API) | same |
| Test backend | `cd apps/api && pytest -q` | same |
| ML dependencies | `./setup.sh --ml` | `.\setup.ps1 -ML` |

Without Ollama the API still works using a rule-based baseline (flagged `rules_fallback`). Install Ollama and run
`ollama pull qwen2.5:3b-instruct` to use the LLM.

## 3. Folder structure

```
incidex/
├── README.md                     how to run, data, fine-tune, export, limits
├── setup.sh / setup.ps1          create venv, install packages, pull base model (--ml adds CUDA PyTorch + fine-tune deps)
├── run.sh / run.ps1              start the API and UI on port 8000
├── .env.example                  all INCIDEX_* settings (backend, models, CORS, API keys, SMTP)
├── docker-compose.yml            optional: api + ollama containers
├── apps/api/                     FastAPI backend and the built-in front end
│   ├── requirements.txt          backend packages
│   ├── Dockerfile
│   ├── app/
│   │   ├── main.py               app factory, CORS, router wiring, static UI, /health
│   │   ├── config.py             settings from env / .env
│   │   ├── taxonomy.py           builds enums from the YAML (single source of truth)
│   │   ├── db.py                 SQLite: cases, append-only audit, jobs, outbox, migrations
│   │   ├── data/taxonomy_v1.yaml incident types, event categories, factors, severities, keywords
│   │   ├── schemas/              incident.py (LLM output and validated record), provenance.py (spans)
│   │   ├── services/
│   │   │   ├── pipeline.py       extract, factors, classify, assemble, abstain
│   │   │   ├── prompts.py        prompts shared by API and training (train equals inference)
│   │   │   ├── llm_client.py     Ollama client with JSON-schema constrained output
│   │   │   ├── retrieval.py      BM25 over factor definitions and labelled training cases
│   │   │   ├── rules.py          rule-based baseline and fallback
│   │   │   ├── spans.py          locate quoted evidence in the report text
│   │   │   ├── review.py         analyst edits, revalidation, issue clearing
│   │   │   ├── guard.py          prompt-injection heuristics
│   │   │   ├── aggregation.py    counts and CSV export
│   │   │   └── notify.py         outbox and optional SMTP
│   │   ├── api/routes/
│   │   │   ├── cases.py          create, upload, list/search, get, edit, reprocess, assign, approve, return, similar, aggregate, export
│   │   │   ├── batch.py          batch jobs (JSON, CSV, JSONL) and job status
│   │   │   ├── admin.py          metrics, digest, outbox, audit CSV
│   │   │   └── deps.py           identity: API keys or demo role headers
│   │   └── static/               index.html, app.css, app.js (front end, no build step)
│   └── tests/                    test_incidex.py, test_features.py, conftest.py (14 tests)
├── ml/
│   ├── requirements-ml.txt       fine-tuning packages
│   ├── data/prepare_data.py      OSHA / ASRS / NTSB / CSV / Hugging Face to train/dev/test JSONL + retrieval index
│   ├── data/build_sft.py         build chat-format fine-tuning data from dataset-native labels
│   ├── finetune/train_qlora.py   4-bit QLoRA for 6 GB VRAM
│   ├── finetune/merge_lora.py    merge adapter into base on CPU
│   ├── finetune/export_gguf.py   convert to GGUF (q8_0) and register in Ollama as incidex-3b
│   └── eval/run_eval.py          metrics for rules vs zero-shot vs fine-tuned, results to eval/results/
├── docs/
│   ├── API.md                    full endpoint and JSON contract
│   ├── FRONTEND_PROMPT.md        prompt for generating an alternative front end in Google AI Studio
│   └── PROJECT_STATUS.md         this file
├── ui_tests/ui_e2e.js            end-to-end UI test (jsdom against a running API)
└── data/                         runtime data: incidex.db, processed/ (gitignored)
```

## 4. Packages

| Area | Packages | Purpose |
|---|---|---|
| Backend | fastapi, uvicorn[standard] | API server |
| | pydantic, pydantic-settings | schemas, validation, settings |
| | httpx | calls to Ollama |
| | pyyaml | taxonomy |
| | rank-bm25 | retrieval (taxonomy factors, labelled cases, similar cases) |
| | pypdf | text-layer PDF upload |
| | python-multipart | file uploads |
| | pytest | tests |
| Standard library | sqlite3, smtplib, csv, hashlib | storage, email, export, duplicate detection |
| Fine-tuning (`ml/requirements-ml.txt`) | torch (CUDA, installed by setup), transformers, peft, bitsandbytes, accelerate | 4-bit QLoRA training |
| | datasets, sentencepiece, protobuf, numpy, gguf | data loading, GGUF export |
| External tools | Ollama, git, llama.cpp (cloned by export script) | model serving and conversion |
| Front end | none | plain HTML, CSS and JavaScript |
| UI test only | node, jsdom | simulated-browser test |

## 5. What has been done

**Step 1. Proposal.** Full Pure Product proposal (13 sections, Tables 1 to 20) as an editable doc. Updated diagrams in Mermaid
(workflow, pipeline, layered architecture, deployment, with the Extended multimodal path separate).

**Step 2. Backend core.**
- Schemas for LLM output and the validated record, with evidence spans computed by code, not by the model.
- Taxonomy in YAML; enums generated from it.
- Three-stage pipeline: extract, factors with mandatory verbatim justification, retrieval-grounded classification.
- Schema-constrained Ollama calls with one retry on invalid output.
- Factors without a verifiable quote are rejected. Low confidence abstains to review.
- Rule-based baseline that doubles as fallback when Ollama is down.

**Step 3. Review workflow.**
- SQLite storage with an append-only audit log (database triggers block update and delete).
- Case states: needs review, ready for analyst, under review, approved, returned.
- Analyst edits are revalidated and keep provenance; supervisors approve; approved cases lock.
- Aggregates and CSV export; text and text-layer PDF upload.

**Step 4. v0.2 features.** Batch jobs with progress, search, filters and paging, reprocess, similar cases, duplicate detection,
prompt-injection flag that blocks approval until acknowledged, assignment with email (SMTP optional, outbox otherwise), digest,
metrics, audit CSV, API-key roles, CORS.

**Step 5. ML pipeline scripts.** Dataset converters (OSHA, ASRS, NTSB, any CSV or Hugging Face dataset) with a hash-based split and a
train-only retrieval index; fine-tuning data builder (targets from dataset labels only); QLoRA trainer sized for 6 GB; merge, GGUF
export and Ollama registration; evaluation script with accuracy, macro-F1, abstention, latency and error groups.

**Step 6. Front end.** Inbox, New report (paste, upload, batch), Case review with clickable evidence highlights, Dashboard, Admin,
Settings. Served by the API, no build step.

**Step 7. Documentation.** README, API contract, Google AI Studio prompt, this status file.

## 6. Testing

### Done and passing
| Test | Result |
|---|---|
| Backend pytest, 14 tests: span matching, rules pipeline, LLM path with a fake model (retry, factor rejection, abstention), review/approve/lock/audit immutability, duplicates, batch JSON/CSV/JSONL, search and paging, reprocess, injection flag, assign and email (stubbed), metrics, API keys, CORS | passed |
| Front end end-to-end with jsdom against the live API: paste, highlights, edit and save, approve and lock, hostile-text rendering, dashboard, admin, inbox | passed |
| Front end API-key mode: banner without key, analyst and supervisor identities | passed |
| Data, SFT-build and eval scripts on a throwaway OSHA-style CSV (logic only) | ran |
| Python syntax of all ML scripts | passed |

### Still needs testing (on your machine)
| # | What | How | Expected |
|---|---|---|---|
| 1 | Real LLM path | install Ollama, pull `qwen2.5:3b-instruct`, run app, submit reports | engine badge "LLM"; records with `backend: llm`; check schema-valid rate and latency |
| 2 | Ollama JSON-schema output on 3B | run `ml/eval/run_eval.py --backend ollama` on 50 reports | schema-valid rate near 100%; note failures |
| 3 | Dataset column mappings | run `prepare_data.py` on real OSHA zip, ASRS and NTSB exports | non-zero train/dev/test counts; fix column names if the script lists different ones |
| 4 | QLoRA training on 6 GB | `train_qlora.py --max-steps 30` then full run | no out-of-memory; peak VRAM printed; falling loss |
| 5 | Merge and GGUF export | `merge_lora.py`, `export_gguf.py` | `incidex-3b` appears in `ollama list` and answers with valid JSON |
| 6 | Fine-tuned vs baseline | `run_eval.py` three times | fine-tuned beats rules and zero-shot on category accuracy and field match |
| 7 | Retrieval index effect | restart API after `prepare_data.py`; compare with and without index | `classification_support` appears; accuracy on answered cases improves |
| 8 | SMTP | set `INCIDEX_SMTP_*` (Gmail app password), assign a case | outbox status `sent`, email received |
| 9 | Real browsers | Chrome, Firefox, a phone; light and dark mode | layout usable; no console errors |
| 10 | Batch and file upload in the UI | upload a CSV, a JSONL, a text PDF, a scanned PDF | progress bar completes; scanned PDF rejected with a clear message |
| 11 | Windows paths and run scripts | `setup.ps1`, `run.ps1` | server starts; static files load |
| 12 | Prompt-injection set | write 20 hostile reports (needed for the proposal's safety test) | each is flagged or handled safely; measure miss rate |
| 13 | Concurrency and large reports | several simultaneous requests, 20,000-character report | no crash; sensible latency |
| 14 | Factor quality | hand-annotate at least 50 real test reports | factor precision and recall reported |

## 7. Future steps (in order)

### Assignment 3 (target: about 40 to 45 percent of the work, demo and viva)
1. Download OSHA, ASRS and NTSB data; run `prepare_data.py`; record dataset sizes and licences in a data card.
2. Run the rule baseline and zero-shot 3B evaluations (test sets of at least 50, kept separate).
3. Build fine-tuning data, train QLoRA, export, register `incidex-3b`.
4. Run the fine-tuned evaluation; compare the three systems; write down at least ten failure examples grouped by cause with planned fixes.
5. Hand-annotate at least 50 test reports for factors and evaluate factor precision and recall.
6. Measure latency and cost on the running system (GPU-seconds per report).
7. Set up a real SMTP account for the email demo; keep a short demo script using realistic reports from the public data.
8. Align the proposal text with what is built (SQLite, in-process BM25, static UI) or build the upgrades below; prepare the self-evaluation form.
9. Make sure both members have meaningful commits and can explain the architecture, the AI components, the results and their own code.

### Assignment 4 (completion and hardening)
10. Replace SQLite with PostgreSQL and pgvector; add Celery and Redis for background jobs and reminders; add Alembic migrations.
11. Dense retrieval with BGE-M3 embeddings and reranking, fused with BM25 (the proposal's hybrid retrieval).
12. Calibrate classification confidence on the dev set instead of the current heuristic; tune the abstention threshold.
13. Self-hosted Langfuse tracing for every model and tool call.
14. Real authentication with users, hashed credentials and HTTPS behind a reverse proxy; per-role audit views.
15. Evaluation at 100 or more examples per component, alternatives comparison from the proposal (extraction, classification, factors), robustness and prompt-injection tests.
16. Extended features, only if time permits: OCR for scanned reports, Qwen2.5-VL for photos, conversational assistant with tool calling.
17. CI with GitHub Actions (tests plus a small evaluation gate), Docker Compose deployment, public demo.
18. Documents: product requirements document, AI card, architecture document, user guide, deployment runbook; demonstration paper if targeting a conference.

## 8. Known gaps and honest limits

- Not run here: real Ollama calls, fine-tuning, GGUF export, dataset downloads. The OSHA, ASRS and NTSB column names come from the public schemas and may need small changes.
- The adapter learns extraction and classification from OSHA codes. No public dataset here provides per-report causal-factor labels, so factor inference uses prompts plus the quote check on the base model.
- Classification confidence is a heuristic (neighbour agreement blended with model output), not a calibrated probability.
- The proposal lists PostgreSQL/pgvector, Celery/Redis, Langfuse and Next.js. The current build uses SQLite, in-process BM25 and a static front end. Either build the upgrades or reword the proposal.
- Prompt-injection detection is a pattern heuristic and not a full defence. Auth is API-key based without user management.
- Scanned PDFs and images are not supported (Extended feature).

## 9. Command cheat sheet

```
./run.sh                                              start API and UI
cd apps/api && pytest -q                              backend tests
python ml/data/prepare_data.py --osha FILE.zip --asrs asrs.csv --ntsb ntsb.csv
python ml/eval/run_eval.py --backend rules --name baseline_rules
python ml/eval/run_eval.py --backend ollama --model qwen2.5:3b-instruct --name zeroshot_3b
python ml/data/build_sft.py
python ml/finetune/train_qlora.py --max-steps 30      smoke test, then run without --max-steps
python ml/finetune/merge_lora.py && python ml/finetune/export_gguf.py
# set INCIDEX_MODEL=incidex-3b in .env, restart, then Reprocess cases
python ml/eval/run_eval.py --backend ollama --model incidex-3b --name finetuned_3b
INCIDEX_URL=http://127.0.0.1:8000 node ui_tests/ui_e2e.js    UI test (needs jsdom)
```
