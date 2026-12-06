# INCIDEX — Incident Document Extraction & eXplanation

Local-only, open-weight pipeline: free-text incident report → validated, provenance-backed record
(extraction, span-checked causal factors, retrieval-grounded classification with abstention) → analyst review →
supervisor approval → aggregates/CSV. No paid APIs. LLM = Ollama (Qwen2.5-3B, LoRA fine-tuned on your 6 GB GPU).

## 1. Run the backend + UI (works immediately)
```
Linux/macOS/WSL:  ./setup.sh   then  ./run.sh
Windows (PS):     .\setup.ps1  then  .\run.ps1
```
Open http://127.0.0.1:8000 (UI) or /docs (API). Install Ollama (https://ollama.com); setup pulls `qwen2.5:3b-instruct`.
If Ollama is not running, the API **still works**: it falls back to a rule-based baseline and flags every such
record with the issue `rules_fallback` (the header pill shows the active engine; so does `GET /health`).
Tests: `cd apps/api && pytest -v`.

### Docker Compose (single-command production stack)
Start FastAPI + UI + persistent SQLite/logs/models volumes connected to your host Ollama (`host.docker.internal:11434`):
```
docker compose up --build
```
Ensure Ollama is running on the host (`ollama serve`, listening on `0.0.0.0:11434` if needed via `OLLAMA_HOST=0.0.0.0`).
All configuration options are documented in `.env.example`.

### Public HTTPS Tunnel for Live Evaluation
Expose your local Docker/FastAPI + RTX 3060 Ollama stack at a temporary public HTTPS URL (`https://*.trycloudflare.com` or ngrok):
```powershell
# Install cloudflared once (no account required): winget install --id Cloudflare.cloudflared -e
.\scripts\deploy_public.ps1
# Or if running locally without Docker:
.\scripts\deploy_public.ps1 -StartMode local
```

Roles are demo headers (`X-Role`: analyst | supervisor | admin; selector in the UI). Only supervisors approve.
Replace with real auth before any deployment.

## 2. Get data (free, public; any incident type)
Download in a browser, then convert. Labels come only from each dataset's own coded fields; nothing is synthetic.
- OSHA Severe Injury Reports: https://www.osha.gov/severe-injury-reports ("Download the full SIR data set", zip)
- NASA ASRS: https://asrs.arc.nasa.gov (database search, export CSV with narratives)
- NTSB: https://www.ntsb.gov (CAROL data export, CSV with narratives)
- ConstructCIE / any Hugging Face dataset / any CSV: use `--csv` or `--hf-id`
```
python ml/data/prepare_data.py --osha path/severe_injury.zip --asrs asrs.csv --ntsb ntsb.csv --max 20000
python ml/data/prepare_data.py --csv my.csv --text-col narrative --category-col event --source mydata
```
Output: `data/processed/{train,dev,test}.jsonl` (split by report-id hash, 80/10/10) and `train_index.jsonl`
(retrieval memory, train split only, so no test leakage). If a column name differs, the script prints the columns it saw;
adjust the candidate names in `prepare_data.py`. Restart the API after creating the index: it then adds nearest labelled
cases to the classify prompt.

## 3. Baselines, fine-tune, export (6 GB GPU)
```
python ml/eval/run_eval.py --backend rules  --name baseline_rules
python ml/eval/run_eval.py --backend ollama --model qwen2.5:3b-instruct --name zeroshot_3b

./setup.sh --ml     # or .\setup.ps1 -ML  (CUDA PyTorch + peft + bitsandbytes; on Windows WSL2 is the safer route)
python ml/data/build_sft.py --max-train 3000 --max-dev 200
python ml/finetune/train_qlora.py --max-steps 30     # smoke test first, then drop --max-steps (1 epoch)
python ml/finetune/merge_lora.py                     # CPU merge, no VRAM
python ml/finetune/export_gguf.py                    # llama.cpp convert (q8_0) + `ollama create incidex-3b`
# .env: INCIDEX_MODEL=incidex-3b   (restart API)
python ml/eval/run_eval.py --backend ollama --model incidex-3b --name finetuned_3b
```
Memory plan: NF4 4-bit base (~2 GB), LoRA r=16, gradient checkpointing, batch 1 x accum 16, 8-bit paged AdamW,
max length 1024 (longer examples are dropped, not truncated). On OOM use `--max-len 768 --r 8`. Peak VRAM is printed.
Results JSON (with error groups) land in `ml/eval/results/` for your Assignment 3 baseline/zero-shot/fine-tuned tables.

## 4. Real vs. still to build
Built and tested here: schema + provenance spans, constrained LLM calls with retry, factor span-rejection, abstention,
edit/revalidate/approve state machine, append-only audit (SQLite triggers), aggregates, CSV export, PDF text-layer upload,
minimal UI, rule baseline, data/SFT/train/merge/export/eval scripts (syntax-checked; data, SFT and eval scripts run on a throwaway OSHA-style CSV).

Not verified (no GPU, model downloads or dataset access in my sandbox): Ollama calls against a real model, QLoRA training,
GGUF export, and the OSHA/ASRS/NTSB column mappings (written from the public schemas). Expect to adjust column names once.

Fine-tune scope: OSHA provides coded event, nature and body-part labels, so the adapter learns those fields plus classification.
No dataset here gives per-report causal-factor labels, so factor inference stays prompt + span check on the base model; evaluate
it by manually annotating at least 50 real test reports. Classification `confidence` is trained as neighbour agreement and blended
with live retrieval support: report it as a heuristic, not a calibrated probability.

Extended, not implemented: scanned PDFs/images (OCR, Qwen2.5-VL). Scanned PDFs are rejected with a clear message.
The proposal's Postgres/pgvector, Celery/Redis, Langfuse and Next.js are not in this starter (SQLite, in-process BM25 and a static
UI instead). Add them for Assignment 4 or reword the proposal to match what you demo.

## Layout
apps/api/app/{main.py,config.py,taxonomy.py,db.py,api/routes/cases.py,schemas/,services/,static/index.html,data/taxonomy_v1.yaml}
apps/api/tests/   ml/{data,finetune,eval}/   data/ (gitignored)   docker-compose.yml (optional)

## 5. v0.2 additions
Batch jobs (JSON/CSV/JSONL, async with progress), search/filter/pagination, reprocess, similar cases, assignment with email
(SMTP optional; otherwise kept in the outbox as `not_configured`), digest, duplicate detection, prompt-injection flagging (blocks
approval until a human acknowledges), API-key auth with roles, CORS for external frontends, `/metrics`, audit CSV export.
Full contract: `docs/API.md`. A ready prompt for generating a frontend in Google AI Studio: `docs/FRONTEND_PROMPT.md`.
Email: set the `INCIDEX_SMTP_*` variables in `.env` (Gmail needs an app password). Not tested against a real SMTP server here
(tested with a stubbed sender). Prompt-injection detection is a regex heuristic that catches common phrasings, not a complete defence.
Auth is API-key based and has no user management or HTTPS; put it behind a TLS proxy before exposing it beyond localhost.

## 6. Front end (built in, no build step)
Open http://127.0.0.1:8000 after `./run.sh`. It is a dependency-free single-page app served by the API (same origin, so no CORS or
install needed): Inbox (search, filters, sort, paging, KPIs), New report (paste, .txt/.pdf upload, CSV/JSONL batch with live
progress, duplicate dialog), Case review (report with clickable evidence highlights, editable validated form, factors, issues with
plain-language fixes, similar cases, assign, reprocess, return, approve, audit trail, Ctrl+S to save), Dashboard (charts, CSV export),
Admin (jobs, outbox, digest, audit CSV). Settings (top right) sets backend URL, API key, demo role and your name; it can also be
hosted separately from the API (set the URL and add the origin to `INCIDEX_CORS_ORIGINS`). All text is inserted as text nodes, so
report content cannot inject HTML.
UI end-to-end test (needs the API running on the rules backend and `npm i jsdom`): `INCIDEX_URL=http://127.0.0.1:8000 node ui_tests/ui_e2e.js`.
Tested here with jsdom against the live API (no real browser was available): paste to case, highlights, edit/save, approve/lock,
XSS, dashboard, admin, and API-key mode (401 banner without a key; analyst and supervisor identities with keys).
Not tested: batch and file-upload UI paths (the API behind them is tested), layout in real browsers and on mobile, dark mode appearance.
