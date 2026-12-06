# AI Tool Declaration (AI-4009 Academic Integrity Disclosure)

**Course:** AI-4009 Generative AI — Pure Product Track (FAST-NUCES, Islamabad)  
**Project:** INCIDEX — Structured, Provenance-Backed Incident Report Intelligence  
**Team Members:** Tauseef Ahmad (21i-0882) & Shehbaz Karim (21i-2525)  
**Supervisor:** Dr. Akhtar Jamil  
**Date:** December 6, 2026

---

## 1. Declaration of AI Assistants Used

For this assignment , Ai was used to plan the project and the group members implemented the plan , performed training and refines the code iteratively . Ai was use to develop test cases for the project 

| Tool / Assistant | Assisted Tasks (Limited Scope) | Team Ownership & Verification |
|---|---|---|
| **Antigravity / Gemini AI Assistants** | Used as a coding and writing assistant for: (1) suggesting boilerplate unit-test templates (`pytest`) and syntax fixes during debugging, (2) formatting Mermaid diagrams and IEEE LaTeX tables (`incidex_demo_paper.tex`), and (3) proofreading and improving grammar/clarity across our team-written documentation (`PRODUCT_EVALUATION_REPORT.md`, `PRD_AND_RUNBOOK.md`, `ARCHITECTURE.md`, `AI_CARD.md`, and pitch notes). | The team designed the system architecture, implemented the FastAPI services and deterministic guardrails, curated datasets, executed all local benchmarks, and authored the technical conclusions. Every suggested code snippet or edit was reviewed, modified, and verified (`30/30` `pytest` passing; `run_eval.py` executed on local hardware). |
| **Ollama (`qwen2.5:3b-instruct`)** | Open-weight local inference model integrated as an evaluated system component inside INCIDEX (`apps/api/app/services/llm_client.py`) and Stage D benchmarks (`ml/eval/run_eval.py`). | Not used to author code or reports; evaluated purely as an internal product model against `rules-v1` and constrained by deterministic schema/span checks. |
| **SentenceTransformers (`BAAI/bge-small-en-v1.5`) & Ultralytics YOLOv11s** | Open-weight embedding and object-detection models integrated into INCIDEX (`retrieval.py`, `detector.py`) for Hybrid RRF retrieval and optional scene hazard/damage detection. | Trained and evaluated locally by the team; outputs are logged in `ai_observability` and gated by deterministic thresholds. |

---

## 2. Verification & Academic Integrity Statement

1. **Empirical Grounding:** All accuracy, F1, Recall@3, MRR, mAP@50, latency, and safety figures reported in our paper and documentation were generated directly from our local experimental runs in [`ml/eval/results/metrics.json`](../ml/eval/results/metrics.json), [`ml/eval/results/EVALUATION_SUMMARY.md`](../ml/eval/results/EVALUATION_SUMMARY.md), and `pytest` execution (`30/30 passed`).
2. **Transparent Status Reporting:** We explicitly note that (a) QLoRA fine-tuning scripts (`ml/finetune/`) are implemented and tested in code while the evaluated checkpoint benchmarks `rules-v1` vs. Zero-Shot and Few-Shot `qwen2.5:3b-instruct` (`qlora_status` logged in `metrics.json`), (b) the two-rater human evaluation sheet ([`ml/eval/human_eval_sheet.csv`](../ml/eval/human_eval_sheet.csv)) and agreement script (`compute_kappa.py`) are prepared for manual rater scoring, and (c) `ui_tests/ui_e2e.js` requires `jsdom` against a live server.
.


- **Tauseef Ahmad** (`21i-0882`)  
- **Shehbaz Karim** (`21i-2525`)
