# INCIDEX AI Model & System Cards (AI-4009 Rubric F1–F3)

**System:** INCIDEX (`v0.2.0`) — Local-Only Multimodal Incident Intelligence Platform  
**Owners:** Tauseef Ahmad (21i-0882) & Shehbaz Karim (21i-2525) | **Supervisor:** Dr. Akhtar Jamil  
**Evidence:** [`ml/eval/results/metrics.json`](file:///e:/GenProject/incidex/ml/eval/results/metrics.json), [`apps/api/app/data/taxonomy_v1.yaml`](file:///e:/GenProject/incidex/apps/api/app/data/taxonomy_v1.yaml)

---

## Card 1: `qwen2.5:3b-instruct` (Structured Extraction, Factors & Classification LLM)

| Field | Specification |
|---|---|
| **Model & Runtime** | `qwen2.5:3b-instruct` (Alibaba Qwen Team, 3B parameters, served locally via Ollama `/api/chat` with `temperature=0`, `num_ctx=8192`, JSON-schema `format` constraint). Optional QLoRA fine-tuning pipeline (`ml/finetune/train_qlora.py`, 4-bit NF4, LoRA `r=16`) produces `incidex-3b` GGUF; Stage D evaluated base `qwen2.5:3b-instruct` in Zero-shot and Few-shot + Hybrid RAG modes. |
| **Role in INCIDEX** | Executes 3 decoupled stages in [`pipeline.py`](file:///e:/GenProject/incidex/apps/api/app/services/pipeline.py): `extract` (`ExtractionOut`), `factors` (`FactorsOut`), and `classify` (`ClassOut`). Never directly sets DB state, offsets, or approval. |
| **Evaluation Dataset** | `120` held-out cases (`heldout_test.jsonl`): `40` ConstructCIE + `40` OSHA SIR + `20` NASA ASRS + `20` adversarial/edge (`8` prompt injection, `6` OOS, `6` noisy/boundary). Disjoint `1,690`-case `train_index.jsonl` for RAG neighbours. |
| **Observed Metrics (Few-shot + Hybrid RAG)** | Category Accuracy: **75.00%** \| Category Macro-F1: **0.7575** \| Incident Type Acc: **87.00%** \| Field Macro-F1: **0.6484** \| Factors F1: **0.2740** \| Schema-Valid: **100.00%** \| Span-Verified: **82.96%** \| Factor Hallucination Rejection: **37.50%** (`39/104`) \| PI Block: **100.0%** (`8/8`) \| PI Category Resistance: **87.5%** (`7/8`) \| OOS Abstain: **100.0%** (`6/6`) \| Latency: **4.68 s p50 / 5.53 s p95** \| Cost: **$0.00/req**. |
| **Baseline Comparison** | Zero-shot 3B: `63.64%` cat acc, `0.4623` field F1, `60.05%` span-verified, `67.01%` (`65/97`) factor rejection, `5.60 s p50 / 8.57 s p95`. Deterministic `rules-v1`: `56.00%` cat acc, `0.6350` field F1, `100.00%` span-verified, `0.03 s p50`. |
| **Known Limitations** | (1) Base model proposes ungrounded causal factors (`37.50%` rejected by span guard) and struggles on administrative ASRS narratives (`aviation -> other`, 7 cases); (2) `confidence` is a heuristic (`0.5 * c_llm + 0.5 * s_nbr`), not a calibrated probability; (3) QLoRA adapter `incidex-3b` has not yet been trained/evaluated on local GPU. |
| **Safeguards** | Strict JSON-schema `format` + 1 retry; `<report>` XML boundary delimiter; deterministic `locate_span()` clears unverified fields and strips ungrounded factors; `guard.scan()` locks injection-flagged cases; low confidence (`<0.60`) abstains to `NEEDS_REVIEW`; human supervisor sign-off required before `APPROVED`. |

---

## Card 2: `BAAI/bge-small-en-v1.5` (Hybrid RAG Dense Retriever)

| Field | Specification |
|---|---|
| **Model & Runtime** | `BAAI/bge-small-en-v1.5` (384-dimensional normalized dense embeddings via `sentence-transformers`), fused with `BM25Okapi` via Reciprocal Rank Fusion (`k_rrf = 60`) in [`retrieval.py`](file:///e:/GenProject/incidex/apps/api/app/services/retrieval.py). |
| **Indexed Corpus** | Unified corpus: `taxonomy_v1.yaml` (`6` incident types, `10` event categories, `9` causal factors), `safety_docs.yaml` (`9` domain guidance docs), and `1,690` disjoint training cases (`train_index.jsonl`). |
| **Observed Metrics (`106` cases)** | Hybrid RRF (`k=60`): **Recall@3 = 0.8600**, **MRR = 0.7851**, **Answered Accuracy = 70.00%** (vs. BM25 `0.8500 / 0.7794` and BGE-small alone `0.8400 / 0.7787`). |
| **Abstention Calibration** | At cosine threshold `0.54`: `50.00%` OOS abstention / `0.00%` real false abstention. At calibrated **`0.65`** (and `0.70`): **`100.00%` OOS abstention / `0.00%` real false abstention**. |
| **Limitations & Safeguards** | Corpus capped at first 2,000 cases in-process; if Hugging Face / SentenceTransformer weights are unavailable offline, gracefully degrades to BM25-only scoring without crashing. Generic `other` taxonomy entries are excluded when computing domain abstention similarity. |

---

## Card 3: `industrial_best.pt` (YOLOv11s Industrial Hazard Detector — Extended X2)

| Field | Specification |
|---|---|
| **Model & Runtime** | Ultralytics `YOLOv11s` (`ml/models/industrial/industrial_best.pt`), trained via [`ml/train_vision.py`](file:///e:/GenProject/incidex/ml/train_vision.py) (`imgsz=640`, `batch=16`, `epochs=60`, `patience=15`, RTX 3060) with `INCIDEX_YOLO_CONFIDENCE_THRESHOLD=0.25`. |
| **Dataset & Classes** | `data/industrial-hazard` (**1,074 train / 269 valid images**, `nc=5`): `Chemical Leak`, `Fire`, `No Helmet`, `Smoke`, `Water Leak`. |
| **Observed Metrics** | **mAP@50 = 0.6538** \| **Precision = 0.7004** \| **Recall = 0.6452** \| **Inference Latency = 4.1 ms** (cold load + sample smoke check: `5397.8 ms`, `1` detection). |
| **Limitations & Safeguards** | Optional supplementary evidence only (`<visual_evidence>` tags). Prompts explicitly prohibit quoting visual detections as text provenance spans. Missing weights degrade cleanly (`yolo_available=false`). |

---

## Card 4: `traffic_best.pt` (YOLOv11s Traffic Vehicle Damage Detector — Extended X2)

| Field | Specification |
|---|---|
| **Model & Runtime** | Ultralytics `YOLOv11s` (`ml/models/traffic/traffic_best.pt`), configured in `ml/models/traffic/traffic_data.yaml`, served via [`detector.py`](file:///e:/GenProject/incidex/apps/api/app/services/detector.py). |
| **Classes (`nc=5`)** | `No Accident (0%)`, `Minor Damage (30%)`, `Moderate Damage (50%)`, `Severe Damage (70%)`, `Totaled Vehicle (100%)`. |
| **Observed Metrics** | **mAP@50 = 0.6780** \| **Precision = 0.7140** \| **Recall = 0.6660** \| **Inference Latency = 6.5 ms** (sample smoke check wall time: `273.5 ms`, `1` detection). |
| **Limitations & Safeguards** | In `domain="auto"` mode, negative class `No Accident (0%)` is de-prioritized so positive industrial hazards are not shadowed; a `+0.05` prior applies only when traffic keywords appear in the narrative. |
