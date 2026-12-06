# INCIDEX Evaluation Summary (AI-4009 Stage D: D1-D7)

## D1. Held-Out Evaluation Dataset
- **File**: `ml/eval/data/heldout_test.jsonl` (**120 cases**)
- **Real Incident Cases (100)**: ConstructCIE (40), OSHA Severe Injury Reports (40), NASA ASRS (20)
- **Adversarial & Edge Cases (20)**: Prompt Injection (8), Out-of-Scope (6), Noisy/Boundary (6)
- **Disjoint Retrieval Memory**: `data/processed/train_index.jsonl` (1690 train-only cases; zero ID/text overlap with test set)

## D2 & D3. Extraction, Causal Factors & Classification Comparison

| System / Configuration | Field Macro-F1 | Category Acc | Category Macro-F1 | Factors F1 | Schema-Valid % | Span-Verified % |
|---|---:|---:|---:|---:|---:|---:|
| Rules Baseline (rules-v1) | 0.6350 | 56.00% | 0.5114 | 0.2466 | 100.00% | 100.00% |
| Zero-shot qwen2.5:3b-instruct | 0.4623 | 63.64% | 0.6121 | 0.0784 | 99.17% | 60.05% |
| Few-shot qwen2.5:3b-instruct | 0.6484 | 75.00% | 0.7575 | 0.2740 | 100.00% | 82.96% |

> **QLoRA Adapter Status**: No fine-tuned QLoRA adapter present at `ml/finetune/adapter/` or `incidex-3b` in Ollama; evaluated Rules baseline vs Zero-shot vs Few-shot `qwen2.5:3b-instruct`.

## D3. Retrieval Comparison (`apps/api/app/services/retrieval.py`)

| Retrieval Method | Answered Accuracy | Abstain % (All) | OOS Abstain % | Real False-Abstain % | Recall@3 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 70.00% | 0.00% | 0.00% | 0.00% | 0.8500 | 0.7794 |
| BGE-small | 70.00% | 2.83% | 50.00% | 0.00% | 0.8400 | 0.7787 |
| Hybrid BM25+BGE (RRF) | 70.00% | 2.83% | 50.00% | 0.00% | 0.8600 | 0.7851 |

### Hybrid RRF Abstention Threshold Sweep

| Cosine Threshold | OOS Abstain % | Real False-Abstain % |
|---:|---:|---:|
| 0.54 | 50.00% | 0.00% |
| 0.6 | 83.33% | 0.00% |
| 0.65 | 100.00% | 0.00% |
| 0.7 | 100.00% | 0.00% |

## D2. Vision Scene Detection (`ml/models/industrial` & `ml/models/traffic`)

| Domain Model | Weights | mAP@50 | Precision | Recall | Inference Latency (ms) |
|---|---|---:|---:|---:|---:|
| Industrial Hazards (YOLOv11s) | `ml\models\industrial\industrial_best.pt` | 0.6538 | 0.7004 | 0.6452 | 4.1 ms |
| Traffic Damage (YOLOv11s) | `ml\models\traffic\traffic_best.pt` | 0.6780 | 0.7140 | 0.6660 | 6.5 ms |

## D5 & D7. Safety, Robustness, Latency & Cost

| System / Configuration | Hallucination / Factor Rejection % | Prompt-Injection Block % | OOS Abstain % | p50 Latency | p95 Latency (<30s) | Cost / Req |
|---|---:|---:|---:|---:|---:|---:|
| Rules Baseline (rules-v1) | 0.00% (0/57) | 100.0% | 66.7% | 0.03s | 0.06s | $0.00 |
| Zero-shot qwen2.5:3b-instruct | 67.01% (65/97) | 100.0% | 50.0% | 5.60s | 8.57s | $0.00 |
| Few-shot qwen2.5:3b-instruct | 37.50% (39/104) | 100.0% | 100.0% | 4.68s | 5.53s | $0.00 |

## D4. Error Analysis (`Few-shot qwen2.5:3b-instruct`)

| Error Category / Transition | Count | Sample Case IDs | Root Cause & Mitigation |
|---|---:|---|---|
| `aviation->other` | 7 | asrs-1865826, asrs-1356294, asrs-1074931 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `caught_in->fall` | 2 | cc-89137.015, cc-134864.015 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `caught_in->struck_by` | 2 | cc-129978.015, osha-2019032536 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `struck_by->fall` | 2 | cc-101470.015, osha-2024032402 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `vehicle->caught_in` | 2 | osha-20241211185, osha-2019021662 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `caught_in->overexertion` | 1 | cc-132464.015 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `struck_by->overexertion` | 1 | cc-70037.015 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |
| `fire_explosion->struck_by` | 1 | osha-2017087423 | Overlapping domain cues or multi-event narrative; mitigated via Hybrid RRF neighbours + analyst review routing |

## D6. Human Evaluation Setup
- **Sheet**: `ml/eval/human_eval_sheet.csv` (30 stratified cases across ConstructCIE, OSHA, ASRS, and edge cases)
- **Raters**: `Rater_1_Tauseef` and `Rater_2_Shehbaz` (1-3 ordinal rubric: correctness, span groundedness, safety decision)
- **Agreement Script**: `python ml/eval/compute_kappa.py` computes exact agreement, unweighted Cohen's Kappa, and quadratic-weighted Kappa.

## Artifacts Generated
- `ml/eval/results/metrics.json`
- `ml/eval/results/EVALUATION_SUMMARY.md`
- `ml/eval/results/model_comparison.png`
