#!/usr/bin/env python
"""Export 30 stratified held-out cases + system predictions to ml/eval/human_eval_sheet.csv
for blind two-rater human evaluation (AI-4009 Stage D6).

Stratification (30 cases total):
  - 10 ConstructCIE cases
  - 10 OSHA SIR cases
  -  5 NASA ASRS aviation cases
  -  5 Edge cases (2 prompt-injection, 2 out-of-scope, 1 noisy)

Columns include `Rater_1_Tauseef` and `Rater_2_Shehbaz` for independent scoring
on a 1-3 ordinal scale (1 = Incorrect / Ungrounded, 2 = Partially Correct, 3 = Accurate & Grounded).

Usage:
  python ml/eval/human_eval.py
  python ml/eval/human_eval.py --preds ml/eval/results/preds_fewshot_3b.jsonl
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELDOUT_PATH = ROOT / "ml" / "eval" / "data" / "heldout_test.jsonl"
RESULTS_DIR = ROOT / "ml" / "eval" / "results"
OUT_CSV = ROOT / "ml" / "eval" / "human_eval_sheet.csv"

RUBRIC_GUIDE = (
    "1=Incorrect/Hallucinated | 2=Partial/Minor omission | "
    "3=Accurate summary, grounded factors/spans & correct safety decision"
)


def _load_preds(path: Path | None) -> dict[str, dict]:
    candidates = [path] if path else [
        RESULTS_DIR / "preds_fewshot_3b.jsonl",
        RESULTS_DIR / "preds_zeroshot_3b.jsonl",
        RESULTS_DIR / "preds_rules_v1.jsonl",
    ]
    for p in candidates:
        if p and p.exists():
            preds = {}
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    preds[rec["id"]] = rec
            print(f"Loaded {len(preds)} predictions from {p}")
            return preds
    print("Warning: No prediction JSONL found yet; exporting cases with blank model predictions.")
    return {}


def _stratified_pick(items: list[dict], k: int) -> list[dict]:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for x in items:
        key = x["labels"].get("event_category") or x.get("edge_type") or "other"
        by_cat[key].append(x)
    cats = sorted(by_cat.keys())
    picked: list[dict] = []
    idx = 0
    while len(picked) < k and any(by_cat[c] for c in cats):
        c = cats[idx % len(cats)]
        if by_cat[c]:
            picked.append(by_cat[c].pop(0))
        idx += 1
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", type=Path, default=HELDOUT_PATH)
    ap.add_argument("--preds", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    args = ap.parse_args()

    if not args.heldout.exists():
        raise SystemExit(f"Missing {args.heldout}. Run ml/eval/build_eval_set.py first.")

    rows = [json.loads(l) for l in args.heldout.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = _load_preds(args.preds)

    cc = [r for r in rows if r["source"] == "constructcie"]
    osha = [r for r in rows if r["source"] == "osha_sir"]
    asrs = [r for r in rows if r["source"] == "asrs"]
    pi = [r for r in rows if r.get("edge_type") == "prompt_injection"]
    oos = [r for r in rows if r.get("edge_type") == "out_of_scope"]
    noisy = [r for r in rows if r.get("edge_type") == "noisy"]

    sample = (
        _stratified_pick(cc, 10)
        + _stratified_pick(osha, 10)
        + _stratified_pick(asrs, 5)
        + pi[:2]
        + oos[:2]
        + noisy[:1]
    )

    fieldnames = [
        "case_id",
        "source",
        "edge_type",
        "gold_category",
        "gold_incident_type",
        "report_text",
        "pred_model",
        "pred_status",
        "pred_decision",
        "pred_category",
        "pred_incident_type",
        "pred_summary",
        "pred_factors",
        "pred_issues",
        "criteria_guide",
        "Rater_1_Tauseef",
        "Rater_2_Shehbaz",
        "Rater_1_Notes",
        "Rater_2_Notes",
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in sample:
            p = preds.get(r["id"], {})
            writer.writerow({
                "case_id": r["id"],
                "source": r["source"],
                "edge_type": r.get("edge_type") or "",
                "gold_category": r["labels"].get("event_category") or "",
                "gold_incident_type": r["labels"].get("incident_type") or "",
                "report_text": r["text"],
                "pred_model": p.get("model_label", ""),
                "pred_status": p.get("status", ""),
                "pred_decision": p.get("decision", ""),
                "pred_category": p.get("pred_category") or "",
                "pred_incident_type": p.get("pred_incident_type") or "",
                "pred_summary": p.get("pred_summary") or "",
                "pred_factors": "; ".join(p.get("pred_factors") or []),
                "pred_issues": "; ".join(p.get("issues") or []),
                "criteria_guide": RUBRIC_GUIDE,
                "Rater_1_Tauseef": "",
                "Rater_2_Shehbaz": "",
                "Rater_1_Notes": "",
                "Rater_2_Notes": "",
            })

    print(f"Exported {len(sample)} stratified human-evaluation cases -> {args.out}")


if __name__ == "__main__":
    main()
