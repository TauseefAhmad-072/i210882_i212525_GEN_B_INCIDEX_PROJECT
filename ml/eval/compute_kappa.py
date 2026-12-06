#!/usr/bin/env python
"""Compute Inter-Rater Agreement (Cohen's Kappa) from ml/eval/human_eval_sheet.csv
for AI-4009 Stage D6 (Rater_1_Tauseef vs Rater_2_Shehbaz).

Usage:
  python ml/eval/compute_kappa.py
  python ml/eval/compute_kappa.py --csv ml/eval/human_eval_sheet.csv
  python ml/eval/compute_kappa.py --self-test
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "ml" / "eval" / "human_eval_sheet.csv"
OUT_JSON = ROOT / "ml" / "eval" / "results" / "human_eval_kappa.json"


def interpret_kappa(k: float) -> str:
    if k < 0:
        return "Poor (< 0.00)"
    if k <= 0.20:
        return "Slight (0.00 - 0.20)"
    if k <= 0.40:
        return "Fair (0.21 - 0.40)"
    if k <= 0.60:
        return "Moderate (0.41 - 0.60)"
    if k <= 0.80:
        return "Substantial (0.61 - 0.80)"
    return "Almost Perfect (0.81 - 1.00)"


def compute_metrics(r1: list[str], r2: list[str]) -> dict:
    assert len(r1) == len(r2) and len(r1) > 0
    labels = sorted(set(r1) | set(r2))
    agree = sum(a == b for a, b in zip(r1, r2))
    pct_agree = round(agree / len(r1), 4)

    if len(labels) == 1:
        kappa = 1.0
    else:
        kappa = round(float(cohen_kappa_score(r1, r2, labels=labels)), 4)

    weighted_kappa = None
    try:
        r1_num = [float(x) for x in r1]
        r2_num = [float(x) for x in r2]
        if len(labels) > 1:
            weighted_kappa = round(
                float(cohen_kappa_score(r1_num, r2_num, weights="quadratic")), 4
            )
        else:
            weighted_kappa = 1.0
    except ValueError:
        pass

    cm = confusion_matrix(r1, r2, labels=labels).tolist()
    return {
        "n_rated": len(r1),
        "labels": labels,
        "exact_agreement": pct_agree,
        "cohens_kappa": kappa,
        "cohens_kappa_quadratic": weighted_kappa,
        "interpretation": interpret_kappa(kappa),
        "rater_1_dist": dict(Counter(r1)),
        "rater_2_dist": dict(Counter(r2)),
        "confusion_matrix": cm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--self-test", action="store_true", help="Verify kappa calculation on a synthetic sanity check")
    args = ap.parse_args()

    if args.self_test:
        r1 = ["3", "3", "2", "3", "1", "3", "2", "3", "3", "2"]
        r2 = ["3", "3", "2", "2", "1", "3", "3", "3", "3", "2"]
        res = compute_metrics(r1, r2)
        print("Self-test Cohen's Kappa:", json.dumps(res, indent=2))
        return

    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}. Run ml/eval/human_eval.py first.")

    r1, r2 = [], []
    with args.csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            v1 = (row.get("Rater_1_Tauseef") or "").strip()
            v2 = (row.get("Rater_2_Shehbaz") or "").strip()
            if v1 and v2:
                r1.append(v1)
                r2.append(v2)

    if len(r1) < 2:
        print(
            f"Found {len(r1)} paired ratings in {args.csv}. "
            "Fill in Rater_1_Tauseef and Rater_2_Shehbaz columns (e.g. 1, 2, or 3) and re-run."
        )
        return

    res = compute_metrics(r1, r2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"Saved Cohen's Kappa report -> {args.out}")


if __name__ == "__main__":
    main()
