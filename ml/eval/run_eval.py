#!/usr/bin/env python
"""Evaluate the full pipeline on the held-out test split (never used for prompts, training or retrieval).
  python ml/eval/run_eval.py --backend rules  --name baseline_rules
  python ml/eval/run_eval.py --backend ollama --model qwen2.5:3b-instruct --name zeroshot_3b
  python ml/eval/run_eval.py --backend ollama --model incidex-3b --name finetuned_3b"""
import argparse
import asyncio
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))
from app.config import settings  # noqa: E402
from app.services.pipeline import process_report  # noqa: E402


def v(x):
    return getattr(x, "value", x)


def macro_f1(gold, pred):
    f1s = []
    for c in sorted(set(gold)):
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1s.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return round(sum(f1s) / len(f1s), 4) if f1s else None


def loose(a, b):
    if not a or not b:
        return False
    sa, sb = {w[:5] for w in a.lower().split()}, {w[:5] for w in b.lower().split()}
    return bool(sa & sb)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rules", "ollama"], required=True)
    ap.add_argument("--model"); ap.add_argument("--n", type=int, default=100); ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    settings.llm_backend = a.backend
    if a.model:
        settings.model = a.model
    recs = [json.loads(l) for l in (ROOT / "data/processed" / f"{a.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if r["labels"].get("event_category")][: a.n]
    rows, lat = [], []
    for r in recs:
        out = await process_report(r["text"], r["id"])
        lat.append(out.latency_ms)
        i = out.incident
        rows.append({"id": r["id"], "valid": i is not None, "abstain": out.status == "NEEDS_REVIEW",
                     "cat": v(i.event_category) if i else None, "type": v(i.incident_type) if i else None,
                     "nature": i.injury_or_damage.nature if i else None, "body": i.injury_or_damage.body_part if i else None,
                     "gold": r["labels"], "factors": len(i.factors) if i else 0, "rejected": len(out.rejected_factors)})
    ok = [x for x in rows if x["valid"]]
    answered = [x for x in ok if not x["abstain"]]
    acc = lambda xs, k, g: round(sum(x[k] == x["gold"][g] for x in xs) / len(xs), 4) if xs else None  # noqa: E731
    nat = [x for x in ok if x["gold"].get("nature")]
    bod = [x for x in ok if x["gold"].get("body_part")]
    res = {
        "name": a.name, "backend": a.backend, "model": settings.model if a.backend == "ollama" else "rules-v1", "n": len(rows),
        "schema_valid_rate": round(len(ok) / len(rows), 4) if rows else None,
        "category_accuracy": acc(ok, "cat", "event_category"),
        "category_macro_f1": macro_f1([x["gold"]["event_category"] for x in ok], [x["cat"] for x in ok]),
        "incident_type_accuracy": acc([x for x in ok if x["gold"].get("incident_type")], "type", "incident_type"),
        "nature_match": round(sum(loose(x["nature"], x["gold"]["nature"]) for x in nat) / len(nat), 4) if nat else None,
        "body_part_match": round(sum(loose(x["body"], x["gold"]["body_part"]) for x in bod) / len(bod), 4) if bod else None,
        "abstain_rate": round(sum(x["abstain"] for x in rows) / len(rows), 4) if rows else None,
        "accuracy_on_answered": acc(answered, "cat", "event_category"), "coverage": round(len(answered) / len(rows), 4) if rows else None,
        "factors_per_report": round(statistics.mean(x["factors"] for x in rows), 2) if rows else None,
        "rejected_factor_rate": round(sum(x["rejected"] for x in rows) / max(1, sum(x["rejected"] + x["factors"] for x in rows)), 4),
        "latency_ms_median": int(statistics.median(lat)) if lat else None,
        "latency_ms_p95": int(sorted(lat)[int(0.95 * (len(lat) - 1))]) if lat else None,
    }
    errs = defaultdict(list)
    for x in ok:
        if x["cat"] != x["gold"]["event_category"]:
            errs[f"{x['gold']['event_category']}->{x['cat']}"].append(x["id"])
    res["error_groups"] = {k: {"count": len(v), "examples": v[:3]} for k, v in sorted(errs.items(), key=lambda kv: -len(kv[1]))[:10]}
    out = ROOT / "ml/eval/results" / f"{a.name}.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


asyncio.run(main())
