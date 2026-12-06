#!/usr/bin/env python
"""Build supervised fine-tuning data (chat format) from processed JSONL. Targets are derived only from
dataset-native labels by deterministic code. Prompts are imported from the API so train == inference.
Tasks: extract (summary, location if in text, injury nature/body part) and classify (type/category with
retrieved neighbours; confidence target = neighbour agreement, not a constant)."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))
from app.schemas.incident import ClassOut, ExtractionOut, RawInjury, RawValue  # noqa: E402
from app.services import prompts  # noqa: E402
from app.services.retrieval import Retriever  # noqa: E402
from app.services.rules import sentences  # noqa: E402
from app.services.spans import locate_span  # noqa: E402

PROC = ROOT / "data" / "processed"


def msgs(m, target: str) -> dict:
    return {"messages": [*m, {"role": "assistant", "content": target}]}


def extract_target(r) -> ExtractionOut:
    t, lab = r["text"], r["labels"]
    sents = sentences(t) or [t]
    summary = (sents[0] if len(sents[0]) >= 20 else " ".join(sents[:2]))[:400].rstrip()
    city = lab.get("city")
    loc = locate_span(t, city) if city else None
    ev = None
    keys = [k for k in (lab.get("nature"), lab.get("body_part")) if k]
    stems = [w[:5] for k in keys for w in re.findall(r"[a-z]{4,}", k)]
    for s in sents:
        if any(st in s.lower() for st in stems):
            ev = s
            break
    return ExtractionOut(
        summary=summary if len(summary) >= 20 else t[:400],
        event_date=RawValue(), activity=RawValue(),
        location=RawValue(value=loc.quote, evidence=loc.quote) if loc else RawValue(),
        injury_or_damage=RawInjury(nature=lab.get("nature"), body_part=lab.get("body_part"), severity=None, evidence=ev),
    )


def build(split: str, limit: int, retr: Retriever, out: Path):
    n = 0
    with (PROC / f"{split}.jsonl").open(encoding="utf-8") as fh, out.open("w", encoding="utf-8") as fo:
        for line in fh:
            r = json.loads(line)
            lab = r["labels"]
            if not lab.get("event_category"):
                continue
            fo.write(json.dumps(msgs(prompts.extract_messages(r["text"]), extract_target(r).model_dump_json()), ensure_ascii=False) + "\n")
            neigh = retr.neighbours(r["text"], k=5, exclude_id=r["id"])
            same = sum(1 for x in neigh if x["event_category"] == lab["event_category"])
            conf = round(min(0.95, max(0.3, same / len(neigh))), 2) if neigh else 0.7
            tgt = ClassOut(incident_type=lab.get("incident_type") or "other", event_category=lab["event_category"], confidence=conf)
            fo.write(json.dumps(msgs(prompts.classify_messages(r["text"], retr.type_defs(), retr.category_defs(), neigh[:3]),
                                     tgt.model_dump_json()), ensure_ascii=False) + "\n")
            n += 1
            if n >= limit:
                break
    print(f"{split}: {n} reports -> {2 * n} examples -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--max-dev", type=int, default=200)
    a = ap.parse_args()
    retr = Retriever(PROC / "train_index.jsonl")
    if not retr.cases:
        sys.exit("Run prepare_data.py first (needs data/processed/train_index.jsonl)")
    build("train", a.max_train, retr, PROC / "sft_train.jsonl")
    build("dev", a.max_dev, retr, PROC / "sft_dev.jsonl")
