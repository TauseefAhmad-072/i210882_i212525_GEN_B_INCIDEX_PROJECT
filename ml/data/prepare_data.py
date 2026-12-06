#!/usr/bin/env python
"""Convert public incident datasets you downloaded into train/dev/test JSONL (split by report id).
No synthetic data: labels come only from each dataset's own coded fields.

  python ml/data/prepare_data.py --osha path/to/severe_injury.zip --asrs asrs.csv --ntsb ntsb.csv --max 20000
  python ml/data/prepare_data.py --csv my.csv --text-col narrative --source mydata [--category-col event]
  python ml/data/prepare_data.py --hf-id some/dataset --hf-split train --text-col text --source hfdata
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "api"))
csv.field_size_limit(sys.maxsize)
OUT = ROOT / "data" / "processed"

EVENT_MAP = [("fall", "fall"), ("slip", "fall"), ("trip", "fall"), ("struck", "struck_by"), ("hit by", "struck_by"),
             ("caught", "caught_in"), ("compress", "caught_in"), ("crush", "caught_in"), ("electr", "electrical"),
             ("fire", "fire_explosion"), ("explo", "fire_explosion"), ("vehicle", "vehicle"),
             ("transportation", "vehicle"), ("highway", "vehicle"), ("exposure", "exposure"), ("harmful", "exposure"),
             ("overexert", "overexertion"), ("lifting", "overexertion"), ("repetitive", "overexertion")]


def map_event(title: str | None) -> str | None:
    if not title:
        return None
    t = title.lower()
    for k, v in EVENT_MAP:
        if k in t:
            return v
    return "other"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def col(fields, *cands):
    m = {norm(f): f for f in fields}
    for c in cands:
        if norm(c) in m:
            return m[norm(c)]
    return None


def read_rows(path: str):
    p = Path(path)
    if p.suffix.lower() == ".zip":
        z = zipfile.ZipFile(p)
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        fh = io.TextIOWrapper(z.open(name), encoding="utf-8-sig", errors="replace", newline="")
    else:
        fh = open(p, encoding="utf-8-sig", errors="replace", newline="")
    with fh:
        yield from csv.DictReader(fh)


def clean(t: str | None) -> str | None:
    t = re.sub(r"\s+", " ", t or "").strip()
    return t if 40 <= len(t) <= 3000 else None


def load_osha(path):
    rows = read_rows(path)
    first = next(rows, None)
    if not first:
        return
    f = first.keys()
    c_text, c_ev, c_nat, c_body, c_city, c_id = (col(f, "Final Narrative", "FinalNarrative"), col(f, "EventTitle", "Event Title"),
        col(f, "NatureTitle", "Nature Title"), col(f, "Part of Body Title", "PartOfBodyTitle"), col(f, "City"), col(f, "ID"))
    if not c_text:
        sys.exit(f"OSHA file: no narrative column found in {list(f)[:12]}")
    for i, r in enumerate([first, *rows]):
        t = clean(r.get(c_text))
        if t:
            yield {"id": f"osha-{r.get(c_id) or i}", "source": "osha_sir", "text": t,
                   "labels": {"incident_type": "injury", "event_category": map_event(r.get(c_ev)),
                              "nature": (r.get(c_nat) or "").lower() or None, "body_part": (r.get(c_body) or "").lower() or None,
                              "city": (r.get(c_city) or "").strip() or None}}


def load_generic(path, source, text_cols, id_cols=(), cat_col=None, default_type=None, default_cat=None):
    rows = read_rows(path)
    first = next(rows, None)
    if not first:
        return
    f = first.keys()
    c_text, c_id, c_cat = col(f, *text_cols), col(f, *id_cols), (col(f, cat_col) if cat_col else None)
    if not c_text:
        sys.exit(f"{source}: no text column among {text_cols}; columns are {list(f)[:15]}")
    for i, r in enumerate([first, *rows]):
        t = clean(r.get(c_text))
        if t:
            cat = map_event(r.get(c_cat)) if c_cat else default_cat
            yield {"id": f"{source}-{r.get(c_id) or i}", "source": source, "text": t,
                   "labels": {"incident_type": default_type if (cat or default_type) else None, "event_category": cat}}


def load_hf(hf_id, split, text_col, source):
    from datasets import load_dataset
    for i, r in enumerate(load_dataset(hf_id, split=split)):
        t = clean(r.get(text_col))
        if t:
            yield {"id": f"{source}-{i}", "source": source, "text": t, "labels": {}}


def bucket(rid: str) -> int:
    return int(hashlib.md5(rid.encode()).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osha"); ap.add_argument("--asrs"); ap.add_argument("--ntsb")
    ap.add_argument("--csv"); ap.add_argument("--text-col"); ap.add_argument("--category-col")
    ap.add_argument("--hf-id"); ap.add_argument("--hf-split", default="train"); ap.add_argument("--source", default="custom")
    ap.add_argument("--max", type=int, default=20000, help="max records per source (deterministic subset)")
    a = ap.parse_args()
    sources = []
    if a.osha: sources.append(load_osha(a.osha))
    if a.asrs: sources.append(load_generic(a.asrs, "asrs", ["Narrative", "Report 1 Narrative", "Synopsis"], ["ACN"],
                                           default_type="aviation_occurrence", default_cat="aviation"))
    if a.ntsb: sources.append(load_generic(a.ntsb, "ntsb", ["Narrative", "FactualNarrative", "Analysis", "ProbableCause"],
                                           ["NtsbNo", "EventId", "ev_id"]))
    if a.csv: sources.append(load_generic(a.csv, a.source, [a.text_col or "text"], [], a.category_col))
    if a.hf_id: sources.append(load_hf(a.hf_id, a.hf_split, a.text_col or "text", a.source))
    if not sources:
        sys.exit("Give at least one of --osha --asrs --ntsb --csv --hf-id")
    OUT.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "dev": [], "test": []}
    for src in sources:
        recs = sorted(src, key=lambda r: bucket(r["id"]))[: a.max]
        for r in recs:
            splits[("test", "dev", *["train"] * 8)[bucket(r["id"]) % 10]].append(r)
    for k, v in splits.items():
        with (OUT / f"{k}.jsonl").open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in v)
    idx = [{"id": r["id"], "text": r["text"][:600], "event_category": r["labels"]["event_category"],
            "incident_type": r["labels"].get("incident_type") or "other"}
           for r in splits["train"] if r["labels"].get("event_category")][:20000]
    with (OUT / "train_index.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in idx)
    print({k: len(v) for k, v in splits.items()}, "retrieval index:", len(idx), "->", OUT)


if __name__ == "__main__":
    main()
