import csv
import io
from collections import Counter

from app.schemas.incident import IncidentRecord

CSV_COLUMNS = ["case_id", "source_id", "status", "event_date", "location", "activity", "incident_type",
               "event_category", "severity", "nature", "body_part", "factors", "confidence", "summary"]


def _v(x):
    return getattr(x, "value", x)


def aggregate(records: list[IncidentRecord]) -> dict:
    c = {k: Counter() for k in ("incident_type", "event_category", "severity", "factor", "month")}
    n = 0
    for r in records:
        i = r.incident
        if i is None:
            continue
        n += 1
        c["incident_type"][_v(i.incident_type)] += 1
        c["event_category"][_v(i.event_category)] += 1
        c["severity"][_v(i.injury_or_damage.severity) or "unknown"] += 1
        for f in i.factors:
            c["factor"][_v(f.code)] += 1
        c["month"][i.event_date.strftime("%Y-%m") if i.event_date else "unknown"] += 1
    return {"records": n, **{k: dict(v.most_common()) for k, v in c.items()}}


def _rows(records: list[IncidentRecord]) -> list[dict]:
    rows = []
    for r in records:
        i = r.incident
        if i is None:
            continue
        rows.append({
            "case_id": r.case_id, "source_id": r.source_id, "status": r.status,
            "event_date": i.event_date.isoformat() if i.event_date else "", "location": i.location or "",
            "activity": i.activity or "", "incident_type": _v(i.incident_type), "event_category": _v(i.event_category),
            "severity": _v(i.injury_or_damage.severity) or "", "nature": i.injury_or_damage.nature or "",
            "body_part": i.injury_or_damage.body_part or "", "factors": ";".join(_v(f.code) for f in i.factors),
            "confidence": float(i.confidence), "summary": i.summary,
        })
    return rows


def to_csv(records: list[IncidentRecord]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    w.writerows(_rows(records))
    return buf.getvalue()


def to_parquet(records: list[IncidentRecord]) -> bytes:
    import polars as pl

    schema = {
        "case_id": pl.String, "source_id": pl.String, "status": pl.String,
        "event_date": pl.String, "location": pl.String, "activity": pl.String,
        "incident_type": pl.String, "event_category": pl.String, "severity": pl.String,
        "nature": pl.String, "body_part": pl.String, "factors": pl.String,
        "confidence": pl.Float64, "summary": pl.String,
    }
    rows = _rows(records)
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()
