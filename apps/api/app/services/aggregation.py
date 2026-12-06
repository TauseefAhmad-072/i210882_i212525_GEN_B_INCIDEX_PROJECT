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


def to_csv(records: list[IncidentRecord]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for r in records:
        i = r.incident
        if i is None:
            continue
        w.writerow({
            "case_id": r.case_id, "source_id": r.source_id, "status": r.status,
            "event_date": i.event_date.isoformat() if i.event_date else "", "location": i.location or "",
            "activity": i.activity or "", "incident_type": _v(i.incident_type), "event_category": _v(i.event_category),
            "severity": _v(i.injury_or_damage.severity) or "", "nature": i.injury_or_damage.nature or "",
            "body_part": i.injury_or_damage.body_part or "", "factors": ";".join(_v(f.code) for f in i.factors),
            "confidence": i.confidence, "summary": i.summary,
        })
    return buf.getvalue()
