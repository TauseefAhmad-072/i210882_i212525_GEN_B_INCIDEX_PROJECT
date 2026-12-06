import csv
import io
import statistics

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel

from app import db
from app.api.routes.deps import Actor, get_actor, require
from app.config import settings
from app.services import notify, provenance

router = APIRouter(prefix="/api/v1", dependencies=[Depends(get_actor)])


class DigestIn(BaseModel):
    to: str | None = None


@router.get("/metrics")
def metrics():
    """System and user-level metrics used for the evaluation chapter."""
    cases, created = db.list_cases(), db.created_states()
    by_status, backends, lat, edits = {}, {}, [], []
    for c in cases:
        r = c["record"]
        by_status[c["status"]] = by_status.get(c["status"], 0) + 1
        backends[r.get("backend", "?")] = backends.get(r.get("backend", "?"), 0) + 1
        lat.append(r.get("latency_ms", 0))
        edits.append(sum(1 for p in r.get("provenance", []) if p.get("method") == "human"))
    approved = [e for c, e in zip(cases, edits) if c["status"] == "APPROVED"]
    n = len(cases)
    return {
        "cases": n, "by_status": by_status, "backends": backends,
        "abstention_rate": round(sum(1 for s in created.values() if s == "NEEDS_REVIEW") / len(created), 3) if created else None,
        "approved_without_edits_rate": round(sum(1 for e in approved if e == 0) / len(approved), 3) if approved else None,
        "mean_human_field_edits": round(statistics.mean(edits), 2) if edits else None,
        "latency_ms_median": int(statistics.median(lat)) if lat else None,
        "latency_ms_p95": int(sorted(lat)[int(0.95 * (len(lat) - 1))]) if lat else None,
    }


@router.post("/notifications/digest")
async def digest(body: DigestIn, actor: Actor = Depends(get_actor)):
    require(actor, "supervisor", "admin")
    cases = db.list_cases()
    counts: dict[str, int] = {}
    for c in cases:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    pending = [c for c in cases if c["status"] in {"NEEDS_REVIEW", "READY_FOR_ANALYST", "UNDER_REVIEW"}][:20]
    lines = [f"INCIDEX digest: {len(cases)} cases", *(f"  {k}: {v}" for k, v in sorted(counts.items())), "", "Awaiting review:"]
    for c in pending:
        inc = c["record"].get("incident") or {}
        lines.append(f"- [{c['status']}] {c['id'][:8]} {inc.get('event_category', '-')}: {(inc.get('summary') or c['source_id'])[:100]}")
    to = body.to or settings.notify_to
    if not to:
        raise HTTPException(422, "No recipient: pass `to` or set INCIDEX_NOTIFY_TO")
    return await notify.send(to, "INCIDEX review digest", "\n".join(lines))


@router.get("/notifications")
def notifications(limit: int = Query(50, ge=1, le=200), actor: Actor = Depends(get_actor)):
    require(actor, "supervisor", "admin")
    return db.list_outbox(limit)


@router.get("/audit.csv")
def audit_csv(actor: Actor = Depends(get_actor)):
    require(actor, "supervisor", "admin")
    rows = db.all_audit()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["id", "ts", "case_id", "actor", "role", "action", "prev_state", "new_state", "detail_json"])
    w.writeheader()
    w.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=incidex_audit.csv"})


@router.get("/observability")
def observability(
    case_id: str | None = None,
    component: str | None = None,
    limit: int = Query(100, ge=1, le=500),
):
    rows = provenance.list_ai_logs(case_id=case_id, component=component, limit=limit)
    return {"count": len(rows), "log_path": str(settings.obs_log_path), "items": rows}
