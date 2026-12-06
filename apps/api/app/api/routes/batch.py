import csv
import io
import json

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app import db
from app.api.routes.deps import Actor, get_actor
from app.config import settings
from app.services.pipeline import process_report

router = APIRouter(prefix="/api/v1", dependencies=[Depends(get_actor)])


class BatchItem(BaseModel):
    text: str
    source_id: str | None = None


class BatchIn(BaseModel):
    items: list[BatchItem] = Field(min_length=1)
    allow_duplicates: bool = False


async def run_job(job_id: str, items: list[dict], actor: Actor, allow_dup: bool) -> None:
    """Sequential on purpose: one local GPU. Per-item failures are recorded and do not stop the job."""
    case_ids: list[str] = []
    errors: list[dict] = []
    done = skipped = failed = 0
    db.update_job(job_id, status="running")
    for idx, it in enumerate(items):
        text, sid = (it.get("text") or "").strip(), it.get("source_id") or f"batch-{idx + 1}"
        try:
            if not 20 <= len(text) <= settings.max_report_chars:
                raise ValueError(f"text length must be 20..{settings.max_report_chars} characters")
            if not allow_dup and db.find_by_hash(db.text_hash(text)):
                skipped += 1
            else:
                rec = await process_report(text, sid)
                case_ids.append(db.create_case(sid, text, rec, actor.user, actor.role)["id"])
                done += 1
        except Exception as e:  # noqa: BLE001
            failed += 1
            errors.append({"index": idx, "source_id": sid, "error": str(e)[:300]})
        db.update_job(job_id, done=done, skipped=skipped, failed=failed, case_ids=case_ids, errors=errors)
    db.update_job(job_id, status="completed" if failed < len(items) else "failed")


def _start(items: list[dict], actor: Actor, allow_dup: bool, bg: BackgroundTasks) -> dict:
    if len(items) > settings.max_batch:
        raise HTTPException(413, f"Batch exceeds {settings.max_batch} items")
    jid = db.create_job(len(items), actor.user)
    bg.add_task(run_job, jid, items, actor, allow_dup)
    return db.get_job(jid)


@router.post("/cases/batch")
def batch(body: BatchIn, bg: BackgroundTasks, actor: Actor = Depends(get_actor)):
    """Queue many reports. Poll GET /jobs/{id}."""
    return _start([i.model_dump() for i in body.items], actor, body.allow_duplicates, bg)


@router.post("/cases/batch/upload")
async def batch_upload(bg: BackgroundTasks, file: UploadFile = File(...), text_col: str = Query("text"),
                       id_col: str = Query(""), allow_duplicates: bool = False, actor: Actor = Depends(get_actor)):
    """CSV (choose the text column) or JSONL ({"text":..., "source_id":...} per line)."""
    raw = (await file.read()).decode("utf-8-sig", errors="replace")
    name = (file.filename or "").lower()
    items: list[dict] = []
    if name.endswith(".jsonl"):
        for n, line in enumerate(filter(str.strip, raw.splitlines()), 1):
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                raise HTTPException(422, f"Line {n} is not valid JSON: {e}") from e
            items.append({"text": o.get("text", ""), "source_id": o.get("source_id")})
    elif name.endswith(".csv"):
        rd = csv.DictReader(io.StringIO(raw))
        if text_col not in (rd.fieldnames or []):
            raise HTTPException(422, f"Column {text_col!r} not found. Columns: {rd.fieldnames}")
        items = [{"text": r.get(text_col, ""), "source_id": (r.get(id_col) if id_col else None)} for r in rd]
    else:
        raise HTTPException(422, "Upload a .csv or .jsonl file")
    if not items:
        raise HTTPException(422, "No rows found")
    return _start(items, actor, allow_duplicates, bg)


@router.get("/jobs")
def jobs(limit: int = Query(20, ge=1, le=100)):
    return db.list_jobs(limit)


@router.get("/jobs/{jid}")
def job(jid: str):
    j = db.get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j
