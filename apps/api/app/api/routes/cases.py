import io
import re
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from app import db
from app.api.routes.deps import Actor, get_actor, require
from app.config import settings
from app.schemas.incident import BLOCKING, IncidentRecord
from app.services import detector, notify
from app.services.aggregation import aggregate, to_csv, to_parquet
from app.services.pipeline import process_report
from app.services.retrieval import get_retriever, tok
from app.services.review import Edit, EditError, apply_edit
from app.taxonomy import TAX

router = APIRouter(prefix="/api/v1", dependencies=[Depends(get_actor)])
multimodal_router = APIRouter(prefix="/api", dependencies=[Depends(get_actor)])
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class ReportIn(BaseModel):
    text: str = Field(min_length=20)
    source_id: str = Field(default="adhoc", max_length=128)


class ReturnIn(BaseModel):
    reason: str = ""


class AssignIn(BaseModel):
    email: str


async def _process(
    text: str,
    source_id: str,
    *,
    case_id: str | None = None,
    visual_detections: list[dict] | None = None,
    annotated_image_url: str | None = None,
    domain: str | None = None,
) -> IncidentRecord:
    if len(text) > settings.max_report_chars:
        raise HTTPException(413, f"Report exceeds {settings.max_report_chars} characters")
    try:
        return await process_report(
            text,
            source_id,
            case_id=case_id,
            visual_detections=visual_detections,
            annotated_image_url=annotated_image_url,
            domain=domain,
        )
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Local model server error: {e}. Is Ollama running and the model pulled "
                                 f"(ollama pull {settings.model})?") from e


def _dup_check(text: str, allow: bool) -> None:
    ex = None if allow else db.find_by_hash(db.text_hash(text))
    if ex:
        raise HTTPException(409, {"message": "Duplicate report", "existing_case_id": ex["id"]})


def _case_or_404(cid: str) -> dict:
    c = db.get_case(cid)
    if not c:
        raise HTTPException(404, "case not found")
    return c


def _human_edits(rec: dict) -> int:
    return sum(1 for p in rec.get("provenance", []) if p.get("method") == "human")


@router.get("/taxonomy")
def taxonomy():
    return {"version": TAX["version"], "incident_types": [x["code"] for x in TAX["incident_types"]],
            "event_categories": [x["code"] for x in TAX["event_categories"]],
            "factors": [x["code"] for x in TAX["factors"]], "severities": TAX["severities"]}


@router.get("/me")
def me(actor: Actor = Depends(get_actor)):
    return actor


@router.post("/extract", response_model=IncidentRecord)
async def extract(req: ReportIn):
    """Stateless: run the pipeline and return the record without storing it."""
    return await _process(req.text, req.source_id)


@router.post("/cases")
async def create_case(req: ReportIn, allow_duplicate: bool = False, actor: Actor = Depends(get_actor)):
    _dup_check(req.text, allow_duplicate)
    rec = await _process(req.text, req.source_id)
    return db.create_case(req.source_id, req.text, rec, actor.user, actor.role)


@router.post("/cases/upload")
async def upload_case(file: UploadFile = File(...), allow_duplicate: bool = False, actor: Actor = Depends(get_actor)):
    raw = await file.read()
    name = file.filename or "upload"
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        try:
            text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(raw)).pages).strip()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"Could not read PDF: {e}") from e
        if len(text) < 20:
            raise HTTPException(422, "PDF has no text layer. Scanned PDFs need the Extended OCR path (X1).")
    else:
        text = raw.decode("utf-8", errors="replace").strip()
    if len(text) < 20:
        raise HTTPException(422, "File contains too little text")
    _dup_check(text, allow_duplicate)
    rec = await _process(text, name)
    return db.create_case(name, text, rec, actor.user, actor.role)


async def _analyze_multimodal_impl(
    text: str,
    image: UploadFile | None,
    domain: Literal["auto", "industrial", "traffic"],
    source_id: str,
    allow_duplicate: bool,
    actor: Actor,
) -> dict:
    clean_text = text.strip()
    if len(clean_text) < 20:
        raise HTTPException(422, "Narrative text must be at least 20 characters")
    _dup_check(clean_text, allow_duplicate)

    cid = str(uuid4())
    det_res: dict = {
        "available": False,
        "domain_requested": domain,
        "domain_used": domain if domain != "auto" else None,
        "detections": [],
        "annotated_image_url": None,
        "model_name": None,
        "error": None,
    }
    if image is not None and (image.filename or ""):
        raw_img = await image.read()
        if raw_img:
            try:
                det_res = detector.detect_scene(
                    raw_img,
                    filename=image.filename or "scene.jpg",
                    domain=domain,
                    case_id=cid,
                    text=clean_text,
                )
            except ValueError as e:
                raise HTTPException(422, str(e)) from e

    rec = await _process(
        clean_text,
        source_id,
        case_id=cid,
        visual_detections=det_res["detections"],
        annotated_image_url=det_res["annotated_image_url"],
        domain=det_res["domain_used"] or domain,
    )
    case = db.create_case(source_id, clean_text, rec, actor.user, actor.role)
    return {
        **case,
        "annotated_image_url": det_res["annotated_image_url"],
        "detections": det_res["detections"],
        "domain": det_res["domain_used"] or domain,
        "yolo_available": det_res["available"],
    }


@router.post("/cases/analyze-multimodal")
async def analyze_multimodal_v1(
    text: str = Form(...),
    image: UploadFile | None = File(None),
    domain: Literal["auto", "industrial", "traffic"] = Form("auto"),
    source_id: str = Form("multimodal"),
    allow_duplicate: bool = Form(False),
    actor: Actor = Depends(get_actor),
):
    return await _analyze_multimodal_impl(text, image, domain, source_id, allow_duplicate, actor)


@multimodal_router.post("/cases/analyze-multimodal")
async def analyze_multimodal(
    text: str = Form(...),
    image: UploadFile | None = File(None),
    domain: Literal["auto", "industrial", "traffic"] = Form("auto"),
    source_id: str = Form("multimodal"),
    allow_duplicate: bool = Form(False),
    actor: Actor = Depends(get_actor),
):
    return await _analyze_multimodal_impl(text, image, domain, source_id, allow_duplicate, actor)


@router.get("/cases")
def list_cases(status: str | None = None, event_category: str | None = None, incident_type: str | None = None,
               assignee: str | None = None, q: str | None = None, limit: int = Query(50, ge=1, le=500),
               offset: int = Query(0, ge=0),
               sort: str = Query("created_desc", pattern="^(created_desc|created_asc|confidence_asc|confidence_desc)$")):
    items = []
    for c in db.list_cases(status):
        inc = c["record"].get("incident") or {}
        if event_category and inc.get("event_category") != event_category:
            continue
        if incident_type and inc.get("incident_type") != incident_type:
            continue
        if assignee and c["assignee"] != assignee:
            continue
        if q and q.lower() not in (c["text"] + " " + (inc.get("summary") or "")).lower():
            continue
        items.append({"id": c["id"], "source_id": c["source_id"], "status": c["status"], "created_at": c["created_at"],
                      "assignee": c["assignee"], "event_category": inc.get("event_category"),
                      "incident_type": inc.get("incident_type"), "confidence": inc.get("confidence"),
                      "summary": inc.get("summary"), "backend": c["record"].get("backend"),
                      "issue_codes": [i["code"] for i in c["record"].get("issues", [])],
                      "human_edits": _human_edits(c["record"])})
    if sort.startswith("confidence"):
        items.sort(key=lambda x: x["confidence"] if x["confidence"] is not None else 2, reverse=sort.endswith("desc"))
    elif sort == "created_asc":
        items.reverse()
    return {"total": len(items), "limit": limit, "offset": offset, "items": items[offset: offset + limit]}


@router.get("/cases/{cid}")
def get_case(cid: str):
    c = _case_or_404(cid)
    c["audit"] = db.list_audit(cid)
    return c


@router.get("/cases/{cid}/similar")
def similar(cid: str, k: int = Query(5, ge=1, le=20)):
    """Nearest labelled reference cases (training index), hybrid safety docs, and nearest local cases."""
    c = _case_or_404(cid)
    retr = get_retriever()
    ref = [{"id": x["id"], "event_category": x["event_category"], "incident_type": x["incident_type"], "text": x["text"][:300]}
           for x in retr.neighbours(c["text"], k=k, case_id=cid)]
    hybrid_docs = retr.search_hybrid(c["text"], k=k, case_id=cid)
    others = [x for x in db.list_cases() if x["id"] != cid][:2000]
    local = []
    if others:
        scores = BM25Okapi([tok(x["text"]) for x in others]).get_scores(tok(c["text"]))
        for i in sorted(range(len(others)), key=lambda i: -scores[i])[:k]:
            if scores[i] > 0:
                inc = others[i]["record"].get("incident") or {}
                local.append({"case_id": others[i]["id"], "status": others[i]["status"], "score": round(float(scores[i]), 3),
                              "event_category": inc.get("event_category"), "summary": inc.get("summary")})
    return {"reference": ref, "hybrid_docs": hybrid_docs, "local": local}


@router.patch("/cases/{cid}")
def edit_case(cid: str, edit: Edit, actor: Actor = Depends(get_actor)):
    c = _case_or_404(cid)
    if c["status"] == "APPROVED":
        raise HTTPException(409, "Approved cases are locked")
    rec = IncidentRecord.model_validate(c["record"])
    try:
        new, diff = apply_edit(rec, c["text"], edit, actor.user)
    except EditError as e:
        raise HTTPException(422, str(e)) from e
    return db.save_record(cid, new, "edited", c["status"], actor.user, actor.role, {"changes": diff})


@router.post("/cases/{cid}/reprocess")
async def reprocess(cid: str, force: bool = False, actor: Actor = Depends(get_actor)):
    """Re-run the pipeline on the stored text (e.g. after switching to the fine-tuned model). Discards analyst edits."""
    c = _case_or_404(cid)
    if c["status"] == "APPROVED":
        raise HTTPException(409, "Approved cases are locked")
    if c["status"] == "UNDER_REVIEW" and not force:
        raise HTTPException(409, "Case has analyst edits; pass force=true to discard them")
    prev_rec = c["record"]
    rec = await _process(
        c["text"],
        c["source_id"],
        case_id=cid,
        visual_detections=prev_rec.get("visual_evidence") or [],
        annotated_image_url=prev_rec.get("annotated_image_url"),
        domain=prev_rec.get("domain"),
    )
    return db.save_record(cid, rec, "reprocessed", c["status"], actor.user, actor.role,
                          {"backend": rec.backend, "model": rec.model_version, "latency_ms": rec.latency_ms})


@router.post("/cases/{cid}/assign")
async def assign(cid: str, body: AssignIn, actor: Actor = Depends(get_actor)):
    if not EMAIL.match(body.email):
        raise HTTPException(422, "Invalid email address")
    c = _case_or_404(cid)
    case = db.set_assignee(cid, body.email, c["status"], actor.user, actor.role)
    inc = c["record"].get("incident") or {}
    msg = await notify.send(
        body.email, f"INCIDEX: case assigned for review ({c['status']})",
        f"Case {cid} ({c['source_id']}) was assigned to you by {actor.user}.\n\nSummary: {inc.get('summary', 'n/a')}\n"
        f"Category: {inc.get('event_category', 'n/a')}  Confidence: {inc.get('confidence', 'n/a')}\n\n"
        f"Open: {settings.public_url}/#case={cid}\n", cid)
    return {"case": case, "notification": msg}


@router.post("/cases/{cid}/approve")
def approve(cid: str, actor: Actor = Depends(get_actor)):
    require(actor, "supervisor", "admin")
    c = _case_or_404(cid)
    if c["status"] not in {"READY_FOR_ANALYST", "UNDER_REVIEW"}:
        raise HTTPException(409, f"Cannot approve a case in state {c['status']}")
    rec = IncidentRecord.model_validate(c["record"])
    blocking = [i.code for i in rec.issues if i.code in BLOCKING]
    if rec.incident is None or blocking:
        raise HTTPException(409, f"Unresolved blocking issues: {blocking or ['no incident']}. Edit or confirm first.")
    return db.save_record(cid, rec.model_copy(update={"status": "APPROVED"}), "approved", c["status"], actor.user, actor.role)


@router.post("/cases/{cid}/return")
def return_case(cid: str, body: ReturnIn, actor: Actor = Depends(get_actor)):
    c = _case_or_404(cid)
    if c["status"] == "APPROVED":
        raise HTTPException(409, "Approved cases are locked")
    rec = IncidentRecord.model_validate(c["record"])
    return db.save_record(cid, rec.model_copy(update={"status": "RETURNED"}), "returned", c["status"],
                          actor.user, actor.role, {"reason": body.reason})


def _scope(scope: str) -> list[IncidentRecord]:
    return [IncidentRecord.model_validate(c["record"]) for c in db.list_cases("APPROVED" if scope == "approved" else None)]


@router.get("/aggregate")
def aggregate_ep(scope: str = Query("approved", pattern="^(approved|all)$")):
    by_status: dict[str, int] = {}
    for c in db.list_cases():
        by_status[c["status"]] = by_status.get(c["status"], 0) + 1
    return {"scope": scope, "by_status": by_status, **aggregate(_scope(scope))}


@router.get("/export.csv")
def export_csv(scope: str = Query("approved", pattern="^(approved|all)$")):
    return Response(to_csv(_scope(scope)), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=incidex_{scope}.csv"})


@router.get("/export.parquet")
def export_parquet(scope: str = Query("approved", pattern="^(approved|all)$")):
    return Response(to_parquet(_scope(scope)), media_type="application/vnd.apache.parquet",
                    headers={"Content-Disposition": f"attachment; filename=incidex_{scope}.parquet"})
