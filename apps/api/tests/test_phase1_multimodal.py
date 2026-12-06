import io
import json
from pathlib import Path

import polars as pl
from fastapi.testclient import TestClient
from PIL import Image

from app.config import ROOT, settings
from app.main import app
from app.services import detector, llm_client, provenance
from app.services.retrieval import get_retriever
from app.services.spans import locate_span, verify_span

client = TestClient(app)
SUP = {"X-Role": "supervisor", "X-User": "sup"}

FALL_TEXT = (
    "On 2024-04-10 a technician at Plant B in Karachi slipped on leaked oil near the press and fractured his ankle. "
    "No guardrail was installed and the supervisor was not informed."
)


def _sample_image_bytes() -> bytes:
    sample_dir = ROOT / "data" / "industrial-hazard" / "valid" / "images"
    if sample_dir.exists():
        imgs = list(sample_dir.glob("*.jpg")) + list(sample_dir.glob("*.png"))
        if imgs:
            return imgs[0].read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(220, 100, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def test_span_guard_clears_ungrounded_fields_and_rejects_factors(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")

    async def fake(messages, schema, model=None):
        sys = messages[0]["content"]
        if "Task: EXTRACT" in sys:
            return json.dumps({
                "summary": "A technician slipped on oil at Plant B and fractured his ankle.",
                "event_date": {"value": "2024-04-10", "evidence": "2024-04-10"},
                "location": {"value": "Islamabad", "evidence": "in Islamabad"},  # hallucinated -> must be cleared!
                "activity": {"value": "welding", "evidence": None},              # value without evidence -> cleared!
                "injury_or_damage": {
                    "nature": "fracture",
                    "body_part": "ankle",
                    "severity": "severe",
                    "evidence": "fractured his ankle",
                },
            })
        if "Task: FACTORS" in sys:
            return json.dumps({
                "factors": [
                    {"code": "missing_protection", "justification": "No guardrail was installed", "rationale": "valid"},
                    {"code": "training_gap", "justification": "worker was never trained", "rationale": "hallucinated"},
                ]
            })
        return json.dumps({"incident_type": "injury", "event_category": "fall", "confidence": 0.9})

    monkeypatch.setattr(llm_client, "chat_json", fake)
    r = client.post("/api/v1/extract", json={"text": FALL_TEXT}).json()
    inc = r["incident"]
    assert inc["event_date"] == "2024-04-10"
    assert inc["location"] is None
    assert inc["activity"] is None
    assert inc["injury_or_damage"]["nature"] == "fracture"
    assert [f["code"] for f in inc["factors"]] == ["missing_protection"]
    assert [f["code"] for f in r["rejected_factors"]] == ["training_gap"]
    issue_fields = {(i["code"], i["field"]) for i in r["issues"]}
    assert ("evidence_not_found", "location") in issue_fields
    assert ("evidence_not_found", "activity") in issue_fields
    assert ("factor_rejected", "factors") in issue_fields
    s = locate_span(FALL_TEXT, "fractured his ankle")
    assert verify_span(FALL_TEXT, s)


def test_hybrid_rag_rrf_and_abstention_routing(monkeypatch):
    retr = get_retriever()
    hits = retr.search_hybrid(FALL_TEXT, k=5, case_id="test-rag")
    assert hits
    assert all("rrf_score" in h and "bm25_score" in h for h in hits)

    # Force deterministic abstention via high retrieval similarity threshold
    monkeypatch.setattr(settings, "retrieval_similarity_threshold", 0.99)
    # Provide a deterministic unit-norm embedder fallback if offline without cached HF model
    if retr._get_embedder() is None:
        import numpy as np
        monkeypatch.setattr(retr, "_encode", lambda texts, **kw: np.ones((len(texts), 8), dtype=np.float32) * 0.25)
    res = retr.retrieve(FALL_TEXT, k=5, case_id="test-abstain")
    assert res["decision"] == "ABSTAIN"

    c = client.post("/api/v1/cases?allow_duplicate=true", json={"text": FALL_TEXT, "source_id": "rag-abstain"}).json()
    assert c["status"] == "NEEDS_REVIEW"
    assert c["record"]["decision"] == "ABSTAIN"
    assert any(i["code"] == "low_retrieval_similarity" for i in c["record"]["issues"])

    # Supervisor cannot approve while abstained; analyst confirmation clears it
    assert client.post(f"/api/v1/cases/{c['id']}/approve", headers=SUP).status_code == 409
    edited = client.patch(f"/api/v1/cases/{c['id']}", json={"confirm_classification": True}).json()
    assert edited["record"]["decision"] == "PROCEED"
    assert client.post(f"/api/v1/cases/{c['id']}/approve", headers=SUP).json()["status"] == "APPROVED"


def test_multimodal_yolo_endpoint_and_fallback(monkeypatch, tmp_path):
    img_bytes = _sample_image_bytes()
    resp = client.post(
        "/api/cases/analyze-multimodal",
        data={"text": FALL_TEXT + " Scene photo shows fire and missing PPE.", "domain": "auto", "allow_duplicate": "true"},
        files={"image": ("scene.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["annotated_image_url"] and body["annotated_image_url"].startswith("/uploads/")
    assert isinstance(body["detections"], list)
    assert body["record"]["annotated_image_url"] == body["annotated_image_url"]
    assert client.get(body["annotated_image_url"]).status_code == 200

    # Narrative-only multimodal request (optional image omitted)
    resp_no_img = client.post(
        "/api/cases/analyze-multimodal",
        data={"text": FALL_TEXT + " No image attached.", "domain": "industrial", "allow_duplicate": "true"},
    )
    assert resp_no_img.status_code == 200
    assert resp_no_img.json()["annotated_image_url"] is None

    # Invalid image returns 422
    bad_img = client.post(
        "/api/cases/analyze-multimodal",
        data={"text": FALL_TEXT + " Bad image bytes.", "domain": "traffic", "allow_duplicate": "true"},
        files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad_img.status_code == 422

    # Graceful fallback when weights directory has no .pt files
    monkeypatch.setattr(settings, "models_dir", tmp_path)
    fb = detector.detect_scene(img_bytes, domain="auto", case_id="missing-weights")
    assert fb["available"] is False and fb["detections"] == []

    # Clean up test-generated annotated images from static/uploads
    for url in (body["annotated_image_url"], fb["annotated_image_url"]):
        if url:
            (settings.uploads_dir / Path(url).name).unlink(missing_ok=True)


def test_ai_observability_db_and_jsonl(monkeypatch):
    obs_file = settings.obs_log_path
    before_lines = len(obs_file.read_text(encoding="utf-8").splitlines()) if obs_file.exists() else 0

    monkeypatch.setattr(settings, "llm_backend", "ollama")

    async def fake(messages, schema, model=None):
        sys = messages[0]["content"]
        if "Task: EXTRACT" in sys:
            return json.dumps({
                "summary": "A technician slipped on oil at Plant B and fractured his ankle.",
                "event_date": {"value": "2024-04-10", "evidence": "2024-04-10"},
            })
        if "Task: FACTORS" in sys:
            return json.dumps({"factors": []})
        return json.dumps({"incident_type": "injury", "event_category": "fall", "confidence": 0.85})

    monkeypatch.setattr(llm_client, "chat_json", fake)
    img_bytes = _sample_image_bytes()
    resp = client.post(
        "/api/cases/analyze-multimodal",
        data={"text": FALL_TEXT + " Observability trace check.", "domain": "industrial", "allow_duplicate": "true"},
        files={"image": ("obs.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    cid = resp.json()["record"]["case_id"]

    db_logs = provenance.list_ai_logs(case_id=cid, limit=50)
    components = {x["component"] for x in db_logs}
    assert "yolo" in components
    assert any(c.startswith("ollama_") for c in components)
    assert all(x["cost_usd"] == 0.0 for x in db_logs)
    assert all(x["status"] in {"ok", "fallback"} for x in db_logs)

    obs_api = client.get(f"/api/v1/observability?case_id={cid}").json()
    assert obs_api["count"] >= len(db_logs)

    assert obs_file.exists()
    after_lines = obs_file.read_text(encoding="utf-8").splitlines()
    assert len(after_lines) > before_lines
    recent = [json.loads(line) for line in after_lines[before_lines:]]
    assert any(r["case_id"] == cid and r["component"] == "yolo" for r in recent)
    assert any(r["case_id"] == cid and r["component"].startswith("ollama_") for r in recent)
    if resp.json().get("annotated_image_url"):
        (settings.uploads_dir / Path(resp.json()["annotated_image_url"]).name).unlink(missing_ok=True)


def test_parquet_export_and_ui_controls():
    r = client.get("/api/v1/export.parquet?scope=all")
    assert r.status_code == 200
    df = pl.read_parquet(io.BytesIO(r.content))
    assert "case_id" in df.columns and "event_category" in df.columns and len(df) >= 1

    js = client.get("/app.js").text
    assert "analyze-multimodal" in js
    assert "Export Parquet" in js
    assert "Scene Visual Evidence" in js
