import json

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import llm_client
from app.services.spans import locate_span

TEXT = ("On 2023-05-14 a roofer at a residential site in Lahore stepped onto an unguarded edge while carrying "
        "shingles and fell 4 metres. He fractured his left wrist. No harness was in use and the supervisor was not on site.")
client = TestClient(app)
SUP = {"X-Role": "supervisor", "X-User": "sup"}


def test_spans():
    s = locate_span("He  broke   his arm.", "broke his arm")
    assert s and s.quote == "broke   his arm"
    assert locate_span("abc", "xyz") is None and locate_span("abc", "") is None


def test_rules_pipeline_extract():
    r = client.post("/api/v1/extract", json={"text": TEXT}).json()
    inc = r["incident"]
    assert r["backend"] == "rules" and inc["event_date"] == "2023-05-14"
    assert inc["event_category"] == "fall" and inc["incident_type"] == "injury"
    assert inc["location"] == "Lahore" and inc["injury_or_damage"]["nature"] == "fracture"
    assert any(f["code"] == "missing_protection" for f in inc["factors"])
    assert all(f["justification_span"]["quote"] in TEXT for f in inc["factors"])


def test_case_flow_edit_approve_audit_export():
    c = client.post("/api/v1/cases", json={"text": TEXT, "source_id": "t1"}, headers={"X-User": "ana"}).json()
    cid = c["id"]
    assert client.post(f"/api/v1/cases/{cid}/approve").status_code == 403           # analyst cannot approve
    bad = client.patch(f"/api/v1/cases/{cid}", json={"add_factors": [{"code": "human_error", "justification": "not in text"}]})
    assert bad.status_code == 422                                                   # span must be verbatim
    fut = client.patch(f"/api/v1/cases/{cid}", json={"event_date": "2999-01-01"})
    assert fut.status_code == 422                                                   # revalidation rejects future date
    ok = client.patch(f"/api/v1/cases/{cid}", json={"location": "Lahore, PK", "confirm_classification": True})
    assert ok.status_code == 200 and ok.json()["status"] == "UNDER_REVIEW"
    assert client.post(f"/api/v1/cases/{cid}/approve", headers=SUP).json()["status"] == "APPROVED"
    assert client.patch(f"/api/v1/cases/{cid}", json={"location": "x"}).status_code == 409   # locked
    audit = client.get(f"/api/v1/cases/{cid}").json()["audit"]
    assert [a["action"] for a in audit] == ["created", "edited", "approved"]
    agg = client.get("/api/v1/aggregate").json()
    assert agg["records"] >= 1 and agg["event_category"]["fall"] >= 1
    assert "incident_type" in client.get("/api/v1/export.csv").text
    from app import db
    with db.connect() as con:
        with pytest.raises(Exception, match="append-only"):
            con.execute("DELETE FROM audit")


def test_llm_pipeline_retry_and_span_rejection(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    calls = {"extract": 0}

    async def fake(messages, schema, model=None):
        sys = messages[0]["content"]
        if "Task: EXTRACT" in sys:
            calls["extract"] += 1
            if calls["extract"] == 1:
                return "{}"   # invalid -> triggers retry
            return json.dumps({"summary": "A roofer fell 4 metres from an unguarded edge and fractured his wrist.",
                               "event_date": {"value": "2023-05-14", "evidence": "2023-05-14"},
                               "location": {"value": "Lahore", "evidence": "in Lahore"},
                               "activity": {"value": None, "evidence": None},
                               "injury_or_damage": {"nature": "fracture", "body_part": "wrist", "severity": "severe",
                                                    "evidence": "He fractured his left wrist."}})
        if "Task: FACTORS" in sys:
            return json.dumps({"factors": [
                {"code": "missing_protection", "justification": "No harness was in use", "rationale": "no fall arrest"},
                {"code": "training_gap", "justification": "he had never been trained", "rationale": "invented"}]})
        return json.dumps({"incident_type": "injury", "event_category": "fall", "confidence": 0.9})

    monkeypatch.setattr(llm_client, "chat_json", fake)
    r = client.post("/api/v1/extract", json={"text": TEXT}).json()
    assert calls["extract"] == 2 and r["backend"] == "llm" and r["status"] == "READY_FOR_ANALYST"
    assert [f["code"] for f in r["incident"]["factors"]] == ["missing_protection"]
    assert [f["code"] for f in r["rejected_factors"]] == ["training_gap"]
    assert any(i["code"] == "factor_rejected" for i in r["issues"])


def test_low_confidence_abstains(monkeypatch):
    from app.services import pipeline
    monkeypatch.setattr(settings, "llm_backend", "ollama")

    async def fake(messages, schema, model=None):
        sys = messages[0]["content"]
        if "Task: EXTRACT" in sys:
            return json.dumps({"summary": "Something happened at the site during the shift today."})
        if "Task: FACTORS" in sys:
            return json.dumps({"factors": []})
        return json.dumps({"incident_type": "other", "event_category": "other", "confidence": 0.2})

    monkeypatch.setattr(llm_client, "chat_json", fake)
    r = client.post("/api/v1/extract", json={"text": "Something happened at the site during the shift today."}).json()
    assert r["status"] == "NEEDS_REVIEW" and any(i["code"] == "low_confidence" for i in r["issues"])


def test_health_and_ui():
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["effective_backend"] == "rules"
    assert "INCIDEX" in client.get("/").text
