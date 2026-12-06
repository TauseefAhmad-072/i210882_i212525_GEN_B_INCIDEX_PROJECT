"""AI Observability & Provenance Logging (Rubric C6).
Logs every Ollama, embedding, and YOLO call to SQLite + logs/ai_observability.jsonl."""
import json
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from app import db
from app.config import settings
from app.schemas.provenance import AIObservabilityRecord

_FILE_LOCK = threading.Lock()
_OBS_CTX: ContextVar[dict | None] = ContextVar("incidex_obs_ctx", default=None)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def ai_call_context(
    case_id: str | None = None,
    component: str | None = None,
    prompt_version: str | None = None,
):
    """Propagate case_id/stage metadata into client calls without altering their signatures."""
    prev = _OBS_CTX.get()
    merged = dict(prev or {})
    if case_id is not None:
        merged["case_id"] = case_id
    if component is not None:
        merged["component"] = component
    if prompt_version is not None:
        merged["prompt_version"] = prompt_version
    merged["logged"] = False
    token = _OBS_CTX.set(merged)
    try:
        yield merged
    finally:
        _OBS_CTX.reset(token)


def current_context() -> dict:
    return _OBS_CTX.get() or {}


def mark_logged() -> None:
    ctx = _OBS_CTX.get()
    if ctx is not None:
        ctx["logged"] = True


def log_ai_call(
    *,
    component: str,
    model_name: str,
    latency_ms: int,
    status: str = "ok",
    error: str | None = None,
    case_id: str | None = None,
    prompt_version: str | None = None,
    cost_usd: float = 0.0,
) -> dict:
    """Persist an AI observability event to both SQLite and logs/ai_observability.jsonl."""
    ctx = current_context()
    resolved_case_id = case_id if case_id is not None else ctx.get("case_id")
    resolved_prompt_version = prompt_version if prompt_version is not None else ctx.get("prompt_version")
    record = AIObservabilityRecord(
        ts=_now_iso(),
        case_id=resolved_case_id,
        component=component,
        model_name=model_name,
        prompt_version=resolved_prompt_version,
        latency_ms=max(0, int(latency_ms)),
        cost_usd=float(cost_usd),
        status=status,  # type: ignore[arg-type]
        error=error[:500] if error else None,
    )
    payload = record.model_dump()
    db.log_ai_call(
        ts=payload["ts"],
        case_id=payload["case_id"],
        component=payload["component"],
        model_name=payload["model_name"],
        prompt_version=payload["prompt_version"],
        latency_ms=payload["latency_ms"],
        cost_usd=payload["cost_usd"],
        status=payload["status"],
        error=payload["error"],
    )
    log_path = settings.obs_log_path
    with _FILE_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    mark_logged()
    return payload


def list_ai_logs(case_id: str | None = None, component: str | None = None, limit: int = 100) -> list[dict]:
    return db.list_ai_logs(case_id=case_id, component=component, limit=limit)
