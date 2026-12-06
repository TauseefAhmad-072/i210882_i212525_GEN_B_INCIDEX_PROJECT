import time

import httpx

from app.config import settings
from app.services import provenance


async def chat_json(messages: list[dict], schema: dict, model: str | None = None) -> str:
    """Call a local Ollama model with JSON-schema-constrained output and log observability."""
    used_model = model or settings.model
    ctx = provenance.current_context()
    component = ctx.get("component") or "ollama"
    prompt_version = ctx.get("prompt_version") or "v1"
    case_id = ctx.get("case_id")
    payload = {
        "model": used_model,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
            r = await client.post(f"{settings.ollama_url}/api/chat", json=payload)
            r.raise_for_status()
            out = r.json()["message"]["content"]
        provenance.log_ai_call(
            component=component,
            model_name=used_model,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            status="ok",
            error=None,
            case_id=case_id,
            prompt_version=prompt_version,
            cost_usd=0.0,
        )
        return out
    except Exception as e:
        provenance.log_ai_call(
            component=component,
            model_name=used_model,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            status="error",
            error=str(e),
            case_id=case_id,
            prompt_version=prompt_version,
            cost_usd=0.0,
        )
        raise
    finally:
        pass


async def list_models() -> list[str] | None:
    """Model tags installed in Ollama, or None when Ollama is unreachable."""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{settings.ollama_url}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
    except httpx.HTTPError:
        return None


async def available() -> bool:
    return (await list_models()) is not None
