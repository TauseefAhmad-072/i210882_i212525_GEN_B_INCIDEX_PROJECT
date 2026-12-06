import httpx

from app.config import settings


async def chat_json(messages: list[dict], schema: dict, model: str | None = None) -> str:
    """Call a local Ollama model with JSON-schema-constrained output."""
    payload = {
        "model": model or settings.model,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as client:
        r = await client.post(f"{settings.ollama_url}/api/chat", json=payload)
        r.raise_for_status()
        return r.json()["message"]["content"]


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
