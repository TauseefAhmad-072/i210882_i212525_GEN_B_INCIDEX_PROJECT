import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import db
from app.api.routes import admin, batch, cases
from app.config import settings
from app.services import llm_client
from app.taxonomy import VERSION


mimetypes.add_type("text/javascript", ".js")  # Windows registries sometimes map .js to text/plain
mimetypes.add_type("text/css", ".css")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="INCIDEX API", version="0.2.0", lifespan=lifespan)
_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["Content-Disposition"], allow_credentials="*" not in _origins)
# batch before cases so /cases/batch is never captured by /cases/{cid}
for r in (batch.router, cases.router, cases.multimodal_router, admin.router):
    app.include_router(r)


@app.get("/health")
async def health():
    models = await llm_client.list_models()
    wanted = {settings.model_for(s) for s in ("extract", "factors", "classify")}
    return {
        "status": "ok", "llm_backend": settings.llm_backend, "taxonomy": VERSION,
        "ollama_reachable": models is not None, "ollama_models": models or [],
        "models_missing": sorted(m for m in wanted if models is not None and not any(x == m or x.startswith(m + ":") or x == m + ":latest" for x in models)),
        "effective_backend": "llm" if (settings.llm_backend == "ollama" or (settings.llm_backend == "auto" and models is not None)) else "rules",
    }


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
