from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INCIDEX_", env_file=str(ROOT / ".env"), extra="ignore")

    data_dir: Path = ROOT / "data"
    log_dir: Path = ROOT / "logs"
    llm_backend: Literal["auto", "ollama", "rules"] = "auto"  # auto: Ollama if reachable, else rules
    ollama_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b-instruct"      # set to incidex-3b after fine-tuning
    model_extract: str | None = None         # per-stage overrides
    model_factors: str | None = None
    model_classify: str | None = None
    llm_timeout_s: float = 180.0
    max_report_chars: int = 20_000
    confidence_threshold: float = 0.6
    retrieval_similarity_threshold: float = 0.54
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    yolo_confidence_threshold: float = 0.25
    models_dir: Path = ROOT / "ml" / "models"
    max_batch: int = 500
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,http://localhost:5500,http://localhost:8080"  # "*" allows all
    api_keys: str = ""            # "key1:analyst:ana,key2:supervisor:sam"; empty = demo header roles
    public_url: str = "http://localhost:8000"
    smtp_host: str = ""           # empty = emails are queued in the outbox but not sent
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "incidex@localhost"
    smtp_tls: bool = True
    notify_to: str = ""           # default digest recipient

    def model_for(self, stage: str) -> str:
        return getattr(self, f"model_{stage}") or self.model

    @property
    def db_path(self) -> Path:
        return self.data_dir / "incidex.db"

    @property
    def case_index(self) -> Path:
        return self.data_dir / "processed" / "train_index.jsonl"

    @property
    def obs_log_path(self) -> Path:
        return self.log_dir / "ai_observability.jsonl"

    @property
    def uploads_dir(self) -> Path:
        return Path(__file__).resolve().parent / "static" / "uploads"


settings = Settings()
