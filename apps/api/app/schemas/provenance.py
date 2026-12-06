from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Span(BaseModel):
    """Character offsets into the report text. Computed by code, never by the LLM."""
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str

    @model_validator(mode="after")
    def _ordered(self) -> "Span":
        if self.end <= self.start:
            raise ValueError("span end must be greater than start")
        return self


class Provenance(BaseModel):
    field: str
    doc_id: str
    span: Span | None
    method: Literal["llm", "rule", "human", "yolo"] = "llm"
    model_version: str


class AIObservabilityRecord(BaseModel):
    ts: str
    case_id: str | None = None
    component: str
    model_name: str
    prompt_version: str | None = None
    latency_ms: int = Field(ge=0)
    cost_usd: float = 0.0
    status: Literal["ok", "error", "fallback", "skipped"] = "ok"
    error: str | None = None
