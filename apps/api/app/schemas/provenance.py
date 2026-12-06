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
    method: Literal["llm", "rule", "human"] = "llm"
    model_version: str
