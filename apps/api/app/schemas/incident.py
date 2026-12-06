from datetime import date
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from app.schemas.provenance import Provenance, Span
from app.taxonomy import EventCategory, FactorCode, IncidentType, Severity

CaseStatus = Literal["NEEDS_REVIEW", "READY_FOR_ANALYST", "UNDER_REVIEW", "APPROVED", "RETURNED"]
BLOCKING = {
    "schema_invalid",
    "invalid_date",
    "low_confidence",
    "low_retrieval_similarity",
    "possible_prompt_injection",
}


# ---------- What the LLM returns (evidence = verbatim quote; code finds offsets) ----------
class RawValue(BaseModel):
    value: str | None = None
    evidence: str | None = None


class RawInjury(BaseModel):
    nature: str | None = None
    body_part: str | None = None
    severity: Severity | None = None  # type: ignore[valid-type]
    evidence: str | None = None


class ExtractionOut(BaseModel):
    summary: str = Field(min_length=20, max_length=400)
    event_date: RawValue = RawValue()   # value: ISO YYYY-MM-DD or null
    location: RawValue = RawValue()
    activity: RawValue = RawValue()
    injury_or_damage: RawInjury = RawInjury()


class RawFactor(BaseModel):
    code: FactorCode  # type: ignore[valid-type]
    justification: str = Field(min_length=3)
    rationale: str = ""


class FactorsOut(BaseModel):
    factors: list[RawFactor] = Field(default_factory=list)


class ClassOut(BaseModel):
    incident_type: IncidentType  # type: ignore[valid-type]
    event_category: EventCategory  # type: ignore[valid-type]
    confidence: float = Field(ge=0.0, le=1.0)


# ---------- Validated, provenance-backed record ----------
class InjuryOrDamage(BaseModel):
    nature: str | None = None
    body_part: str | None = None
    severity: Severity | None = None  # type: ignore[valid-type]


class Factor(BaseModel):
    code: FactorCode  # type: ignore[valid-type]
    justification_span: Span
    rationale: str = ""


class Incident(BaseModel):
    summary: str = Field(min_length=20, max_length=400)
    event_date: date | None = None
    location: str | None = None
    activity: str | None = None
    injury_or_damage: InjuryOrDamage = InjuryOrDamage()
    factors: list[Factor] = Field(default_factory=list)
    incident_type: IncidentType  # type: ignore[valid-type]
    event_category: EventCategory  # type: ignore[valid-type]
    confidence: float = Field(ge=0.0, le=1.0)
    classification_support: float | None = None

    @field_validator("event_date")
    @classmethod
    def _not_future(cls, v: date | None) -> date | None:
        if v is not None and v > date.today():
            raise ValueError("event_date cannot be in the future")
        return v


class VisionDetection(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    domain: Literal["industrial", "traffic"]
    bbox: list[float] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    code: str
    field: str | None = None
    message: str


class IncidentRecord(BaseModel):
    case_id: str = Field(default_factory=lambda: str(uuid4()))
    source_id: str
    status: CaseStatus
    decision: Literal["PROCEED", "ABSTAIN"] = "PROCEED"
    incident: Incident | None
    rejected_factors: list[RawFactor] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    visual_evidence: list[VisionDetection] = Field(default_factory=list)
    annotated_image_url: str | None = None
    domain: str | None = None
    retrieval_top_similarity: float | None = None
    retrieval_top_rrf: float | None = None
    backend: Literal["llm", "rules"] = "llm"
    model_version: str
    taxonomy_version: str
    latency_ms: int = 0
