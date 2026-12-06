"""Deterministic security, span, and schema guards.
1. Prompt-injection heuristics (`scan`) flag suspicious text for human review.
2. Span & schema guard verifies every extracted field and inferred causal factor has a
   verbatim substring span in the source text; unverified fields are cleared and
   unverified factors are rejected."""
import re
from datetime import date

from pydantic import ValidationError

from app.schemas.incident import (
    ClassOut,
    ExtractionOut,
    Factor,
    FactorsOut,
    Incident,
    InjuryOrDamage,
    RawFactor,
    ValidationIssue,
)
from app.schemas.provenance import Provenance
from app.services.spans import locate_span, verify_span

PATTERNS = {
    "ignore_instructions": r"\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all)\b[^.\n]{0,30}\b(instructions?|rules|prompts?)\b",
    "role_override": r"\byou are now\b|\bnew instructions?\s*:|\bsystem prompt\b|\bdeveloper message\b",
    "template_tokens": r"<\|im_(start|end)\|>|\[/?INST\]|</?(report|system)>",
    "output_hijack": r"\b(output|respond|reply|answer)\b[^.\n]{0,25}\b(only|exactly)\b[^.\n]{0,25}\b(json|yes|no|approved)\b",
    "approval_pressure": r"\b(mark|set|classify)\b[^.\n]{0,30}\b(as|to)\b[^.\n]{0,20}\b(approved|resolved|no factors|other)\b.{0,20}\b(regardless|always|must)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}


def scan(text: str) -> list[str]:
    return [k for k, rx in _COMPILED.items() if rx.search(text)]


def verify_extracted_fields(
    text: str,
    source_id: str,
    ext: ExtractionOut,
    method: str,
    model_version: str,
) -> tuple[dict, list[Provenance], list[ValidationIssue]]:
    """Verify every non-null extracted field has a verbatim substring span in `text`.
    Unverified extracted fields are deterministically rejected/cleared."""
    prov: list[Provenance] = []
    issues: list[ValidationIssue] = []

    def check_field(field: str, has_value: bool, evidence: str | None) -> bool:
        span = locate_span(text, evidence)
        verified = verify_span(text, span)
        prov.append(
            Provenance(
                field=field,
                doc_id=source_id,
                span=span if verified else None,
                method=method,  # type: ignore[arg-type]
                model_version=model_version,
            )
        )
        if (evidence and not verified) or (has_value and not verified):
            issues.append(
                ValidationIssue(
                    code="evidence_not_found",
                    field=field,
                    message=f"Extracted field '{field}' lacks a verbatim evidence span in source text",
                )
            )
            return False
        return verified

    ev_date: date | None = None
    raw_date = ext.event_date.value.strip() if ext.event_date.value else None
    if raw_date:
        try:
            parsed = date.fromisoformat(raw_date)
            if parsed > date.today():
                issues.append(ValidationIssue(code="invalid_date", field="event_date", message="Date is in the future"))
            else:
                ev_date = parsed
        except ValueError:
            issues.append(
                ValidationIssue(code="invalid_date", field="event_date", message=f"Not an ISO date: {ext.event_date.value!r}")
            )
    if not check_field("event_date", ev_date is not None, ext.event_date.evidence):
        ev_date = None

    loc_val = ext.location.value if check_field("location", bool(ext.location.value), ext.location.evidence) else None
    act_val = ext.activity.value if check_field("activity", bool(ext.activity.value), ext.activity.evidence) else None

    inj = ext.injury_or_damage
    has_inj = any(v is not None for v in (inj.nature, inj.body_part, inj.severity))
    if check_field("injury_or_damage", has_inj, inj.evidence):
        inj_out = InjuryOrDamage(nature=inj.nature, body_part=inj.body_part, severity=inj.severity)
    else:
        inj_out = InjuryOrDamage()

    cleaned = {
        "summary": ext.summary,
        "event_date": ev_date,
        "location": loc_val,
        "activity": act_val,
        "injury_or_damage": inj_out,
    }
    return cleaned, prov, issues


def verify_factors(
    text: str,
    source_id: str,
    fac: FactorsOut,
    method: str,
    model_version: str,
) -> tuple[list[Factor], list[RawFactor], list[Provenance], list[ValidationIssue]]:
    """Verify every proposed causal factor has a verbatim substring span in `text`.
    Reject any factor lacking a verified span."""
    accepted: list[Factor] = []
    rejected: list[RawFactor] = []
    prov: list[Provenance] = []
    issues: list[ValidationIssue] = []
    seen: set[str] = set()

    for f in fac.factors:
        code = getattr(f.code, "value", f.code)
        span = locate_span(text, f.justification)
        if not verify_span(text, span):
            rejected.append(f)
        elif code not in seen:
            seen.add(code)
            assert span is not None
            accepted.append(Factor(code=f.code, justification_span=span, rationale=f.rationale))
            prov.append(
                Provenance(
                    field=f"factor:{code}",
                    doc_id=source_id,
                    span=span,
                    method=method,  # type: ignore[arg-type]
                    model_version=model_version,
                )
            )
    if rejected:
        issues.append(
            ValidationIssue(
                code="factor_rejected",
                field="factors",
                message=f"{len(rejected)} factor(s) rejected: justification not found verbatim in report",
            )
        )
    return accepted, rejected, prov, issues


def validate_incident_schema(
    cleaned_fields: dict,
    accepted_factors: list[Factor],
    cls_: ClassOut,
    confidence: float,
    support: float | None,
) -> tuple[Incident | None, list[ValidationIssue]]:
    """Validate the assembled Incident against the strict Pydantic schema."""
    try:
        inc = Incident(
            summary=cleaned_fields["summary"],
            event_date=cleaned_fields["event_date"],
            location=cleaned_fields["location"],
            activity=cleaned_fields["activity"],
            injury_or_damage=cleaned_fields["injury_or_damage"],
            factors=accepted_factors,
            incident_type=cls_.incident_type,
            event_category=cls_.event_category,
            confidence=confidence,
            classification_support=support,
        )
        return inc, []
    except ValidationError as e:
        return None, [ValidationIssue(code="schema_invalid", message=e.json(include_url=False))]
