from datetime import date

from pydantic import BaseModel, ValidationError

from app.schemas.incident import Incident, IncidentRecord, ValidationIssue
from app.schemas.provenance import Provenance
from app.services.spans import locate_span
from app.taxonomy import EventCategory, FactorCode, IncidentType, Severity


class EditError(ValueError):
    pass


class AddFactor(BaseModel):
    code: FactorCode  # type: ignore[valid-type]
    justification: str
    rationale: str = "added by analyst"


class Edit(BaseModel):
    summary: str | None = None
    event_date: date | None = None
    location: str | None = None
    activity: str | None = None
    nature: str | None = None
    body_part: str | None = None
    severity: Severity | None = None  # type: ignore[valid-type]
    incident_type: IncidentType | None = None  # type: ignore[valid-type]
    event_category: EventCategory | None = None  # type: ignore[valid-type]
    remove_factors: list[FactorCode] = []  # type: ignore[valid-type]
    add_factors: list[AddFactor] = []
    confirm_classification: bool = False
    acknowledge_flags: bool = False   # clears possible_prompt_injection after a human has read the report


def route_to_human_review(
    record: IncidentRecord,
    reason: str,
    code: str = "low_retrieval_similarity",
    field: str = "event_category",
    abstain: bool = True,
) -> IncidentRecord:
    """Deterministically route a case to human review and record the abstention/blocking reason."""
    issues = list(record.issues)
    if not any(i.code == code and i.field == field for i in issues):
        issues.append(ValidationIssue(code=code, field=field, message=reason))
    return record.model_copy(
        update={
            "status": "NEEDS_REVIEW",
            "decision": "ABSTAIN" if abstain else record.decision,
            "issues": issues,
        }
    )


def apply_edit(record: IncidentRecord, text: str, edit: Edit, actor: str) -> tuple[IncidentRecord, dict]:
    """Apply an analyst edit, revalidate with the same schema, keep provenance, return (record, diff)."""
    if record.incident is None:
        raise EditError("This case has no extracted incident to edit; resubmit the report.")
    old = record.incident.model_dump(mode="json")
    data = record.incident.model_dump()
    fs = edit.model_fields_set
    touched: list[str] = []
    for k in ("summary", "event_date", "location", "activity", "incident_type", "event_category"):
        if k in fs:
            data[k] = getattr(edit, k)
            touched.append(k)
    for k in ("nature", "body_part", "severity"):
        if k in fs:
            data["injury_or_damage"][k] = getattr(edit, k)
            touched.append(k)
    if edit.remove_factors:
        drop = {getattr(c, "value", c) for c in edit.remove_factors}
        data["factors"] = [f for f in data["factors"] if getattr(f["code"], "value", f["code"]) not in drop]
        touched.append("factors")
    for af in edit.add_factors:
        span = locate_span(text, af.justification)
        if span is None:
            raise EditError("Added factor justification must appear verbatim in the report text.")
        data["factors"].append({"code": af.code, "justification_span": span.model_dump(), "rationale": af.rationale})
        touched.append("factors")
    try:
        inc = Incident.model_validate(data)
    except ValidationError as e:
        raise EditError(e.errors(include_url=False)[0]["msg"]) from e

    tset = set(touched)
    inj_touched = bool(tset & {"nature", "body_part", "severity"})

    def keep(i):
        if i.code == "possible_prompt_injection" and edit.acknowledge_flags:
            return False
        if i.code == "invalid_date" and "event_date" in tset:
            return False
        if i.code in {"low_confidence", "low_retrieval_similarity"} and (
            edit.confirm_classification or tset & {"incident_type", "event_category"}
        ):
            return False
        if i.code == "evidence_not_found" and (i.field in tset or (i.field == "injury_or_damage" and inj_touched)):
            return False
        return True

    prov = list(record.provenance) + [
        Provenance(field=k, doc_id=record.source_id, span=None, method="human", model_version=actor) for k in touched
    ]
    kept_issues = [i for i in record.issues if keep(i)]
    still_abstained = any(i.code in {"low_confidence", "low_retrieval_similarity"} for i in kept_issues)
    new = record.model_copy(update={
        "incident": inc,
        "issues": kept_issues,
        "provenance": prov,
        "decision": "ABSTAIN" if still_abstained else "PROCEED",
        "status": "UNDER_REVIEW",
    })
    newd = inc.model_dump(mode="json")
    diff = {k: [old.get(k), newd[k]] for k in newd if old.get(k) != newd[k]}
    return new, diff
