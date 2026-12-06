"""Pipeline: extract -> validate -> factors (span-checked) -> retrieval-grounded classification.
The LLM proposes; deterministic code validates, locates spans, thresholds and sets state."""
import time
from datetime import date
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings
from app.schemas.incident import (
    BLOCKING, ClassOut, ExtractionOut, Factor, FactorsOut, Incident, IncidentRecord, InjuryOrDamage,
    ValidationIssue,
)
from app.schemas.provenance import Provenance
from app.services import guard, llm_client, prompts, rules
from app.services.retrieval import get_retriever
from app.services.spans import locate_span
from app.taxonomy import VERSION

T = TypeVar("T", bound=BaseModel)


async def _structured(cls: type[T], messages: list[dict], model: str) -> tuple[T | None, str | None]:
    """Schema-constrained call; one retry with the validation error; then give up."""
    schema = cls.model_json_schema()
    last = None
    for _ in range(2):
        content = await llm_client.chat_json(messages, schema, model)
        try:
            return cls.model_validate_json(content), None
        except ValidationError as e:
            last = e.json(include_url=False)
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": f"Invalid output: {last}\nReturn corrected JSON only."},
            ]
    return None, last


def _assemble(text, source_id, ext: ExtractionOut, fac: FactorsOut, cls_: ClassOut, backend, model_version, support, issues0):
    method = "llm" if backend == "llm" else "rule"
    issues = list(issues0)
    prov: list[Provenance] = []

    def trace(field: str, evidence: str | None):
        span = locate_span(text, evidence)
        prov.append(Provenance(field=field, doc_id=source_id, span=span, method=method, model_version=model_version))
        if evidence and span is None:
            issues.append(ValidationIssue(code="evidence_not_found", field=field,
                                          message="Evidence quote not found verbatim in report"))

    ev_date = None
    if ext.event_date.value:
        try:
            ev_date = date.fromisoformat(ext.event_date.value.strip())
            if ev_date > date.today():
                issues.append(ValidationIssue(code="invalid_date", field="event_date", message="Date is in the future"))
                ev_date = None
        except ValueError:
            issues.append(ValidationIssue(code="invalid_date", field="event_date",
                                          message=f"Not an ISO date: {ext.event_date.value!r}"))
    trace("event_date", ext.event_date.evidence)
    trace("location", ext.location.evidence)
    trace("activity", ext.activity.evidence)
    trace("injury_or_damage", ext.injury_or_damage.evidence)

    accepted, rejected, seen = [], [], set()
    for f in fac.factors:
        code = getattr(f.code, "value", f.code)
        span = locate_span(text, f.justification)
        if span is None:
            rejected.append(f)
        elif code not in seen:
            seen.add(code)
            accepted.append(Factor(code=f.code, justification_span=span, rationale=f.rationale))
            prov.append(Provenance(field=f"factor:{code}", doc_id=source_id, span=span, method=method, model_version=model_version))
    if rejected:
        issues.append(ValidationIssue(code="factor_rejected", field="factors",
                                      message=f"{len(rejected)} factor(s) rejected: justification not found in report"))

    conf = cls_.confidence if support is None else round(0.5 * cls_.confidence + 0.5 * support, 3)
    incident = None
    try:
        inj = ext.injury_or_damage
        incident = Incident(
            summary=ext.summary, event_date=ev_date, location=ext.location.value, activity=ext.activity.value,
            injury_or_damage=InjuryOrDamage(nature=inj.nature, body_part=inj.body_part, severity=inj.severity),
            factors=accepted, incident_type=cls_.incident_type, event_category=cls_.event_category,
            confidence=conf, classification_support=support,
        )
    except ValidationError as e:
        issues.append(ValidationIssue(code="schema_invalid", message=e.json(include_url=False)))
    if incident is not None and incident.confidence < settings.confidence_threshold:
        issues.append(ValidationIssue(code="low_confidence", field="event_category",
                                      message=f"confidence {incident.confidence:.2f} below threshold {settings.confidence_threshold}"))
    blocking = incident is None or any(i.code in BLOCKING for i in issues)
    return IncidentRecord(
        source_id=source_id, status="NEEDS_REVIEW" if blocking else "READY_FOR_ANALYST", incident=incident,
        rejected_factors=rejected, issues=issues, provenance=prov, backend=backend,
        model_version=model_version, taxonomy_version=VERSION,
    )


def _failed(source_id, backend, model_version, code, message):
    return IncidentRecord(source_id=source_id, status="NEEDS_REVIEW", incident=None, backend=backend,
                          issues=[ValidationIssue(code=code, message=message)],
                          model_version=model_version, taxonomy_version=VERSION)


async def process_report(text: str, source_id: str = "adhoc") -> IncidentRecord:
    t0 = time.perf_counter()
    retr = get_retriever()
    use_llm = settings.llm_backend == "ollama" or (settings.llm_backend == "auto" and await llm_client.available())
    issues: list[ValidationIssue] = []
    flags = guard.scan(text)
    if flags:
        issues.append(ValidationIssue(code="possible_prompt_injection", message="Report contains instruction-like text: " + ", ".join(flags)))
    support = None
    if use_llm:
        backend = "llm"
        models = {s: settings.model_for(s) for s in ("extract", "factors", "classify")}
        mv = "+".join(sorted(set(models.values())))
        ext, err = await _structured(ExtractionOut, prompts.extract_messages(text), models["extract"])
        if ext is None:
            rec = _failed(source_id, backend, mv, "schema_invalid", err or "extraction output invalid")
            rec.latency_ms = int((time.perf_counter() - t0) * 1000)
            return rec
        fac, _ = await _structured(FactorsOut, prompts.factors_messages(text, retr.factor_defs(text)), models["factors"])
        if fac is None:
            fac = FactorsOut()
            issues.append(ValidationIssue(code="factor_stage_failed", field="factors", message="Factor output invalid; none recorded"))
        neigh = retr.neighbours(text, k=5)
        cls_, err = await _structured(
            ClassOut, prompts.classify_messages(text, retr.type_defs(), retr.category_defs(), neigh[:3]), models["classify"])
        if cls_ is None:
            rec = _failed(source_id, backend, mv, "schema_invalid", err or "classification output invalid")
            rec.latency_ms = int((time.perf_counter() - t0) * 1000)
            return rec
        if neigh:
            same = sum(1 for n in neigh if n["event_category"] == cls_.event_category.value)
            support = round(same / len(neigh), 3)
    else:
        backend, mv = "rules", "rules-v1"
        ext, fac, cls_ = rules.run(text)
        if settings.llm_backend == "auto":
            issues.append(ValidationIssue(code="rules_fallback", message="Local LLM unreachable; rule-based baseline used"))
    rec = _assemble(text, source_id, ext, fac, cls_, backend, mv, support, issues)
    rec.latency_ms = int((time.perf_counter() - t0) * 1000)
    return rec
