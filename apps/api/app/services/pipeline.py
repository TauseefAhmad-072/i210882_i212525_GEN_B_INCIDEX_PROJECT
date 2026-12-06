"""Pipeline: extract -> span/schema guard -> factors (span-checked) -> hybrid RAG classification -> abstain/review.
AI proposes structured JSON with verbatim source spans; ONLY deterministic Python code
validates schemas, checks spans, enforces abstention thresholds, counts, and sets state."""
import time
from typing import TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from app.config import settings
from app.schemas.incident import (
    BLOCKING,
    ClassOut,
    ExtractionOut,
    FactorsOut,
    IncidentRecord,
    ValidationIssue,
    VisionDetection,
)
from app.schemas.provenance import Provenance
from app.services import guard, llm_client, prompts, provenance, review, rules
from app.services.retrieval import get_retriever
from app.taxonomy import VERSION

T = TypeVar("T", bound=BaseModel)


async def _structured(
    cls: type[T],
    messages: list[dict],
    model: str,
    *,
    case_id: str,
    stage: str,
    prompt_version: str,
) -> tuple[T | None, str | None]:
    """Schema-constrained call; one retry with the validation error; then give up."""
    schema = cls.model_json_schema()
    last = None
    for _ in range(2):
        t0 = time.perf_counter()
        with provenance.ai_call_context(case_id=case_id, component=stage, prompt_version=prompt_version) as ctx:
            try:
                content = await llm_client.chat_json(messages, schema, model)
                if not ctx["logged"]:
                    provenance.log_ai_call(
                        component=stage,
                        model_name=model,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        status="ok",
                        error=None,
                        case_id=case_id,
                        prompt_version=prompt_version,
                        cost_usd=0.0,
                    )
            except Exception as e:
                if not ctx["logged"]:
                    provenance.log_ai_call(
                        component=stage,
                        model_name=model,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        status="error",
                        error=str(e),
                        case_id=case_id,
                        prompt_version=prompt_version,
                        cost_usd=0.0,
                    )
                raise
        try:
            return cls.model_validate_json(content), None
        except ValidationError as e:
            last = e.json(include_url=False)
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": f"Invalid output: {last}\nReturn corrected JSON only."},
            ]
    return None, last


def _assemble(
    case_id: str,
    text: str,
    source_id: str,
    ext: ExtractionOut,
    fac: FactorsOut,
    cls_: ClassOut,
    backend: str,
    model_version: str,
    support: float | None,
    issues0: list[ValidationIssue],
    retrieval_res: dict,
    visual_evidence: list[VisionDetection],
    annotated_image_url: str | None,
    domain: str | None,
) -> IncidentRecord:
    method = "llm" if backend == "llm" else "rule"
    issues = list(issues0)

    # 1. Deterministic Span & Schema Guard on all extracted fields
    cleaned_fields, field_prov, field_issues = guard.verify_extracted_fields(
        text, source_id, ext, method, model_version
    )
    issues.extend(field_issues)

    # 2. Deterministic Span Guard on all causal factors (reject any lacking verbatim span)
    accepted, rejected, factor_prov, factor_issues = guard.verify_factors(
        text, source_id, fac, method, model_version
    )
    issues.extend(factor_issues)

    prov: list[Provenance] = field_prov + factor_prov
    for vd in visual_evidence:
        prov.append(
            Provenance(
                field=f"visual:{vd.domain}:{vd.class_name}",
                doc_id=annotated_image_url or source_id,
                span=None,
                method="yolo",
                model_version=f"yolo11-{vd.domain}",
            )
        )

    # 3. Deterministic confidence & Pydantic schema validation
    conf = cls_.confidence if support is None else round(0.5 * cls_.confidence + 0.5 * support, 3)
    incident, schema_issues = guard.validate_incident_schema(cleaned_fields, accepted, cls_, conf, support)
    issues.extend(schema_issues)

    # 4. Deterministic abstention gates (confidence + hybrid retrieval similarity)
    abstain = False
    if incident is not None and incident.confidence < settings.confidence_threshold:
        abstain = True
        issues.append(
            ValidationIssue(
                code="low_confidence",
                field="event_category",
                message=f"confidence {incident.confidence:.2f} below threshold {settings.confidence_threshold}",
            )
        )

    blocking = incident is None or any(i.code in BLOCKING for i in issues)
    rec = IncidentRecord(
        case_id=case_id,
        source_id=source_id,
        status="NEEDS_REVIEW" if blocking else "READY_FOR_ANALYST",
        decision="ABSTAIN" if abstain else "PROCEED",
        incident=incident,
        rejected_factors=rejected,
        issues=issues,
        provenance=prov,
        visual_evidence=visual_evidence,
        annotated_image_url=annotated_image_url,
        domain=domain,
        retrieval_top_similarity=retrieval_res.get("top_similarity"),
        retrieval_top_rrf=retrieval_res.get("top_rrf"),
        backend=backend,  # type: ignore[arg-type]
        model_version=model_version,
        taxonomy_version=VERSION,
    )

    if retrieval_res.get("decision") == "ABSTAIN":
        rec = review.route_to_human_review(
            rec,
            retrieval_res.get("abstention_reason") or "Top retrieval similarity below threshold",
            code="low_retrieval_similarity",
            field="event_category",
            abstain=True,
        )
    return rec


def _failed(
    case_id: str,
    source_id: str,
    backend: str,
    model_version: str,
    code: str,
    message: str,
    *,
    visual_evidence: list[VisionDetection] | None = None,
    annotated_image_url: str | None = None,
    domain: str | None = None,
) -> IncidentRecord:
    return IncidentRecord(
        case_id=case_id,
        source_id=source_id,
        status="NEEDS_REVIEW",
        decision="ABSTAIN",
        incident=None,
        issues=[ValidationIssue(code=code, message=message)],
        visual_evidence=visual_evidence or [],
        annotated_image_url=annotated_image_url,
        domain=domain,
        backend=backend,  # type: ignore[arg-type]
        model_version=model_version,
        taxonomy_version=VERSION,
    )


async def process_report(
    text: str,
    source_id: str = "adhoc",
    *,
    case_id: str | None = None,
    visual_detections: list[dict] | None = None,
    annotated_image_url: str | None = None,
    domain: str | None = None,
) -> IncidentRecord:
    t0 = time.perf_counter()
    cid = case_id or str(uuid4())
    retr = get_retriever()
    vis_models = [VisionDetection.model_validate(d) for d in (visual_detections or [])]
    vis_dicts = [v.model_dump() for v in vis_models]

    use_llm = settings.llm_backend == "ollama" or (settings.llm_backend == "auto" and await llm_client.available())
    issues: list[ValidationIssue] = []
    flags = guard.scan(text)
    if flags:
        issues.append(
            ValidationIssue(
                code="possible_prompt_injection",
                message="Report contains instruction-like text: " + ", ".join(flags),
            )
        )

    retrieval_res = retr.retrieve(text, k=5, case_id=cid)
    safety_hits = [h for h in retrieval_res.get("results", []) if h.get("source") == "safety_doc"]
    support = None

    if use_llm:
        backend = "llm"
        models = {s: settings.model_for(s) for s in ("extract", "factors", "classify")}
        mv = "+".join(sorted(set(models.values())))
        ext, err = await _structured(
            ExtractionOut,
            prompts.extract_messages(text, visual_evidence=vis_dicts),
            models["extract"],
            case_id=cid,
            stage="ollama_extract",
            prompt_version="extract-v1",
        )
        if ext is None:
            rec = _failed(
                cid, source_id, backend, mv, "schema_invalid", err or "extraction output invalid",
                visual_evidence=vis_models, annotated_image_url=annotated_image_url, domain=domain,
            )
            rec.latency_ms = int((time.perf_counter() - t0) * 1000)
            return rec
        fac, _ = await _structured(
            FactorsOut,
            prompts.factors_messages(text, retr.factor_defs(text, case_id=cid), visual_evidence=vis_dicts),
            models["factors"],
            case_id=cid,
            stage="ollama_factors",
            prompt_version="factors-v1",
        )
        if fac is None:
            fac = FactorsOut()
            issues.append(
                ValidationIssue(
                    code="factor_stage_failed", field="factors", message="Factor output invalid; none recorded"
                )
            )
        neigh = retr.neighbours(text, k=5, case_id=cid)
        cls_, err = await _structured(
            ClassOut,
            prompts.classify_messages(
                text, retr.type_defs(), retr.category_defs(), neigh[:3],
                visual_evidence=vis_dicts, safety_docs=safety_hits,
            ),
            models["classify"],
            case_id=cid,
            stage="ollama_classify",
            prompt_version="classify-v1",
        )
        if cls_ is None:
            rec = _failed(
                cid, source_id, backend, mv, "schema_invalid", err or "classification output invalid",
                visual_evidence=vis_models, annotated_image_url=annotated_image_url, domain=domain,
            )
            rec.latency_ms = int((time.perf_counter() - t0) * 1000)
            return rec
        if neigh:
            same = sum(1 for n in neigh if n["event_category"] == cls_.event_category.value)
            support = round(same / len(neigh), 3)
    else:
        backend, mv = "rules", "rules-v1"
        ext, fac, cls_ = rules.run(text)
        if settings.llm_backend == "auto":
            issues.append(
                ValidationIssue(
                    code="rules_fallback", message="Local LLM unreachable; rule-based baseline used"
                )
            )

    rec = _assemble(
        cid, text, source_id, ext, fac, cls_, backend, mv, support, issues,
        retrieval_res, vis_models, annotated_image_url, domain,
    )
    rec.latency_ms = int((time.perf_counter() - t0) * 1000)
    return rec
