# INCIDEX API (v0.2) — contract for any frontend

Base URL `http://127.0.0.1:8000`. Interactive docs `/docs`, machine-readable spec `/openapi.json` (feed this to a code generator or Google AI Studio).
CORS allows `localhost:3000/5173/5500/8080` by default (`INCIDEX_CORS_ORIGINS`, `*` allowed).

## Auth
- Local demo (default): send `X-Role: analyst|supervisor|admin` and `X-User: <name>`.
- Production-style: set `INCIDEX_API_KEYS="key:role:user,..."`; then send only `X-API-Key: <key>` (role comes from the key; 401 if missing). `GET /health` and the static UI stay public. `GET /api/v1/me` returns the resolved identity.
- Roles: analyst (upload, edit, return, assign, reprocess), supervisor/admin (also approve, digest, notifications, audit.csv).

## Endpoints (prefix `/api/v1`, JSON unless noted)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` (no prefix) | engine status: `effective_backend` llm/rules, Ollama reachability, missing models |
| GET | `/taxonomy` | codes for dropdowns: incident_types, event_categories, factors, severities |
| GET | `/me` | `{user, role}` |
| POST | `/extract` | stateless run, body `{text, source_id?}` → IncidentRecord (nothing stored) |
| POST | `/cases?allow_duplicate=false` | create + process one report, body `{text, source_id?}` → Case. 409 `{message, existing_case_id}` on duplicate |
| POST | `/cases/upload` | multipart `file` (.txt or text-layer .pdf) → Case |
| POST | `/cases/batch` | body `{items:[{text, source_id?}], allow_duplicates?}` → Job (async) |
| POST | `/cases/batch/upload?text_col=text&id_col=` | multipart `.csv` or `.jsonl` → Job |
| GET | `/jobs`, `/jobs/{id}` | Job `{status: queued|running|completed|failed, total, done, skipped, failed, case_ids, errors[]}`; poll every ~1.5 s |
| GET | `/cases` | query: `status, event_category, incident_type, assignee, q, limit(50), offset, sort(created_desc|created_asc|confidence_asc|confidence_desc)` → `{total, limit, offset, items[]}` (items: id, source_id, status, created_at, assignee, event_category, incident_type, confidence, summary, backend, issue_codes[], human_edits) |
| GET | `/cases/{id}` | Case + `audit[]` |
| GET | `/cases/{id}/similar?k=5` | `{reference[] (labelled training cases), local[] (other cases here)}` |
| PATCH | `/cases/{id}` | analyst edit; send only changed keys (see Edit) → Case. 422 on invalid; 409 if approved |
| POST | `/cases/{id}/reprocess?force=false` | re-run pipeline (e.g. after switching model); `force=true` needed when status is UNDER_REVIEW; discards edits |
| POST | `/cases/{id}/assign` | `{email}` → `{case, notification}`; queues/sends an email |
| POST | `/cases/{id}/approve` | supervisor/admin; 409 if blocking issues remain |
| POST | `/cases/{id}/return` | `{reason?}` |
| GET | `/aggregate?scope=approved|all` | counts by incident_type, event_category, severity, factor, month + `by_status` |
| GET | `/export.csv?scope=approved|all` | CSV download (send auth headers via fetch → blob) |
| GET | `/metrics` | cases, by_status, backends, abstention_rate, approved_without_edits_rate, mean_human_field_edits, latency median/p95 |
| POST | `/notifications/digest` | supervisor/admin; `{to?}` |
| GET | `/notifications`, `/audit.csv` | supervisor/admin |

## Shapes
**Case** `{id, source_id, status, text, assignee, created_at, updated_at, record: IncidentRecord, audit?: []}`
**status** `NEEDS_REVIEW | READY_FOR_ANALYST | UNDER_REVIEW | APPROVED | RETURNED`
**IncidentRecord** `{case_id, source_id, status, incident|null, rejected_factors[], issues[], provenance[], backend: "llm"|"rules", model_version, taxonomy_version, latency_ms}`
**Incident** `{summary, event_date|null, location, activity, injury_or_damage:{nature, body_part, severity}, factors:[{code, justification_span:{start,end,quote}, rationale}], incident_type, event_category, confidence, classification_support}`
**issues[]** `{code, field, message}`; codes: `schema_invalid, invalid_date, low_confidence, possible_prompt_injection` (blocking: approval is refused until resolved), `evidence_not_found, factor_rejected, factor_stage_failed, rules_fallback` (informational).
**provenance[]** `{field, doc_id, span:{start,end,quote}|null, method: llm|rule|human, model_version}`. `start/end` are character offsets into `case.text`: use them to highlight evidence.
**Edit (PATCH body)** any of `summary, event_date (YYYY-MM-DD|null), location, activity, nature, body_part, severity, incident_type, event_category, remove_factors:[code], add_factors:[{code, justification (must appear verbatim in text), rationale?}], confirm_classification (clears low_confidence), acknowledge_flags (clears possible_prompt_injection)`. Sending `null` clears a field.

## Flow
upload → `NEEDS_REVIEW` (blocking issue) or `READY_FOR_ANALYST` → analyst edits (→ `UNDER_REVIEW`, revalidated) → supervisor approves (→ `APPROVED`, locked) → aggregate/export.
Errors: `{"detail": string | object}`; 502 means the local model server failed (message tells what to run).
