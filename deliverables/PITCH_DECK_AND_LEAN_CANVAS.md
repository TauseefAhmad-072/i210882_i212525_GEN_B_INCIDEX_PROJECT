# INCIDEX Investor Pitch Deck & Lean Canvas (AI-4009 Rubric F4)

**Company / Product:** INCIDEX — Structured, Provenance-Backed Incident Report Intelligence  
**Founders:** Tauseef Ahmad (`21i-0882`) & Shehbaz Karim (`21i-2525`) | **Advisor:** Dr. Akhtar Jamil  
**Format:** 9-Slide Seed Pitch Deck (5-Minute Delivery) + Lean Canvas Appendix

---

## Part 1: 9-Slide Seed-Funding Pitch Deck (5 Minutes Total)

---

### Slide 1: Title & Problem (~30 sec)
**Headline:** *Unstructured Safety Reports Are Slow, Unauditable, and Dangerous to Automate Blindly*

- **The Pain:** Construction, manufacturing, logistics, and aviation EHS teams receive thousands of messy free-text reports and site photos every month.
- **Why Status Quo Fails:**
  - **Manual triage** takes 15–30 minutes per report and yields inconsistent hazard coding across sites.
  - **Generic Cloud LLMs** hallucinate causal factors, drop character-level evidence, leak sensitive employee injury logs to external APIs, and fall victim to indirect prompt injection.
- **Visual Hook:** Side-by-side comparison of a raw shorthand incident note (`"EMP SLIPD ON WET FLR... NO GUARDRAIL INSTLD"`) vs. an ungrounded cloud summary vs. a provenance-backed INCIDEX record.

> **Speaker Notes:** *"Every industrial injury or near-miss starts as messy text. Manual coding doesn't scale, and sending private worker injury reports to a generic cloud LLM creates hallucinated root causes and compliance liability."*

---

### Slide 2: Solution — INCIDEX (~35 sec)
**Headline:** *AI Proposes, Deterministic Code Decides*

- **100% Local, Open-Weight Intelligence:** Runs on a single local GPU (`qwen2.5:3b-instruct` + `BAAI/bge-small-en-v1.5` + `YOLOv11s`) at **$0.00 marginal API cost**.
- **Three Non-Negotiable Guarantees:**
  1. **Verbatim Span Guard:** Every extracted field and causal factor must match an exact character offset in the narrative—otherwise deterministic code strips it (`37.50%` of ungrounded LLM factors intercepted in Stage D).
  2. **Hybrid RAG + Calibrated Abstention:** Fuses BM25 + BGE-small via RRF (`k=60`); abstains **100.0%** on out-of-scope text (at threshold `0.65`) with **0.0%** real false abstention.
  3. **Immutable Human-in-the-Loop Audit:** Trigger-enforced append-only SQLite audit log + supervisor sign-off lock.

> **Speaker Notes:** *"Our core moat is architectural discipline: the 3B model proposes JSON, and deterministic Python verifies every substring offset, blocks prompt injections, and enforces abstention."*

---

### Slide 3: Live Demo Flow (~45 sec)
**Headline:** *From Raw Narrative + Scene Photo to Locked Compliance Record in Under 6 Seconds*

1. **Intake (`#/new`):** Submit narrative + optional scene photo (`POST /api/cases/analyze-multimodal`). YOLOv11s flags hazards (e.g., `No Helmet`, `Fire`, `Severe Damage`) in `4.1–6.5 ms`.
2. **AI + Guard Execution (`4.68 s` median):** Hybrid RRF retrieves top-3 historical precedents & safety docs; `qwen2.5:3b-instruct` extracts fields, causal factors, and category; Span Guard highlights verified quotes and strips ungrounded proposals.
3. **Safety Gates (`NEEDS_REVIEW`):** Prompt injections (`possible_prompt_injection`) and low-similarity/OOS inputs (`ABSTAIN`) are locked from approval (`HTTP 409`) until an analyst inspects and acknowledges them.
4. **Approve & Export (`#/dashboard`):** Supervisor locks `APPROVED` record; live charts and CSV/Parquet exports update deterministically.

> **Speaker Notes:** *"In our live demo, you see clickable character highlights on the left, stripped hallucinated factors flagged transparently, and instant approval blocking if an attacker hides instructions inside a report."*

---

### Slide 4: Market Opportunity (~30 sec)
**Headline:** *A \$3.8B+ Global EHS Software Market Ready for Private, Auditable AI*

- **Target Industries:** Construction (`OSHA` / `ConstructCIE`), Manufacturing & Warehousing, Fleet/Logistics, and Aviation Maintenance/Operations (`ASRS`).
- **TAM (Global EHS & Incident Management Software):** ~\$3.8B+ growing with mandatory ISO 45001, OSHA electronic recordkeeping, and enterprise safety compliance.
- **SAM (Mid-to-Large Industrial & Logistics Operators Requiring On-Prem / Private AI):** ~\$950M across North America, Europe, and MENA/South Asia industrial corridors.
- **SOM (Initial 24-Month Wedge — Construction Contractors, Port/Warehouse Fleets & Regional Aviation MROs):** ~\$12M initial addressable ARR (`200` enterprise deployments at `\$60k` ACV or `1,000` mid-market sites at `\$12k` ACV).

> **Speaker Notes:** *"Safety directors want LLM speed, but legal and compliance teams forbid uploading worker injury logs to external clouds. On-premise, verifiable AI unlocks the conservative industrial market."*

---

### Slide 5: Business Model (~30 sec)
**Headline:** *High-Margin On-Premises & Private-Cloud Licensing*

| Tier | Target Customer | Pricing Model | Included Capabilities |
|---|---|---|---|
| **Team / Site** | Single plant, warehouse, or construction site | **\$499 / month** (flat site license) | Local Docker stack, unlimited reports, built-in SPA, CSV/Parquet export, email outbox. |
| **Enterprise On-Prem** | Multi-site contractors, logistics fleets, aviation MROs | **\$2,500–\$5,000 / month** per org | Custom YAML safety taxonomy, QLoRA domain adapter (`incidex-3b`), API-key RBAC, dual YOLOv11s scene packs, SLA support. |
| **Compliance Add-On** | Regulated enterprises | **\$10k setup + \$1k / mo** | Historical corpus ingestion into Hybrid RRF index, custom ERP/SIEM webhook integration. |

> **Speaker Notes:** *"Because inference runs locally on the customer's GPU, we don't bleed margin to OpenAI or Anthropic tokens—delivering >85% gross software margins."*

---

### Slide 6: Running Costs & Unit Economics (~30 sec)
**Headline:** *\$0.00 Marginal API Cost vs. Cloud LLM Lock-In*

- **Measured Marginal Cost per Report:** **\$0.00** (verified across all 120 held-out cases in `metrics.json`).
- **Hardware Footprint:** Single consumer/workstation GPU with 6–12 GB VRAM (benchmarked on **NVIDIA RTX 3060**) serves ~10–12 reports/minute sequentially (`4.68 s` p50, `5.53 s` p95) plus `4.1–6.5 ms` per scene image.
- **Cost Advantage at 100,000 Reports / Month:**
  - **Cloud API Alternative:** Multi-stage extraction + RAG + vision calls with frontier APIs cost hundreds to thousands of dollars monthly plus unpredictable egress/compliance overhead.
  - **INCIDEX Local Stack:** One fixed on-prem workstation (~$\$1,200$ one-time CapEx) or single GPU VM (~$\$150\text{--}\$250/\text{mo}$) handles the entire workload with zero per-token fees.

> **Speaker Notes:** *"Every INCIDEX request costs zero cents in API fees and runs under 5.6 seconds at the 95th percentile on a single RTX 3060."*

---

### Slide 7: Competition & Defensible Moat (~30 sec)
**Headline:** *Why Generic Copilots and Legacy EHS Forms Cannot Match INCIDEX*

| Capability | Legacy EHS Portals | Generic Cloud LLMs | **INCIDEX** |
|---|---|---|---|
| **Zero Data Egress / \$0 API Cost** | Yes | No | **Yes (100% Local Open Weights)** |
| **Automated Narrative + Photo Triage** | No (manual forms) | Partial (ungrounded) | **Yes (3B LLM + Hybrid RRF + YOLOv11s)** |
| **Character-Span Provenance Guard** | N/A | No (hallucinates) | **Yes (`82.96%` span-verified; `37.5%` hallucinations stripped)** |
| **Calibrated Out-of-Scope Abstention** | N/A | Poor (guesses) | **Yes (`100%` OOS block at $\tau=0.65$, `0%` false abstain)** |
| **Prompt-Injection Lock & Audit Triggers** | N/A | Vulnerable | **Yes (`100%` PI blocked + SQLite append-only audit)** |

> **Speaker Notes:** *"Legacy tools force humans to fill 20 dropdowns. Generic chatbots invent root causes. INCIDEX is the only local multimodal platform with mathematical span verification and trigger-enforced auditability."*

---

### Slide 8: Team & Traction (~30 sec)
**Headline:** *Built, Benchmarked, and Verified End-to-End*

- **Founders:**
  - **Tauseef Ahmad (21i-0882):** Backend Architecture, Hybrid RAG, Guardrails & Evaluation Engineering.
  - **Shehbaz Karim (21i-2525):** Multimodal Vision (YOLOv11s), Dataset Pipelines & Frontend/Deployment Integration.
- **Faculty Advisor:** **Dr. Akhtar Jamil** (FAST-NUCES Islamabad).
- **Verified Engineering Traction:**
  - **30 / 30 (`100%`)** automated backend `pytest` suite passing (`21.11 s`).
  - **75.00% category accuracy** (`0.7575` macro-F1), **100.00% schema validity**, **100.0% prompt-injection blocking** on 120 held-out multi-domain cases (ConstructCIE, OSHA, ASRS, Adversarial).
  - **Dual YOLOv11s detectors** live (`0.6538` Industrial mAP@50, `0.6780` Traffic mAP@50) + single-command Docker & Cloudflare HTTPS deployment.

> **Speaker Notes:** *"This is not a slideware concept—all 30 backend tests pass, our 120-case multi-source benchmark is complete, and our Docker plus YOLOv11s multimodal stack runs live today."*

---

### Slide 9: Seed Funding Ask & 12-Month Roadmap (~25 sec)
**Headline:** *Raising \$250K Pre-Seed to Scale Design-Partner Pilots & Domain Adapters*

- **The Ask:** **\$250,000** for a 12-month runway:
  - **45% Engineering:** Complete Extended X1 (scanned PDF OCR + local VLM), train domain-specific QLoRA `incidex-3b` adapters, and add PostgreSQL/`pgvector` multi-tenant scaling.
  - **35% Pilot Deployments:** Onboard 3–5 industrial construction and fleet logistics design partners (completing two-rater clinical/safety Cohen's Kappa validation with EHS officers).
  - **20% Compliance & GTM:** ISO 45001 / OSHA 300A export templates and enterprise security certification.

> **Speaker Notes:** *"With \$250K, we turn our working local engine into pilot deployments across 5 industrial safety teams in 12 months. Thank you—we're ready for questions and the live demo."*

---

## Part 2: Appendix — INCIDEX Lean Canvas

| **1. Problem** | **4. Solution** | **3. Unique Value Proposition** | **9. Unfair Advantage** | **2. Customer Segments** |
|---|---|---|---|---|
| 1. Manual incident coding takes 15–30 min/report and suffers inter-site inconsistency.<br>2. Cloud LLMs hallucinate root causes, cannot prove character-level provenance, and expose private injury logs.<br>3. Unstructured text hides prompt-injection and out-of-scope risks. | 1. 3-stage local `qwen2.5:3b-instruct` pipeline + Hybrid BM25/BGE-small RRF.<br>2. Deterministic Span Guard strips unverified fields/factors.<br>3. Calibrated abstention ($\tau=0.65$) + 5-family injection lock + YOLOv11s scene detection.<br>4. Append-only SQLite audit + supervisor lock. | **"Audit-Ready Incident Intelligence in < 6 Seconds at \$0.00 API Cost."**<br><br>Every AI field is anchored to an exact highlighted quote in the source report—or deterministically stripped and routed to human review. | 1. Strict *AI-Proposes / Code-Decides* architecture (`30/30` tests, `100%` schema valid, `100%` PI block).<br>2. Reproducible 120-case multi-domain benchmark + disjoint 1,690-case RAG memory.<br>3. Ready 6 GB QLoRA + dual YOLOv11s multimodal pipeline. | **Early Adopters:**<br>- Mid-to-large construction contractors<br>- Manufacturing & warehouse EHS teams<br>- Fleet logistics & aviation MRO safety officers<br><br>**Users:** Safety Analysts, Safety Supervisors, IT/Platform Admins |
| **8. Key Metrics** | **7. Cost Structure** | **5. Channels** | **6. Revenue Streams** | **High-Level Concept** |
| - Category Accuracy (`75.00%`) & Macro-F1 (`0.7575`)<br>- Span Verification (`82.96%`) & Hallucination Rejection (`37.50%`)<br>- OOS Abstention (`100%` @ `0.65` with `0%` false abstain)<br>- PI Block Rate (`100%`)<br>- Analyst Edits/Case & `p95` Latency (`5.53 s`) | - **Marginal Inference Cost:** **\$0.00 / request** (local open weights)<br>- **Dev / Pilot Infra:** One-time workstation GPUs (RTX 3060 class) & CI runners<br>- **Core OpEx:** Engineering salaries, partner onboarding, compliance audits | - Direct B2B pilots with industrial EHS directors<br>- Docker Hub / GitHub open-core developer outreach<br>- Partnerships with OSHA/ISO-45001 safety consultancies | - **Site SaaS / Local License:** \$499/mo per site<br>- **Enterprise On-Prem:** \$2.5k–\$5k/mo org license (custom taxonomy, QLoRA adapter, RBAC)<br>- **Onboarding / Integration:** \$10k setup | *"Local, provenance-backed GitHub Copilot + Compliance Gate for industrial safety incident triage."* |
