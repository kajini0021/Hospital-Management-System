# Slides and Speaker Notes

## Title Slide
Project: Data Insights & Cost‑Efficient Analytics for Central Hospital
Presenter: [Name], Role
Date: [Date]

Speaker Notes:
Good [morning/afternoon]. I’m [Name], and today I’ll present a practical, low‑cost plan for extracting clinical and operational insights from our hospital’s patient and video data. The objective is to reduce storage and operational overhead while delivering measurable improvements in patient treatment and hospital efficiency. I’ll walk through the problem domain, our proposed solution, a phased roadmap, governance and privacy controls, and the cost/ROI approach. At the end I’ll ask for a pilot approval to demonstrate impact in a month.

---

## Slide 1 — Executive Summary & Problem Domain
Problem Domain:
- Lack of a data‑minimization strategy; raw records and videos retained indefinitely.
- Lack of tiered storage and lifecycle controls → rising storage & backup costs.
- Lack of productionized analytics — models exist but not operationalized.
- Lack of governance and repeatable pipelines — manual reports, inconsistent KPIs.
- Lack of cost predictability — finance resists significant IT CAPEX.

Clear Solution (summary):
- 4‑week pilot: dashboard + nightly batch risk CSV.
- Data minimization & tiered storage; serverless feature extraction for videos.
- Batch model deployment (existing LightGBM) and measurable ROI gating.

Speaker Notes:
Read the problem bullets aloud, then map each to the corresponding solution line. Emphasize low‑risk pilot that reuses existing models and DB access, minimizes storage growth, and gives finance predictable monthly OPEX rather than CAPEX.

---

## Slide 2 — Current State & Constraints
Content:
- Data sources: `admissions.csv`, `opd_visits.csv`, `lab_results.csv`, `patients.csv`, video metadata.
- Existing artifacts: LightGBM model files and metrics in `models/`.
- Constraints: limited DevOps, strict privacy/compliance, finance prefers predictable OPEX.
- Short audit tasks: growth rate (GB/week), video retention size, model baseline metrics.

Speaker Notes:
To ground the plan, explain the existing data and artifacts. Recommend a short 7‑day audit to measure weekly data growth, estimate video storage consumption, and extract baseline model metrics from `models/lgb_readmission_metrics.json`.

---

## Slide 3 — Practical Low‑Cost Architecture
Content:
- Tiered storage: hot DB for recent data + archived cold object store for older records/videos.
- Feature extraction: serverless jobs or small scheduled VM to extract video features, store features, then TTL raw video.
- Batch compute: nightly batch scoring of LightGBM; retrain weekly/monthly as needed with temp compute.
- Managed BI: use lightweight BI (existing tool) for dashboards, no always‑on clusters.

Speaker Notes:
Describe tiering, feature extraction and batch scoring, explaining cost tradeoffs and why this pattern reduces storage and compute costs.

---

## Slide 4 — Analytics & ML Roadmap
Phases & Deliverables:
- Phase 0 (Week 0): Kickoff, compliance signoff, baseline metrics.
- Phase 1 (Week 1–4): Dashboard MVP + nightly batch risk CSV.
- Phase 2 (Month 2–3): Operationalize LightGBM scoring + monitoring.
- Phase 3 (Month 3–9): Model iteration, pilot alerts, resource optimization experiments.

Speaker Notes:
Explain acceptance criteria for each phase, owners, and emphasize short feedback loops with clinicians.

---

## Slide 5 — Data Minimization & Governance
Content:
- Retention policy: raw videos TTL (example: 30 days), extracted features retained 3 years.
- De‑identification: anonymize/pseudonymize patient identifiers for analytics datasets.
- Access & audit: RBAC, encryption at rest/in transit, automated audit logs, data catalog entries.
- Clinical validation: clinician sign‑off for model outputs before operational use.

Speaker Notes:
Emphasize patient privacy, the de‑identification workflow, and require clinical sign-off before operational use.

---

## Slide 6 — Cost Estimate, Finance Guardrails & Success Metrics
Content:
- Pilot cost framing: dashboard setup, ETL jobs, small storage — conservative cap (example: Rs 1k–Rs 5k).
- Monthly OPEX components: object storage, serverless/VM hours, BI license.
- Finance guardrails: KPI gates required for scale.
- Success metrics: 30‑day readmission %, average LOS, model precision/recall, pipeline uptime.

Speaker Notes:
Present the illustrative cost table and the gates for finance approval to scale.

---

## Slide 7 — Operational Plan & Next Steps
Content:
- Ask: approve 4‑week pilot (dashboard + nightly risk outputs + short audit).
- Pilot deliverables: data audit report, live dashboard, nightly risk CSV, short runbook, initial cost report.
- Needed approvals & inputs: data steward signoff, clinician sponsor, access to DB extracts and video metadata.
- Timeline: Week 0 kickoff → Week 4 dashboard + CSV → Week 6 review.

Speaker Notes:
Close with ask, timelines, and required approvals. Request permission to start the pilot and confirm a small budget envelope.

---

## Thank You / Contact
Content:
- Thank you. Call to action: approve pilot or request custom scope.
- Contact: [Name], email, phone.

Speaker Notes:
Thank everyone and invite questions. Offer to convert these notes into a PPTX, produce visuals, or run the 7‑day audit.
