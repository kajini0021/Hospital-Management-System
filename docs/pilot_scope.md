# Pilot Scope: Data Insights & Cost‑Efficient Analytics

## Objective
Deliver a 4‑week pilot that demonstrates clinically actionable insights and predictable, low-cost analytics operations by reusing existing models and minimizing storage growth.

## Goals
- Deliver an operational BI dashboard (admissions, LOS, OPD volume, readmission rate).
- Produce a nightly risk CSV that lists high‑risk patients using existing LightGBM artifacts.
- Implement data minimization for video: extract features, store features in hot store, archive raw video to encrypted cold storage with TTL.
- Produce an initial cost and governance report to allow finance to decide on scaling under defined KPI gates.

## Deliverables (4 weeks)
- Data audit report (data growth, video footprint, model baseline metrics).
- Live BI dashboard (link or exported report).
- Nightly risk CSV file (schema + sample outputs).
- Short pipeline runbook (how to run ETL, where outputs land, recovery steps).
- Initial cost estimate and finance guardrail proposal.

## Timeline & Milestones
- Week 0: Kickoff, data access & compliance signoff, baseline metrics collection.
- Week 1–3: Build ETL/feature extractors; implement nightly batch scoring; create dashboard visuals.
- Week 4: Deliver dashboard, nightly CSV, audit report; present results and recommendation.

## Roles & Responsibilities
- Project lead: [Name] — coordinate stakeholders, approvals.
- Data engineer: run ETL, set up feature extraction, schedule batch scoring.
- Clinician sponsor: validate model outputs and acceptance criteria.
- Data steward / compliance: approve retention and de‑identification rules.

## Acceptance Criteria
- Dashboard shows current admissions, LOS, OPD volumes, and readmission rate with <24 hour data lag.
- Nightly CSV contains a ranked list of high‑risk patients and matches baseline model expectations.
- Data audit completed and storage reduction plan proposed.
- Finance approves pilot cost envelope and KPI gates for scaling.

## Rough Cost Estimates (illustrative)
| Item | Estimate (monthly) |
|---|---:|
| Dashboard / BI license | Rs 100–Rs 500 |
| Object storage (cold) | Rs 50–Rs 300 |
| Serverless/VM for ETL + scoring | Rs 50–Rs 400 |
| One‑time implementation (setup) | Rs 1,000–Rs 4,000 |

## KPI Gates to Expand
- If pilot shows >=5% reduction in 30‑day readmission OR measurable operational savings (e.g., >10% improvement in OPD throughput) then proceed to staged rollout.

---
*Placeholders: replace bracketed names and exact pricing with local values during kickoff.*
