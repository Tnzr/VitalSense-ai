# Asculto roadmap

Generated from `roadmap/asculto.yaml` (as of 2026-12-12) by `scripts/render_roadmap.py`; do not edit by hand. The live page with readiness gates, activity and Sentinel findings is `/roadmap`.

**Built** = scaffold % (repository/document evidence exists). **Exit** = validated in real use. Educational and research use only; the FDA 510(k) track is planned, not completed.

```mermaid
flowchart LR
  subgraph p0_poc_lane["Stage 0 · Software proof of concept"]
    p0_poc[["Stage 0 · Software proof of concept<br/>100% · complete"]]
    ws_repro["Reproducible clone, tests and CI<br/>100% · complete"]
    ws_models["Five condition heads (source, heart/lung binary, heart/lung types)<br/>100% · complete"]
    ws_edu["Educational surfaces (report, log-mel explorer, sound matrix, course, game, phone mic)<br/>100% · complete"]
    ws_separation["Heart/lung source separation<br/>100% · complete"]
    ws_accounts["Accounts, saved exams, same-day and over-time consistency<br/>100% · complete"]
    ws_packaging["Docker images, license, Asculto rebrand<br/>100% · complete"]
    art_dataroom[/"Investor data room v3 + financial-advisor pack (Notion)<br/>100% · complete"/]
  end
  subgraph p1_launch_lane["Stage 1 · Educational & research launch"]
    p1_launch[["Stage 1 · Educational & research launch<br/>47% · in_progress"]]
    ws_retrain["Duplicate-aware retraining and leakage-free metrics<br/>100% · complete"]
    dec_hosting{"Decision: public hosting, models in container, accounts database<br/>open"}
    ws_public["Public web launch<br/>70% · planned"]
    ws_mobile["iOS/Android app beta<br/>10% · planned"]
    ws_legal["Privacy policy, terms, cookie policy, DPA — counsel review<br/>60% · in_progress"]
    dec_entity{"Decision: founder IP assignment, cap table, entity form<br/>open"}
    dec_brand{"Decision: trademark clearance and device sub-brand<br/>open"}
    dec_repo{"Decision: repository visibility vs IP protection<br/>open"}
    ws_revb["Hardware Rev B (design-review fixes)<br/>30% · planned"]
    ws_fedsim["Federated learning simulation<br/>100% · complete"]
    ws_fdaprep["FDA groundwork (design controls, Pre-Sub outline)<br/>0% · planned"]
    ws_waitlist["Crowdfunding waitlist (Kickstarter / Indiegogo)<br/>0% · planned"]
    ws_grants["Federal registrations and grants (SAM.gov/UEI, NSF, NIH SBIR)<br/>40% · in_progress"]
    ws_discovery["Customer discovery (8–12 interviews, 2–4 school LOIs)<br/>20% · planned"]
    ws_roadmap["Smart roadmap page<br/>90% · in_progress"]
  end
  subgraph p2_alpha_lane["Stage 2 · Hardware alpha + real-world data"]
    p2_alpha[["Stage 2 · Hardware alpha + real-world data<br/>0% · planned"]]
    ws_hwalpha["Hardware alpha build and bench validation<br/>0% · planned"]
    ws_irb["IRB-approved real-world recording study<br/>0% · planned"]
    gate_fcc{{"FCC authorization via pre-certified radio module<br/>planned"}}
    ws_fedpilot["Federated learning pilot (2–3 sites)<br/>0% · planned"]
    ws_campaign["Kickstarter / Indiegogo Lite campaign + fulfilment<br/>0% · planned"]
    ws_cohort["Opt-in crowd-health research cohort<br/>0% · planned"]
  end
  subgraph p3_fdaready_lane["Stage 3 · FDA-ready design"]
    p3_fdaready[["Stage 3 · FDA-ready design<br/>0% · planned"]]
    ws_qms["Quality system, risk file, software lifecycle, cybersecurity<br/>0% · planned"]
    ws_safety["Electrical safety / EMC testing<br/>0% · planned"]
    gate_presub{{"FDA Pre-Submission meeting<br/>planned"}}
  end
  subgraph p4_510k_lane["Stage 4 · Clinical validation + 510(k)"]
    p4_510k[["Stage 4 · Clinical validation + 510(k)<br/>0% · planned"]]
    ws_clinical["Clinical validation study<br/>0% · planned"]
    gate_510k{{"510(k) submission and clearance<br/>planned"}}
  end
  subgraph p5_launch_lane["Stage 5 · Clinical launch + manufacturing"]
    p5_launch[["Stage 5 · Clinical launch + manufacturing<br/>0% · planned"]]
  end
  p0_poc --> p1_launch
  p1_launch --> p2_alpha
  p2_alpha --> p3_fdaready
  p3_fdaready --> p4_510k
  p4_510k --> p5_launch
  ws_models -.->|leakage audit| ws_retrain
  ws_packaging ==>|container images| ws_public
  dec_hosting -.->|blocks| ws_public
  ws_public -->|public API| ws_mobile
  ws_retrain --> ws_fedsim
  ws_accounts ==> ws_public
  ws_revb --> ws_hwalpha
  ws_hwalpha --> gate_fcc
  gate_fcc -.->|blocks| ws_campaign
  ws_waitlist ==>|warm audience| ws_campaign
  ws_legal --> ws_irb
  ws_irb --> ws_cohort
  ws_fedsim --> ws_fedpilot
  ws_irb -.->|real recordings| ws_retrain
  ws_fdaprep --> gate_presub
  ws_qms --> gate_presub
  gate_presub --> ws_clinical
  ws_clinical -->|validates| gate_510k
  dec_entity -.-> ws_grants
  dec_repo -.->|file before disclosure| ws_revb
  dec_brand -.->|blocks| ws_waitlist
  ws_discovery -.-> ws_public
  art_dataroom ==> ws_grants
  classDef complete fill:#1f4d33,stroke:#55a868
  class p0_poc,ws_repro,ws_models,ws_edu,ws_separation,ws_accounts,ws_packaging,art_dataroom,ws_retrain,ws_fedsim complete
  classDef in_progress fill:#163a52,stroke:#4c72b0
  class p1_launch,ws_legal,ws_grants,ws_roadmap in_progress
  classDef open fill:#4a3a12,stroke:#e0a030
  class dec_hosting,dec_entity,dec_brand,dec_repo open
```

## Stage 0 · Software proof of concept

2026-10-15 → 2026-12-01 · complete · built 100% · exit passed · [ClickUp](https://app.clickup.com/t/1k5dbx4db0x)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
| Reproducible clone, tests and CI | submodule | complete | 100% | passed | — |
| Five condition heads (source, heart/lung binary, heart/lung types) | submodule | complete | 100% | pending | — |
| Educational surfaces (report, log-mel explorer, sound matrix, course, game, phone mic) | submodule | complete | 100% | pending | — |
| Heart/lung source separation | submodule | complete | 100% | pending | — |
| Accounts, saved exams, same-day and over-time consistency | submodule | complete | 100% | pending | — |
| Docker images, license, Asculto rebrand | submodule | complete | 100% | passed | — |
| [Investor data room v3 + financial-advisor pack (Notion)](https://app.clickup.com/t/1k5dbx4db0y) | artifact | complete | 100% | passed | — |

## Stage 1 · Educational & research launch

2026-12-01 → 2027-05-31 · in_progress · built 47% · exit pending · $150k–170k (pre-seed) (Estimated) · [ClickUp](https://app.clickup.com/t/1k5dbx4db12)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
| [Duplicate-aware retraining and leakage-free metrics](https://app.clickup.com/t/1k5dbx4db17) | workstream | complete | 100% | passed | ws-models, ws-irb |
| [Decision: public hosting, models in container, accounts database](https://app.clickup.com/t/1k5dbx4db19) | decision | open |  |  | — |
| [Public web launch](https://app.clickup.com/t/1k5dbx4db18) | workstream | planned | 70% | pending | ws-packaging, dec-hosting, ws-accounts, ws-discovery |
| [iOS/Android app beta](https://app.clickup.com/t/1k5dbx4db1a) | workstream | planned | 10% | pending | ws-public |
| [Privacy policy, terms, cookie policy, DPA — counsel review](https://app.clickup.com/t/1k5dbx4db1f) | workstream | in_progress | 60% | pending | — |
| [Decision: founder IP assignment, cap table, entity form](https://app.clickup.com/t/1k5dbx4db1g) | decision | open |  |  | — |
| [Decision: trademark clearance and device sub-brand](https://app.clickup.com/t/1k5dbx4db16) | decision | open |  |  | — |
| [Decision: repository visibility vs IP protection](https://app.clickup.com/t/1k5dbx4db13) | decision | open |  |  | — |
| [Hardware Rev B (design-review fixes)](https://app.clickup.com/t/1k5dbx4db1d) | workstream | planned | 30% | pending | dec-repo |
| [Federated learning simulation](https://app.clickup.com/t/1k5dbx4db15) | workstream | complete | 100% | passed | ws-retrain |
| [FDA groundwork (design controls, Pre-Sub outline)](https://app.clickup.com/t/1k5dbx4db1e) | workstream | planned | 0% | pending | — |
| [Crowdfunding waitlist (Kickstarter / Indiegogo)](https://app.clickup.com/t/1k5dbx4db1c) | workstream | planned | 0% | pending | dec-brand |
| [Federal registrations and grants (SAM.gov/UEI, NSF, NIH SBIR)](https://app.clickup.com/t/1k5dbx4bbgr) | workstream | in_progress | 40% | pending | dec-entity, art-dataroom |
| [Customer discovery (8–12 interviews, 2–4 school LOIs)](https://app.clickup.com/t/1k5dbx4bbgu) | workstream | planned | 20% | pending | — |
| [Smart roadmap page](https://app.clickup.com/t/1k5dbx4db1b) | workstream | in_progress | 90% | pending | — |

## Stage 2 · Hardware alpha + real-world data

2027-06-01 → 2028-05-31 · planned · built 0% · exit pending · $230k–250k (pre-seed + SBIR Phase I) (Estimated) · [ClickUp](https://app.clickup.com/t/1k5dbx4db1h)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
| [Hardware alpha build and bench validation](https://app.clickup.com/t/1k5dbx4db1r) | workstream | planned | 0% | pending | ws-revb |
| [IRB-approved real-world recording study](https://app.clickup.com/t/1k5dbx4db1k) | workstream | planned | 0% | pending | ws-legal |
| [FCC authorization via pre-certified radio module](https://app.clickup.com/t/1k5dbx4db1j) | gate | planned |  |  | ws-hwalpha |
| [Federated learning pilot (2–3 sites)](https://app.clickup.com/t/1k5dbx4db1m) | workstream | planned | 0% | pending | ws-fedsim |
| [Kickstarter / Indiegogo Lite campaign + fulfilment](https://app.clickup.com/t/1k5dbx4db1p) | workstream | planned | 0% | pending | gate-fcc, ws-waitlist |
| [Opt-in crowd-health research cohort](https://app.clickup.com/t/1k5dbx4db1q) | workstream | planned | 0% | pending | ws-irb |

## Stage 3 · FDA-ready design

2028-06-01 → 2029-05-31 · planned · built 0% · exit pending · $0.6M–1.0M (seed + SBIR Phase II) (Estimated) · [ClickUp](https://app.clickup.com/t/1k5dbx4db1t)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
| [Quality system, risk file, software lifecycle, cybersecurity](https://app.clickup.com/t/1k5dbx4db1w) | workstream | planned | 0% | pending | — |
| [Electrical safety / EMC testing](https://app.clickup.com/t/1k5dbx4db1v) | workstream | planned | 0% | pending | — |
| [FDA Pre-Submission meeting](https://app.clickup.com/t/1k5dbx4db1u) | gate | planned |  |  | ws-fdaprep, ws-qms |

## Stage 4 · Clinical validation + 510(k)

2028-12-01 → 2030-05-31 · planned · built 0% · exit pending · $0.9M–2.2M (seed / Series A) (Estimated) · [ClickUp](https://app.clickup.com/t/1k5dbx4db1y)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
| [Clinical validation study](https://app.clickup.com/t/1k5dbx4db1z) | workstream | planned | 0% | pending | gate-presub |
| [510(k) submission and clearance](https://app.clickup.com/t/1k5dbx4db20) | gate | planned |  |  | ws-clinical |

## Stage 5 · Clinical launch + manufacturing

2029-12-01 → 2031-11-30 · planned · built 0% · exit pending · $1.5M–3.0M (Series A + revenue) (Estimated) · [ClickUp](https://app.clickup.com/t/1k5dbx4db21)

| Item | Kind | Status | Built | Exit | Depends on |
|---|---|---|---|---|---|
