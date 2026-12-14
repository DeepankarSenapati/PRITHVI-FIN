# Project PRITHVI-FIN
## Planetary-to-Pocket Financial Intelligence: A Multimodal Geospatial, Telemetry & Behavioral Foundation Model for Rural & Real-Asset Intelligence

| Field | Details |
| :--- | :--- |
| **Document Type** | Internal Strategic & Technical Product Proposal |
| **Prepared For** | Sr. Expert — AI Strategy & Products, Mahindra AI |
| **Prepared By** | AI Engineering / Applied AI Development |
| **Portfolio Track** | Flagship Moonshot #3 — *Fastest P&L Payback & Zero-Capex PoC Start* |
| **Target Sponsoring BUs** | Mahindra Finance (MMFSL) · Mahindra Farm Equipment & Krish-e · Mahindra AI |
| **Horizon** | 90-Day Historical PoC → 18-Month Production Underwriting & External B2B SaaS |

---

## 1. Executive Summary

### The Opportunity
Traditional credit underwriting relies on formal bureau scores (CIBIL/Experian) and static income paperwork. In rural and semi-urban India, this approach breaks down: **over 400 million economically active citizens are "thin-file" or New-to-Credit (NTC)**, and lenders typically discover financial stress **only after an EMI bounces**—when recovery costs are highest and customer trust is damaged.

### The Core Thesis
**Project PRITHVI-FIN** builds a proprietary **Spatiotemporal & Behavioral Foundation Model** that treats every rural borrower, their parcel of agricultural land, and their financed physical asset (tractor, SUV, LCV, or EV) as **one unified, continuous time-series**.

Instead of relying on lagging paperwork, PRITHVI-FIN fuses four real-world signals:
1. **Orbital & Climate Intelligence** (10m satellite embeddings + weather/reservoir telemetry)
2. **Ground-Truth Agronomy** (Krish-e crop cycles, soil health, and actual yield logs)
3. **Live Machine Telemetry** (DiGiSENSE / Krish-e tractor & vehicle IoT—where a drop in engine/field hours flags income distress **60–90 days before an EMI defaults**)
4. **Financial Behavioral Sequences** (Mahindra Finance's ₹1,34,096 Cr AUM and 12M+ customer repayment histories)

### Why Start With PRITHVI-FIN First?
Unlike robotics or full-autonomy moonshots that require heavy upfront hardware capex and multi-year regulatory runways, **PRITHVI-FIN delivers the fastest, most measurable P&L payback in Mahindra AI's entire portfolio**:
* **Zero New Physical Hardware for the 90-Day PoC:** All four data streams either already exist inside Mahindra or are available via open/public satellite & weather pipelines. The PoC requires only a modest India-region cloud GPU sandbox (~₹5–15 lakhs).
* **Immediate Internal ROI:** Even a conservative **20–40 bps improvement in credit loss / NPA slippages** plus **safe expansion into thin-file approvals** across Mahindra Finance's ₹1.34L+ Cr book yields **hundreds of crores in annual P&L value**.
* **External Commercial Productization:** By Month 18, the engine scales beyond Mahindra into two high-margin B2B SaaS/API products—**`PrithviRisk`** (underwriting & insurance risk API) and **`PrithviMRV`** (automated carbon & regenerative-agri verification)—transforming Mahindra AI from an internal cost center into an external AI product business.

---

## 2. The Problem & Unfair Competitive Moat

### Why Current Market Players Cannot Solve Rural Risk
* **Traditional Banks & NBFCs** see only bureau history and lagged repayment status. They are blind to real-time crop health, monsoon anomalies, and whether a financed income-generating asset is actually being utilized.
* **Agri-Tech & Satellite Startups** (e.g., SatSure, Descartes Labs, Planet) see pixels from space, *but* they lack ground-truth loan defaults, real borrower cash flows, and live vehicle utilization—making their models hard to calibrate to financial outcomes.
* **Automotive / Tractor OEMs** see factory specs and partial telematics, *but* lack massive captive rural lending books to close the financial verification loop.

### Mahindra's 4-Layer Structural Monopoly
**Mahindra is the only organization on Earth that owns all four layers simultaneously at national scale:**

| Capability Layer | Traditional Banks / NBFCs | Satellite / Agri Startups | Global OEMs | **Mahindra Group** |
| :--- | :---: | :---: | :---: | :---: |
| **1. Orbital & Climate Stream**<br/>*(AlphaEarth, Prithvi-EO-2.0, Sentinel-1/2, IMD)* | ❌ | ✅ | ❌ | ✅ *(Open/Licensed FMs)* |
| **2. Ground-Truth Agronomy**<br/>*(Crop logs, soil health, harvest yields)* | ❌ | ⚠️ *(Sparse)* | ⚠️ *(Western large farms)* | ✅ **Krish-e Ecosystem** |
| **3. Physical Asset IoT Telemetry**<br/>*(Live tractor/EV/SUV hours, PTO, GPS)* | ❌ | ❌ | ✅ *(Partial)* | ✅ **500k+ Tractors/yr & 660k+ SUVs/yr** |
| **4. Rural Financial Outcomes**<br/>*(Actual repayment, delinquency, recovery)* | ✅ | ❌ | ❌ | ✅ **₹1,34,096 Cr AUM · 12M+ Customers** |

> **Strategic Insight — The Closed-Loop Verification Flywheel:** Every Kharif/Rabi harvest, monsoon cycle, and monthly EMI due date provides **automatic, objective ground-truth labels**. Every season PRITHVI-FIN runs, it verifies its own predictions against reality and improves—compounding a proprietary data moat that pure software startups cannot purchase at any price.

---

## 3. Product Strategy: Internal Superpower → External B2B SaaS

To align directly with **AI Strategy & Products**, PRITHVI-FIN is architected as a **core foundation engine powering five distinct product capabilities**—three internal (immediate P&L) and two external (new recurring software revenue).

### A. Internal Flagship Suite (Mahindra Finance + Farm Sector)

| Product Module | Target User | Core Capability | Business Impact |
| :--- | :--- | :--- | :--- |
| **1. Thin-File Dynamic Underwriting** | MMFSL Credit & Branch Officers | Instant (<500ms) risk score, recommended LTV, and seasonal EMI schedule (aligned to Kharif/Rabi harvest cashflows) for NTC / thin-file borrowers using land + local climate + asset context. | **Higher approval rate** on creditworthy rural borrowers without increasing NPA risk. |
| **2. Early Distress Radar (60–90 Day Lead)** | MMFSL Collections, Field Officers & Krish-e Advisors | Continuous nightly monitoring of active loans. Detects drops in tractor engine hours, stalled crop NDVI, or localized weather shocks **60–90 days before EMI bounce**. Triggers proactive restructuring, moratoriums, or Krish-e agronomy support. | **15–25% reduction in roll-forward to 90+ DPD / NPA**; dramatically lower collection & repossession cost. |
| **3. Portfolio Climate & Asset Stress-Tester** | CRO, Treasury & Board Risk Committee | Tehsil- and branch-level live heatmaps showing exposure to drought, unseasonal rain, reservoir depletion, and regional fleet idle rates across the ₹1.34L Cr portfolio. | Proactive provisioning, dynamic regional pricing, and RBI climate-risk disclosure readiness. |

### B. External Commercial B2B Products (Months 12–18 Revenue Engine)

| External SKU | Target Customers | Monetization Model |
| :--- | :--- | :--- |
| **`PrithviRisk` API / SaaS** | Rural & cooperative banks, NBFCs, MFIs, crop insurance underwriters (PMFBY/private), agri-input majors (fertilizer/seed trade credit), and Global South lenders (Africa, SE Asia, LatAm). | Per-API-call underwriting fee + annual portfolio monitoring subscription (per active borrower/acre). |
| **`PrithviMRV` Platform** | Sovereign carbon registries, multilateral development banks (World Bank, ADB, IFC), ESG bond issuers, and regenerative-agriculture buyers needing auditable farm-level proof. | Per-hectare annual MRV verification fee + enterprise SaaS license. |

---

## 4. Technical Architecture (Frontier AI Design)

PRITHVI-FIN moves beyond legacy static tabular models (XGBoost/LightGBM on hand-crafted features) to a **Multimodal Spatiotemporal Foundation Architecture** grounded in 2025–2026 breakthroughs:
* **Earth Observation FMs:** Google DeepMind **AlphaEarth Foundations** (10m 64-dim annual/multi-temporal embeddings fusing optical, SAR radar, and climate) + NASA/IBM **Prithvi-EO-2.0** (open-source multi-temporal EO backbone). *Crucially, SAR radar fusion solves India's monsoon cloud-cover blind spot.*
* **Time-Series FMs:** **Google TimesFM 3** / **Amazon Chronos-2** (with exogenous covariates) to encode multi-scale tractor/vehicle CAN-bus telemetry and weather trajectories.
* **Tabular & Behavioral Sequence FMs:** Inspired by **TabPFN-v3 / TabPFN-TS** and **Plaid's 2026 Sequential Credit FMs** (which demonstrated **13.6% default risk reduction** and **25% predictive gain**, strongest on thin-file segments).

### System & Model Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Multimodal Data Streams (India-Resident Secure Lake)"]
        S1["Orbital & Climate Stream<br/>Sentinel-1 SAR + Sentinel-2 Optical<br/>AlphaEarth 10m Embeddings + IMD Weather"]
        S2["Agronomy Ground-Truth<br/>Krish-e Crop Logs, Sowing Dates,<br/>Soil Health & Regional Yield Records"]
        S3["Machine IoT Telemetry<br/>DiGiSENSE / Krish-e Tractor & EV CAN-Bus<br/>Engine Hours, PTO Load, GPS Activity"]
        S4["Financial Behavioral Stream<br/>MMFSL Loan Ledger, EMI Sequences,<br/>Bounce Patterns & Regional Macro"]
    end

    subgraph L2["Layer 2: Spatiotemporal Alignment & Privacy Clean-Room"]
        ER["Entity & Spatial Resolver<br/>Pseudonymized Borrower ID ↔ Farm Polygon /<br/>Tractor GPS Work-Hull / Village-Tehsil Fallback"]
    end

    subgraph L3["Layer 3: Modality-Specific Foundation Encoders"]
        E1["Geospatial Encoder<br/>AlphaEarth + Prithvi-EO-2.0<br/>(Frozen + LoRA Adapters)"]
        E2["Telemetry & Weather Encoder<br/>TimesFM 3 / Chronos-2<br/>(Weekly Asset & Climate Tokens)"]
        E3["Behavioral & Tabular Encoder<br/>Sequential Credit Transformer /<br/>TabPFN-TS Embeddings"]
    end

    subgraph L4["Layer 4: PRITHVI-FIN Core Backbone"]
        F["Cross-Attention Spatiotemporal Fusion Transformer<br/>(Trained with Modality Dropout for Graceful Cold-Start)"]
    end

    subgraph L5["Layer 5: Multi-Task Outputs & RBI Explainability"]
        O1["Probability of Default (PD)<br/>30 / 60 / 90 / 365-Day Horizons"]
        O2["Early Distress Lead Signal<br/>(Pre-Delinquency Intervention Trigger)"]
        O3["Crop Yield & Carbon MRV<br/>(PrithviMRV Head)"]
        EX["Audit & Explainability Layer<br/>SHAP / Monotonic Constraints /<br/>Plain-Language Reason Codes"]
    end

    S1 --> ER
    S2 --> ER
    S3 --> ER
    S4 --> ER

    ER --> E1
    ER --> E2
    ER --> E3

    E1 --> F
    E2 --> F
    E3 --> F

    F --> O1
    F --> O2
    F --> O3
    F --> EX

    O1 -.->|"Seasonal Harvest & EMI Outcome Verification<br/>(Closed-Loop Retraining / RLVR)"| F
    O2 -.->|"Intervention Outcome Feedback"| F
```

### Four Critical Real-World Engineering Problems Solved by Design

1. **The Missing Farm-Boundary Problem (Progressive Spatial Resolution):**
   * *Reality:* Not every historical Mahindra Finance loan has an exact GPS polygon of the farmer's land on Day 1.
   * *Solution:* PRITHVI-FIN supports **3-tier hierarchical spatial grounding**:
     * **Tier C (Day-1 Backtest Baseline):** Village / PIN-code / Branch-catchment satellite & weather embeddings (available for 100% of historical loans immediately).
     * **Tier B (Automated GPS Work-Hull — Mahindra's Secret Weapon):** For connected tractors, clustering low-speed + high-PTO GPS coordinates automatically traces the **exact farm plots where the tractor works**—creating accurate farm polygons without manual land surveys.
     * **Tier A (Gold Standard):** Field-agent GPS-walked polygons & Krish-e registered plots.
2. **Modality Dropout (Handling Partial Data Gracefully):**
   * *Reality:* An existing tractor borrower may have all 4 streams; a brand-new NTC applicant may only have Location (Satellite/Weather) + KYC/Asset specs.
   * *Solution:* During training, we randomly mask out modalities (e.g., drop IoT or drop Krish-e). This forces the fusion transformer to remain well-calibrated whether **2, 3, or all 4 layers** are present at inference time.
3. **Monsoon Cloud Cover Blindness:**
   * *Reality:* Optical satellites (Sentinel-2) are blocked by clouds during India's critical Kharif monsoon months.
   * *Solution:* Combine optical bands with **Sentinel-1 C-band SAR (Synthetic Aperture Radar)** and **AlphaEarth embeddings**, which penetrate dense cloud cover to measure crop canopy structure and soil moisture reliably year-round.
4. **RBI Auditability & Fair-Lending Compliance:**
   * *Reality:* Pure black-box deep neural networks cannot be deployed directly into RBI-regulated NBFC underwriting without explainability and bias testing.
   * *Solution:* Enforce **monotonic risk calibration**, generate **deterministic human-readable reason codes** for every credit decision (e.g., *"Low risk: 3 consecutive healthy Rabi cycles + stable 6.2 hrs/day peak tractor utilization"*), and run strict disparate-impact / fairness audits before production cutover.

---

## 5. Physical Tech, Hardware & Compute Requirements

A common executive concern with "geospatial + IoT + foundation model" projects is heavy infrastructure capex. **PRITHVI-FIN is intentionally capital-light in Phase 0 and scales infrastructure only after P&L proof.**

| Physical Tech Layer | 90-Day PoC (Phase 0) | 18-Month Flagship (Production) | Ownership Status |
| :--- | :--- | :--- | :--- |
| **Satellites & Weather Stations** | Free ESA Sentinel-1/2, AlphaEarth embeddings, IMD/public weather feeds. | Same + optional high-res commercial tasking for premium `PrithviMRV` tiers. | **Already Exists (₹0 Capex)** |
| **Vehicle / Tractor IoT Units** | Use existing DiGiSENSE / Krish-e connected fleet logs already in Mahindra databases. | Scale factory TCUs + optional low-cost retrofit CAN-bus/GPS dongles (~₹2,500–₹5,000/unit with offline store-and-forward flash for low-4G villages) on older/non-Mahindra financed tractors. | **Partially Owned** → Retrofit only where ROI-positive |
| **Field Capture Devices** | None needed (offline historical backtest). | Existing field-officer & Krish-e Android smartphones (GPS polygon walk + geo-tagged photos) + small sample batch of handheld soil probes/drones for `PrithviMRV` calibration. | **Already Owned** |
| **AI Compute & Storage** | **1–4 Cloud GPUs** (NVIDIA A100/H100/L40S) + **20–50 TB** cloud storage inside an **India-region VPC** (Mumbai/Hyderabad). | Dedicated **8× H100/B200 training node** (or shared Mahindra AI Lab cluster / IndiaAI subsidized burst compute) + HA CPU/L4 inference cluster (<500ms SLA) + HSM encryption. | **Rent in Cloud** (₹5–15L for 90-day PoC) |

---

## 6. 90-Day Proof of Concept (De-Risked Execution Plan)

We do **not** touch live underwriting or customer workflows during the first 90 days. Instead, we execute a rigorous **out-of-time historical backtest** on 3 years of anonymized Mahindra Finance rural/tractor loans (e.g., FY24–FY26 cohorts across 3–5 representative agro-climatic states such as Maharashtra, Madhya Pradesh, Uttar Pradesh, and Tamil Nadu).

### Week-by-Week Delivery Plan

| Timeline | Milestone | Key Engineering Deliverables |
| :--- | :--- | :--- |
| **Weeks 1–2**<br/>*Data & Clean-Room* | Secure Sandbox & Schema Lock | • Anonymized 3-year extract of tractor/rural loans (origination features, monthly EMI/DPD sequences, village/PIN/branch location, and matched DiGiSENSE telemetry subset where available).<br/>• Establish India-region VPC clean-room (zero raw PII). |
| **Weeks 3–5**<br/>*Feature & Embedding Pipeline* | Multimodal Spatiotemporal Dataset | • Pull historical Sentinel-1/2 + AlphaEarth embeddings + IMD rainfall/temperature/reservoir anomalies aligned strictly by **point-in-time timestamps** (zero future data leakage).<br/>• Build baseline tabular model (existing scorecard / LightGBM) for fair apples-to-apples comparison. |
| **Weeks 6–9**<br/>*Model Training & Ablation* | **Prithvi-Fin v0.1** Training | • Train multimodal fusion model (Geospatial + Weather + Telemetry + Behavioral Sequence) with modality-dropout.<br/>• Run strict **out-of-time validation** (train on Years 1–2, test on Year 3 unseen monsoon/harvest cycles) + ablation study proving the exact lift of each layer. |
| **Weeks 10–12**<br/>*Audit, UI Demo & Readout* | Executive Demo & Go/No-Go Review | • Explainability audit (SHAP reason codes, calibration plots, thin-file vs. thick-file slice analysis).<br/>• Interactive **Distress Radar & Underwriting Prototype Dashboard** replaying real historical defaults.<br/>• Board/CRO Go/No-Go readout with quantified P&L projection. |

### Strict Go / No-Go Success Criteria (Day 90 Gate)
To advance from PoC to Phase 1 Live Pilot, **Prithvi-Fin v0.1** must clear four objective benchmarks on unseen out-of-time test data:
1. **Risk Discrimination Uplift:** **≥15% relative Gini / AUC improvement** over the current bureau/scorecard baseline on **thin-file / NTC rural borrowers**.
2. **Early Warning Lead Time:** Accurately flag high-risk distress cohorts **≥60 days before 30+/90+ DPD delinquency** with actionable precision (top-decile capture rate ≥2.5× random).
3. **Cross-Season Stability:** Consistent calibration (PSI < 0.15) across both Kharif and Rabi cycles and across rainfall-deficit vs. normal districts.
4. **Latency & Explainability:** Scoring latency **<500 ms per application** with automated top-3 human-readable risk drivers.

### Lean PoC Team & Budget Ask
* **Core Tiger Team (5–6 people for 90 days):**
  * 2 × Applied ML / Foundation Model Engineers (Geospatial + Time-Series/Tabular FMs)
  * 1 × Data / MLOps Engineer (Point-in-time feature store, satellite ingestion, clean-room)
  * 1 × Risk Analytics Lead (Part-time / embedded from Mahindra Finance to validate definitions, baselines & RBI compliance)
  * 1 × Product & Domain Liaison (Part-time / embedded from Krish-e / Farm Telematics)
* **Estimated 90-Day Infrastructure Cost:** **₹5–15 Lakhs** (India-region cloud GPUs + satellite tile storage; no hardware capex).

---

## 7. 18-Month Flagship Roadmap & Illustrative P&L Impact

```mermaid
flowchart LR
    P0["Phase 0 (Days 1–90)<br/>Historical Backtest PoC<br/>Prithvi-Fin v0.1<br/>Zero Live Risk"] --> P1["Phase 1 (Months 4–9)<br/>Shadow-Mode Live Pilot<br/>3–5 States · Live IoT + Krish-e<br/>A/B Champion-Challenger"]
    P1 --> P2["Phase 2 (Months 10–14)<br/>Production Rollout Across MMFSL<br/>Underwriting + Early Distress Radar<br/>Full RBI Model Governance"]
    P2 --> P3["Phase 3 (Months 15–18)<br/>External B2B Launch<br/>PrithviRisk API & PrithviMRV<br/>Whitepaper & Global Partnerships"]
```

### Illustrative Internal P&L Value Model *(Order-of-Magnitude Sizing)*
*Note: Figures below are illustrative scenario estimates anchored to Mahindra Finance's ₹1,34,096 Cr AUM to demonstrate why this moonshot carries the fastest P&L payback; exact numbers will be calibrated with MMFSL Risk during Week 4 of the PoC.*

| Value Lever | Conservative Assumption | Illustrative Annual P&L Impact |
| :--- | :--- | :--- |
| **1. Credit Loss / NPA Reduction** | 20–35 bps reduction in annual credit costs on rural/tractor/vehicle exposure (e.g., on ~₹50,000–₹75,000 Cr addressable rural book) via better selection + 60-day earlier distress intervention | **₹100 – ₹260 Cr / year** saved |
| **2. Safe Thin-File Approval Expansion** | 5–8% incremental disbursement growth by safely approving creditworthy NTC borrowers previously rejected due to missing bureau scores (at ~3–4% net risk-adjusted spread) | **₹40 – ₹100 Cr / year** incremental NII |
| **3. Collection & Field Efficiency** | 15–20% reduction in physical field recovery visits & repossessions by targeting interventions precisely to distressed accounts early | **₹20 – ₹40 Cr / year** OPEX reduction |
| **4. External SaaS (`PrithviRisk` + `PrithviMRV`)** | Year 2–3 commercial licensing to external rural banks, crop insurers, agri-input majors & carbon registries | **High-margin software revenue** + strategic AI valuation multiple |

> **Payback Summary:** Even capturing **10% of the conservative internal impact** pays back the 90-day PoC cost in **days** and funds the entire 18-month flagship build within **months**.

---

## 8. Key Risks & Concrete Mitigations

| Risk Area | Specific Challenge | Mitigation Strategy |
| :--- | :--- | :--- |
| **Cross-BU Data Silos** | MMFSL, Farm/DiGiSENSE, and Krish-e sit in separate business units with distinct IT/legal boundaries. | Start via a **federated privacy clean-room** using hashed/tokenized join keys under a Group AI Data-Sharing Charter; raw customer PII never leaves MMFSL's perimeter. |
| **Data Leakage in Backtesting** | Accidentally feeding future satellite/weather/payment data into historical training windows inflates PoC accuracy falsely. | Enforce strict **point-in-time (as-of) feature joins** and evaluate strictly on **out-of-time future cohorts** (train FY24–25, test FY26). |
| **Regulatory & Fair Lending (RBI / DPDP Act)** | NBFC underwriting models face strict auditability, customer consent, and data residency rules. | Host 100% inside **India-region cloud/DC**; enforce DPDP consent for live telematics/Krish-e sharing; ship deterministic reason codes + fairness audits; keep human-in-the-loop for collections/restructuring. |
| **Low Telematics Penetration on Older Fleet** | Only a subset of active financed tractors currently have live DiGiSENSE / Krish-e hardware. | **Modality-dropout training** ensures strong lift from Satellite + Weather + Financial Sequences alone (100% portfolio coverage), with IoT providing an extra super-boost wherever present. |
| **External Commoditization** | Satellite startups or big tech may launch generic agri-risk APIs. | Generic orbital models lack Mahindra's **12M+ verified loan outcomes + live tractor utilization ground truth**. Our moat widens every harvest cycle. |

---

## 9. Immediate Next Steps — What I Need to Kick Off

To move Project PRITHVI-FIN from concept to a **90-day proof point**, I am seeking guidance and sponsorship on **four concrete items**:

1. **Executive Alignment & Business Sponsor:** Introduce and align this PoC scope with **Mahindra Finance (CRO / Chief Analytics Officer)** and **Farm / Krish-e Digital Leadership** so the PoC is co-owned by the business from Day 1.
2. **Clean-Room Data Access Approval:** Approve a scoped, anonymized **3-year historical rural/tractor loan extract** (plus overlapping DiGiSENSE / Krish-e sample records) inside a compliant India-region sandbox.
3. **Modest PoC Sandbox Budget:** Greenlight **₹5–15 lakhs** of cloud GPU + storage capacity for 90 days (zero upfront hardware capex).
4. **Tiger Team Allocation:** Dedicate a focused **5–6 person squad** (2 ML engineers, 1 data engineer + part-time MMFSL Risk & Krish-e domain leads) targeting a **live Day-90 Backtest & Executive Readout**.

---

*Prepared for Mahindra AI — Strategy & Products Review. Supporting architecture dossiers and broader cross-moonshot synergy plans (`BHOOMI-VLA`, `SWA-EDGE`, `SIM-FORGE`) are available in the workspace repository.*
