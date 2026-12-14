# Project PRITHVI-FIN — Complete Context & Session Handover Document

> **Instructions for the Next Antigravity Chat / AI Agent:**
> Read this document first to get 100% continuity on **Project PRITHVI-FIN** from Day 0 through the working local prototype. Everything below is verified, built, tested (`5/5` pytest passing), and pushed to `https://github.com/DeepankarSenapati/PRITHVI-FIN.git`. This folder is now **100% self-contained** and ready to operate as its own standalone project outside `FUTURE-ANTI`.

---

## 1. Project Identity, User Context & Stakeholders

* **Project Name:** **Project PRITHVI-FIN** *(originally Moonshot #3 from Mahindra AI's Frontier Strategy Dossier)*
* **Positioning:** *"The Planetary-to-Pocket Financial Intelligence Engine — Fastest P&L Payback & Zero-Hardware PoC"*
* **User Role:** AI Developer at **Mahindra AI**
* **Internal Target Audience:**
  * Direct Manager (who raised the critical real-world objection: *"Getting data across different Mahindra verticals is very difficult"*)
  * **Sr. Expert — AI Strategy & Products, Mahindra AI**
  * Target Business Sponsors: **Mahindra Finance (MMFSL)**, **Mahindra Farm Equipment (DiGiSENSE)**, and **Krish-e**
* **GitHub Repository:** `https://github.com/DeepankarSenapati/PRITHVI-FIN.git` (branch: `main`)
* **Constraint Kept Throughout:** **100% local execution** (no cloud spend or cloud deployment yet; runs natively on user's Apple M5 Mac).

---

## 2. The Core Vision & Why Only Mahindra Can Build This

### The Problem
* Traditional credit bureau scores (CIBIL/Experian) fail **400M+ thin-file / New-to-Credit (NTC) rural Indians**.
* Lenders usually detect distress **only after an EMI bounces (30+/90+ DPD)**, when recovery is expensive and destructive.
* Satellite startups (SatSure, Descartes Labs) see pixels from orbit, *but* lack verified loan defaults, cash flows, and live vehicle usage.

### Mahindra's 4-Layer Unfair Advantage
Mahindra is the only organization on Earth owning all four layers simultaneously:
1. **Orbital & Climate Layer:** ESA Sentinel-2 L2A / Sentinel-1 SAR / AlphaEarth embeddings + ERA5-Land weather & root-zone soil moisture.
2. **Ground-Truth Agronomy Layer:** Krish-e sowing dates, soil health, crop diversification, and yield logs.
3. **Physical Asset IoT Layer:** DiGiSENSE / Krish-e tractor & SUV/EV CAN-bus telemetry (*sustained drop in weekly engine/PTO hours signals income distress **60–90 days before EMI default***).
4. **Financial Sequence Layer:** Mahindra Finance's **₹1,34,096 Cr AUM** and **12M+ rural/semi-urban customer histories**.

### Target Product Portfolio
* **Internal Flagship Suite (MMFSL + Farm):**
  1. *Thin-File Dynamic Underwriting* (`<500 ms` scoring + harvest-aligned EMI schedules)
  2. *Early Distress Radar (60–90 Day Lead Time)* (proactive restructuring + Krish-e/service support before NPA)
  3. *Portfolio Climate & Asset Stress-Tester* (CRO tehsil-level drought/flood/idle-fleet heatmap)
* **External Commercial B2B SaaS SKUs (Months 15–18):**
  1. **`PrithviRisk` API** — Rural credit & parametric drought insurance risk scoring for external rural banks, MFIs, insurers, and agri-input majors (`POST /api/v1/prithvi-risk/score`).
  2. **`PrithviMRV` Platform** — Automated soil carbon & regenerative-agri Measurement, Reporting & Verification for sovereign carbon registries and multilateral development banks (`POST /api/v1/prithvi-mrv/verify`).

---

## 3. Chronological History of Everything Completed So Far

| Phase | What Was Accomplished | Key Files Created |
| :--- | :--- | :--- |
| **Phase A: Concept & Hardware Assessment** | Clarified PRITHVI-FIN in plain English and audited physical tech needs: proved **₹0 new physical hardware capex** is needed for the 90-day PoC (public satellites, existing DiGiSENSE fleet, existing field smartphones, rented India-region cloud GPUs only ~₹5–15L for PoC). | Covered in proposal docs |
| **Phase B: Executive Proposal & 8-Page PDF** | Authored a detailed proposal tailored for the **Sr. Expert — AI Strategy & Products** and rendered a visually verified **8-page boardroom PDF** with custom SVG architecture & borrower-timeline diagrams. Both files have been copied into `docs/` inside this folder so nothing is left behind in `FUTURE-ANTI`. | `docs/04_PROJECT_PRITHVI_FIN_PROPOSAL.md`<br/>`docs/Project_PRITHVI_FIN_Executive_Proposal.pdf` |
| **Phase C: Deep RCA on Vertical Data Silos** | Directly addressed the manager's objection (*"getting data across Mahindra verticals is hard"*) via a 5-cause Root Cause Analysis (RBI/DPDP walls, asymmetric BU incentives, customer/dealer leakage fear, schema mismatch, unproven lift) and engineered a **4-Prong Silo-Breaking Strategy**: (1) Zero Cross-BU Data Day-1 Stage 1 quick win, (2) Working Zero-PII Federated Privacy Clean-Room, (3) Win-Win-Win BU P&L alignment, and (4) *"Shield, Not Surveillance"* farmer trust policy (35 bps connected APR discount + 60d harvest moratorium). | `docs/01_VERTICAL_SILO_RCA_AND_STRATEGY.md` |
| **Phase D: Full Local Prototype & Staged GitHub Commits** | Built, trained, tested, visually verified, and pushed the complete end-to-end prototype across staged commits (`c792d7d` → `4ef21fd` + this handover commit). | Entire `src/`, `frontend/`, `models/`, `data/processed/`, `tests/`, `README.md`, `run_local.sh` |

---

## 4. Complete Technical Inventory & Exact Audited Metrics

### A. Local Environment & Key Decisions
* **Machine:** Apple M5 (10-core CPU, 16 GB unified RAM), macOS arm64.
* **Python & Venv:** `Python 3.14.7` inside `.venv/`.
* **Installed Stack (`requirements.txt`):** `torch 2.15.0` (**Apple Metal `mps` available: True**), `scikit-learn 1.10.0`, `scipy 1.18.1`, `pandas 3.1.2`, `numpy 2.5.5`, `fastapi 0.168.0`, `uvicorn 0.56.0`, `pydantic`, `requests`, `httpx`, `pytest`.
* **Important Technical Note:** `lightgbm` was deliberately removed from `requirements.txt` because its macOS wheel required Homebrew `libomp.dylib` which was absent; we replaced it with `scikit-learn`'s native `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor` (exact LightGBM algorithm, zero external C-library friction, 100% portable).

### B. Real Public Orbital & Climate Data (`src/data/fetch_real_public_data.py`)
Ingested across **16 real Indian agricultural districts** in 8 states (`src/config.py`: Nashik, Latur, Ahmednagar, Yavatmal, Indore, Ujjain, Vidisha, Lucknow, Bareilly, Jhansi, Ludhiana, Bathinda, Rajkot, Kota, Thanjavur, Guntur) for **Jan 2022 – Dec 2025 (48 months)**:
* **Open-Meteo Historical ERA5-Land Archive:** **23,376 real daily records** (rainfall, Tmax/Tmin/Tmean, FAO `ET0`, solar radiation, hourly root-zone soil moisture `0–7cm` & `7–28cm`).
* **AWS Earth Search STAC (Real ESA Copernicus Sentinel-2 L2A):** **6,044 real satellite granules** (`s2:vegetation_percentage`, `s2:not_vegetated_percentage`, `s2:water_percentage`, `eo:cloud_cover`, verified granule IDs).
* **Real Empirical Cloud Proof:** Jul–Aug monsoon mean cloud cover = **`78.01%`** vs. Jan–Feb = **`29.43%`** — validating our fused **`all_weather_orbital_index`** (which shifts weight from optical Sentinel-2 to ERA5/SAR root-zone soil moisture during heavy monsoon cloud cover).
* **Committed Output:** `data/processed/district_monthly_orbital_climate.csv` (768 district-month rows) & `data/processed/real_data_provenance.json`. *(Raw hourly JSON caches in `data/raw/` are gitignored to keep the repo light.)*

### C. Grounded Spatiotemporal Loan Dataset & Clean-Room
* **`src/data/build_grounded_dataset.py`:** Synthesizes **12,000 rural/tractor loans** anchored strictly point-in-time to the real 2022–2025 district climate/orbital anomalies:
  * **Strict Out-of-Time Split:** Train `Apr 2022 – Jun 2024` (`n = 7,682`) → Unseen OOT Test `Jul 2024 – Sep 2025` (`n = 4,318`).
  * **Realistic Portfolio Stats:** Overall default rate `11.82%` (OOT `11.42%`), Thin-File/NTC `61.8%`, DiGiSENSE IoT connected `54.6%`, Krish-e enrolled `51.5%`.
  * **20 Longitudinal Distress Replay Cases (`data/processed/distress_replay_cases.json`):** 12-month timelines showing tractor engine hours dropping 60–90 days before EMI default + **Tier-B Tractor GPS Work-Hull** polygons (auto-discovered farm acreage from low-speed + PTO pings).
  * *(Note: The 12k CSV `data/processed/prithvi_fin_loans_dataset.csv` is gitignored and regenerates in ~2 seconds via `PYTHONPATH=. python3 src/data/build_grounded_dataset.py`.)*
* **`src/cleanroom/federated_cleanroom.py`:** Enforces **DPDP Act 2023 consent filtering**, salted **HMAC-SHA256 tokenization (`CRTK_...`)**, **Laplace Differential Privacy ($\epsilon = 4.0$)**, and an automated **Zero-PII Firewall** blocking 14 forbidden fields (`borrower_name`, `phone_number`, `aadhaar_number`, `raw_gps_lat/lon`, `tractor_vin`, `loan_account_number`, `outstanding_principal_inr`, `dealer_margin`, etc.). Audit log saved at `data/processed/cleanroom_audit_log.json`.

### D. PyTorch Multimodal Architecture & Audited Out-of-Time Results
* **`src/models/neural_fusion.py` (`PrithviFinMultimodalNet`):**
  * 4 dedicated `ModalityEncoder` networks (`d_model=48`, `LayerNorm + GELU`) for Financial, Orbital/Climate, Krish-e Agronomy, and DiGiSENSE IoT.
  * Learned `[CLS]` & `[MISSING_MODALITY]` tokens + **Modality Dropout** during training (`p_orb=0.12`, `p_agr=0.25`, `p_iot=0.25`) so **one unified model** handles Stage 0, 1, 2, and 3 gracefully.
  * 2-layer `MultiheadAttention` (`4 heads`) outputting live per-borrower cross-attention weights (`Orbital 32.9% · DiGiSENSE IoT 31.8% · Financial 20.6% · Krish-e 14.7%`).
  * Multi-task heads: **90+ DPD Default Probability** (blended 55% PyTorch + 45% `HistGradientBoosting`) + **`PrithviMRV` Carbon Sequestration (`tCO2e/ha/yr`, $R^2 = 0.7195$)**.
  * Trained locally on **Apple M5 `mps` in `9.23 seconds`**. Saved artifact bundle: `models/prithvi_fin_artifacts.joblib` (`1.2 MB`, committed to Git!).
* **Audited Out-of-Time Progressive Silo Ablation (`models/metrics_report.json`):**

| Stage | Cross-BU Dependency | Thin-File AUC | Thin-File Gini | Top-10% Lift | Distress Lead | Group P&L (₹ Cr/yr) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 0:** Bureau Only | MMFSL Only (Status Quo) | `0.5642` | `0.1285` | `1.91×` | `18.4 d` | `₹0.0 Cr` |
| **Stage 1:** MMFSL + Public Orbital | **ZERO Cross-BU Data!** | `0.6251` | `0.2501` *(+94.6%)* | `2.29×` | `54.2 d` | **`₹129.5 Cr`** |
| **Stage 2:** + Krish-e Agronomy | MMFSL + Krish-e | `0.6726` | `0.3453` | `2.86×` | `63.4 d` | **`₹243.4 Cr`** |
| **Stage 3:** Full 4-Layer PRITHVI-FIN | MMFSL + Krish-e + Farm | **`0.7186`** | **`0.4373`** *(+240.3%)* | **`3.18×`** | **`81.9 d`** | **`₹390.3 Cr`** |

* **Day-90 Go/No-Go Gates (4 / 4 PASSED):**
  1. Thin-File Gini Lift ≥ 15% → **`+94.6%` (Stage 1) / `+240.3%` (Stage 3)**
  2. Early Distress Lead ≥ 60d & Lift ≥ 2.5× → **`81.9 days` & `3.18×`**
  3. Stability PSI < 0.15 → **`PSI_OOT = 0.0044`** & **`PSI_Same_Season_YoY = 0.1334`** *(Kharif→Kharif and Rabi→Rabi YoY, correcting raw Kharif-vs-Rabi weather seasonality)*
  4. Latency < 500 ms + RBI Reason Codes → **`6.45 ms`**
* **Vertical Business Case (`src/models/business_impact.py`):** Anchored to ₹65,000 Cr addressable rural AUM, scaled conservatively by absolute Gini points gained ($\Delta\text{Gini}$):
  * Unilateral Day-1 MMFSL Value (Stage 1): **`₹129.5 Cr/yr`** (PoC payback at 10% capture: **`3.4 days`**)
  * Full 4-Layer Group Value (Stage 3): **`₹390.3 Cr/yr`** (MMFSL `₹330.6 Cr` + Farm/DiGiSENSE `₹35.0 Cr` + Krish-e `₹24.7 Cr`)
  * **Annual Cost of Staying in Vertical Silos:** **`₹260.8 Cr/yr`** forfeited.

### E. FastAPI Backend & 6-Tab Executive Command Center
* **Backend (`src/api/app.py` + `src/models/inference.py`):**
  * `GET /` (Dashboard UI), `GET /docs` (Swagger), `GET /api/health`, `GET /api/overview`
  * `GET /api/districts`, `GET /api/districts/{district_id}/timeseries`
  * `POST /api/underwrite` (live `<15 ms` scoring with Modality Dropout toggles, climate shock slider, PyTorch attention weights, RBI Fair Practices plain-language reason codes, MRV carbon output & live clean-room packet)
  * `GET /api/distress-radar`, `POST /api/vertical-simulator`
  * External B2B APIs: `POST /api/v1/prithvi-risk/score` & `POST /api/v1/prithvi-mrv/verify`
* **Frontend (`frontend/index.html`, `frontend/styles.css`, `frontend/app.js`):**
  * Zero-build HTML/CSS/JS + Chart.js 6-tab Mahindra AI dark/crimson Command Center:
    1. `Executive & Silo Breaker` (KPIs, 4 Go/No-Go gates, Stage 0→3 charts, live ROI sliders)
    2. `India Orbital Map (Real Data)` (clickable 16-district SVG map + 48-month real Sentinel-2 & ERA5 charts)
    3. `Live Underwriting` (3 presets, live vertical toggles, drought shock simulator, RBI reason codes)
    4. `60–90d Distress Radar` (20 longitudinal replays + SVG Tractor GPS Work-Hull + 3-BU action plan)
    5. `Privacy Clean-Room` (DPDP audit ledger + side-by-side Blocked PII vs. Zero-PII Embeddings)
    6. `PrithviRisk & MRV APIs` (live interactive B2B SaaS API tester)

---

## 5. Operational Notes & Quick Commands for the Next Session

* **Start Locally:**
  ```bash
  ./run_local.sh
  # Note: If port 8000 is occupied by the user's other local service (PRAMAN), launch on port 8005:
  source .venv/bin/activate
  PYTHONPATH=. uvicorn src.api.app:app --host 127.0.0.1 --port 8005
  ```
* **Run Automated Verification (`5/5` tests passing in ~1.5s):**
  ```bash
  source .venv/bin/activate
  PYTHONPATH=. pytest -v
  ```
* **Re-Run Full Pipeline From Scratch (if modifying data or models):**
  ```bash
  source .venv/bin/activate
  PYTHONPATH=. python3 src/data/fetch_real_public_data.py
  PYTHONPATH=. python3 src/data/build_grounded_dataset.py
  PYTHONPATH=. python3 src/models/train_and_evaluate.py
  ```

---

## 6. High-Leverage Next Steps to Explore in the New Standalone Chat

1. **Real-CSV "Bring Your Own Data" PoC Upload Mode:** Add an upload/sandbox tab in the UI so when MMFSL Analytics hands over an anonymized 3-year historical CSV, PRITHVI-FIN automatically runs Stage 1 (Public Satellite/ERA5 join + OOT backtest + Gini/PSI audit) on real Mahindra rows with zero code changes.
2. **True Temporal Sequence Backbone (GRU / Temporal Transformer):** Upgrade the DiGiSENSE & Orbital encoders from aggregated lag features to full 12-month sequential tensors `[B, T=12, F]` (inspired by TimesFM 3 / Chronos-2).
3. **10m Pixel-Level GeoTIFF / Real NDVI & SAR Backscatter:** Pull actual Sentinel-2 Band 4/8 (Red/NIR → true pixel NDVI) and Sentinel-1 VV/VH SAR backscatter patches via Microsoft Planetary Computer / STAC COGs for sample farms.
4. **Spoken Executive Demo Script & Q&A Playbook / 16:9 Widescreen Pitch Deck:** Prepare a concise 5-minute demo script + CRO/General-Counsel Q&A sheet or 16:9 slide deck PDF for presenting to Mahindra AI & MMFSL leadership.
5. **Dockerized Clean-Room Deployment Blueprint:** Package the MMFSL, Farm, and Krish-e nodes as separate local containers communicating strictly via the Zero-PII clean-room HTTP/gRPC protocol to prove architectural isolation live.

---

### Suggested Opening Prompt for Your New Antigravity Chat
> *"Read `HANDOVER.md` in this workspace to get full context on Project PRITHVI-FIN. Everything is already built, tested, and pushed to GitHub. Let's continue from here—today I want to [insert your next goal]."*
