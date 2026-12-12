"""FastAPI application serving Project PRITHVI-FIN local prototype & B2B APIs.

Run locally:
    uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import DISTRICT_BY_ID, DISTRICTS, FRONTEND_DIR
from src.models.inference import PrithviFinEngine

app = FastAPI(
    title="Project PRITHVI-FIN — Mahindra AI Prototype API",
    description=(
        "Planetary-to-Pocket Financial Intelligence Engine: Multimodal Geospatial (Sentinel-2 + ERA5-Land) "
        "+ DiGiSENSE Tractor Telemetry + Krish-e Agronomy + MMFSL Behavioral Credit Foundation Model."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_engine() -> PrithviFinEngine:
    return PrithviFinEngine()


# ---------------------------------------------------------------------------
# Pydantic Request Contracts
# ---------------------------------------------------------------------------
class UnderwriteRequest(BaseModel):
    district_id: str = Field(default="MH_LATUR", description="One of 16 real Indian agricultural district IDs")
    obs_month: Optional[str] = Field(default="2025-09", description="YYYY-MM observation month in 2022-2025 archive")
    is_thin_file: bool = True
    bureau_score: int = Field(default=-1, description="-1 indicates New-to-Credit (NTC); otherwise 300-900")
    borrower_age: int = Field(default=38, ge=18, le=80)
    loan_amount_inr: float = Field(default=650000, ge=50000, le=5000000)
    ltv_ratio: float = Field(default=0.78, ge=0.3, le=0.98)
    tenure_months: int = Field(default=48, ge=12, le=84)
    prior_emi_bounces_6m: int = Field(default=0, ge=0, le=6)
    declared_land_ha: float = Field(default=2.2, ge=0.2, le=50.0)
    has_borewell_irrigation: bool = False
    vintage_months: int = Field(default=14, ge=1, le=60)
    # Optional live climate stress test override (-80% severe drought to +80% excess)
    rain_anomaly_override_pct: Optional[float] = Field(default=None, ge=-85.0, le=120.0)
    # Cross-Vertical Modality Toggles (demonstrates Zero-Silo Day-1 + Modality Dropout live!)
    enable_orbital: bool = True
    enable_krishe: bool = True
    enable_iot: bool = True
    # Krish-e Agronomy signals
    krishe_sowing_delay_days: float = Field(default=14.0, ge=0.0, le=50.0)
    krishe_soil_health_score: float = Field(default=62.0, ge=15.0, le=100.0)
    krishe_crop_diversity_idx: float = Field(default=0.48, ge=0.05, le=1.0)
    krishe_yield_gap_pct: float = Field(default=22.0, ge=-25.0, le=80.0)
    krishe_input_adherence: float = Field(default=0.70, ge=0.1, le=1.0)
    # DiGiSENSE Tractor IoT signals
    iot_engine_hrs_per_wk: float = Field(default=19.0, ge=0.0, le=70.0)
    iot_pto_load_ratio: float = Field(default=0.48, ge=0.0, le=1.0)
    iot_4wk_util_drop_pct: float = Field(default=32.0, ge=-40.0, le=95.0)
    iot_idle_streak_days: float = Field(default=11.0, ge=0.0, le=60.0)
    iot_work_hull_ha: float = Field(default=2.9, ge=0.2, le=40.0)
    iot_maintenance_alert: bool = False


class VerticalSimRequest(BaseModel):
    addressable_aum_cr: float = Field(default=65000.0, ge=5000.0, le=200000.0)
    iot_penetration_pct: float = Field(default=55.0, ge=10.0, le=100.0)
    krishe_penetration_pct: float = Field(default=52.0, ge=10.0, le=100.0)
    baseline_credit_cost_bps: float = Field(default=210.0, ge=80.0, le=450.0)


class PrithviRiskB2BRequest(BaseModel):
    partner_bank_id: str = Field(default="RURAL_BANK_PARTNER_01")
    district_id: str = Field(default="MH_LATUR")
    is_thin_file: bool = True
    bureau_score: int = -1
    loan_amount_inr: float = 500000
    ltv_ratio: float = 0.78
    declared_land_ha: float = 2.0
    has_borewell_irrigation: bool = False
    rain_anomaly_override_pct: Optional[float] = None


class PrithviMRVB2BRequest(BaseModel):
    registry_client_id: str = Field(default="SOVEREIGN_CARBON_REGISTRY_IN")
    district_id: str = Field(default="MP_INDORE")
    plot_area_ha: float = Field(default=4.5, ge=0.2, le=1000.0)
    krishe_soil_health_score: float = Field(default=74.0, ge=15.0, le=100.0)
    krishe_crop_diversity_idx: float = Field(default=0.72, ge=0.1, le=1.0)
    has_connected_tillage_logs: bool = True


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "model": "PRITHVI-FIN v0.1 (PyTorch Cross-Attention + HistGBM Ensemble)",
        "pytorch_device_trained": eng.metrics_report["training_hardware"]["pytorch_device"],
        "live_inference_latency_ms": eng.metrics_report["live_inference_latency_ms"],
        "real_sentinel2_granules": eng.provenance["sentinel2_l2a_granules_ingested"],
        "real_era5_daily_records": eng.provenance["daily_era5_records_ingested"],
    }


@app.get("/api/overview")
def overview() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "metrics_report": eng.metrics_report,
        "real_data_provenance": eng.provenance,
        "cleanroom_audit_log": eng.cleanroom_audit,
    }


@app.get("/api/districts")
def list_districts() -> Dict[str, Any]:
    eng = get_engine()
    summary_map = {r["district_id"]: r for r in eng.metrics_report["district_oot_summary"]}
    items = []
    for d in DISTRICTS:
        s = summary_map.get(d.district_id, {})
        snap = eng.get_district_orbital_snapshot(d.district_id, "2025-09")
        items.append(
            {
                "district_id": d.district_id,
                "name": d.name,
                "state": d.state,
                "lat": d.lat,
                "lon": d.lon,
                "agro_zone": d.agro_zone,
                "primary_kharif": d.primary_kharif,
                "primary_rabi": d.primary_rabi,
                "irrigation_pct": round(d.irrigation_pct * 100.0, 1),
                "soil_type": d.soil_type,
                "avg_landholding_ha": d.avg_landholding_ha,
                "mmfsl_aum_share_cr": d.mmfsl_aum_share_cr,
                "oot_loans": s.get("oot_loans", 0),
                "actual_default_rate_pct": round(float(s.get("actual_default_rate", d.historical_npa_base)) * 100.0, 2),
                "pred_pd_stage3_pct": round(float(s.get("pred_pd_stage3", d.historical_npa_base)) * 100.0, 2),
                "rain_3m_anomaly_pct": round(float(snap["rain_3m_anomaly_pct"]) * 100.0, 1),
                "soil_moisture_root": round(float(snap["soil_moisture_root"]), 3),
                "all_weather_orbital_index": round(float(snap["all_weather_orbital_index"]), 1),
                "s2_cloud_cover_mean": round(float(snap["s2_cloud_cover_mean"]), 1),
                "s2_sample_granule": str(snap["s2_sample_granule"]),
                "avg_carbon_seq_tco2_ha": round(float(s.get("avg_carbon_seq_tco2_ha", 0.95)), 2),
            }
        )
    return {"districts": items}


@app.get("/api/districts/{district_id}/timeseries")
def district_timeseries(district_id: str) -> Dict[str, Any]:
    if district_id not in DISTRICT_BY_ID:
        raise HTTPException(status_code=404, detail=f"District '{district_id}' not found")
    eng = get_engine()
    d = DISTRICT_BY_ID[district_id]
    return {
        "district_id": d.district_id,
        "name": d.name,
        "state": d.state,
        "agro_zone": d.agro_zone,
        "series": eng.get_district_timeseries(district_id),
    }


@app.post("/api/underwrite")
def underwrite(req: UnderwriteRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.score_borrower(req.model_dump())


@app.get("/api/distress-radar")
def distress_radar() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "total_cases": len(eng.replay_cases),
        "cases": eng.replay_cases,
    }


@app.post("/api/vertical-simulator")
def vertical_simulator(req: VerticalSimRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.simulate_vertical_business_case(
        addressable_aum_cr=req.addressable_aum_cr,
        iot_penetration_pct=req.iot_penetration_pct,
        krishe_penetration_pct=req.krishe_penetration_pct,
        baseline_credit_cost_bps=req.baseline_credit_cost_bps,
    )


@app.post("/api/v1/prithvi-risk/score")
def prithvi_risk_b2b(req: PrithviRiskB2BRequest) -> Dict[str, Any]:
    """External B2B SaaS API SKU #1: Rural Credit & Parametric Weather Risk Scoring."""
    eng = get_engine()
    scored = eng.score_borrower(
        {
            "district_id": req.district_id,
            "is_thin_file": req.is_thin_file,
            "bureau_score": req.bureau_score,
            "loan_amount_inr": req.loan_amount_inr,
            "ltv_ratio": req.ltv_ratio,
            "declared_land_ha": req.declared_land_ha,
            "has_borewell_irrigation": req.has_borewell_irrigation,
            "rain_anomaly_override_pct": req.rain_anomaly_override_pct,
            "enable_orbital": True,
            "enable_krishe": False,
            "enable_iot": False,
        }
    )
    rain_anom = scored["orbital_snapshot"]["rain_3m_anomaly_pct"]
    parametric_trigger = rain_anom <= -25.0 or scored["orbital_snapshot"]["soil_moisture_zscore"] <= -1.35
    return {
        "api_product": "PrithviRisk B2B API v1.0",
        "partner_bank_id": req.partner_bank_id,
        "district": scored["district"],
        "prithvi_risk_score_0_1000": scored["probabilities"]["prithvi_risk_score_0_1000"],
        "probability_of_default_90dpd": scored["probabilities"]["stage_1_mmfsl_plus_orbital_pd"],
        "bureau_only_pd_comparison": scored["probabilities"]["stage_0_bureau_only_pd"],
        "risk_band": scored["decision"]["risk_band"],
        "recommended_ltv": scored["decision"]["recommended_ltv"],
        "parametric_drought_insurance_trigger": parametric_trigger,
        "rbi_auditable_reason_codes": scored["rbi_reason_codes"],
        "orbital_verification": scored["orbital_snapshot"],
        "latency_ms": scored["latency_ms"],
    }


@app.post("/api/v1/prithvi-mrv/verify")
def prithvi_mrv_b2b(req: PrithviMRVB2BRequest) -> Dict[str, Any]:
    """External B2B SaaS API SKU #2: Automated Regenerative Agriculture & Carbon MRV Certificate."""
    eng = get_engine()
    scored = eng.score_borrower(
        {
            "district_id": req.district_id,
            "declared_land_ha": req.plot_area_ha,
            "iot_work_hull_ha": req.plot_area_ha,
            "krishe_soil_health_score": req.krishe_soil_health_score,
            "krishe_crop_diversity_idx": req.krishe_crop_diversity_idx,
            "enable_orbital": True,
            "enable_krishe": True,
            "enable_iot": req.has_connected_tillage_logs,
        }
    )
    return {
        "api_product": "PrithviMRV Carbon & Agri Verification v1.0",
        "registry_client_id": req.registry_client_id,
        "district": scored["district"],
        "verification_status": "VERIFIED_MULTI_SENSOR",
        "evidence_sources": [
            f"ESA Sentinel-2 L2A Granule: {scored['district']['s2_sample_granule']}",
            "ERA5-Land Root-Zone Soil Moisture & Evapotranspiration",
            "Krish-e Soil Organic Health & Crop Diversity Ledger",
            "DiGiSENSE Conservation-Tillage PTO Telemetry" if req.has_connected_tillage_logs else "Satellite-Only Tier C Verification",
        ],
        "mrv_metrics": scored["prithvi_mrv"],
        "orbital_health": scored["orbital_snapshot"],
        "latency_ms": scored["latency_ms"],
    }


# Serve static frontend dashboard
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard not built yet.")
    return FileResponse(str(index_path))
