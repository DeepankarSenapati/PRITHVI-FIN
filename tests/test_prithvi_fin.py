"""End-to-end automated verification suite for Project PRITHVI-FIN local prototype."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.cleanroom.federated_cleanroom import FederatedCleanRoom, FORBIDDEN_PII_FIELDS, tokenize_identity
from src.config import PROCESSED_DATA_DIR

client = TestClient(app)


def test_real_public_orbital_data_integrity():
    df = pd.read_csv(PROCESSED_DATA_DIR / "district_monthly_orbital_climate.csv")
    assert len(df) == 16 * 48  # 16 real Indian districts x 48 months (2022-2025)
    assert df["rain_mm"].notna().all()
    assert df["soil_moisture_root"].notna().all()
    assert df["s2_veg_pct_clear"].notna().all()
    # Real monsoon Jul-Aug cloud cover must significantly exceed Jan-Feb dry season
    monsoon_cloud = df[df["month"].isin([7, 8])]["s2_cloud_cover_mean"].mean()
    dry_cloud = df[df["month"].isin([1, 2])]["s2_cloud_cover_mean"].mean()
    assert monsoon_cloud > dry_cloud + 25.0


def test_cleanroom_zero_pii_firewall():
    cr = FederatedCleanRoom(dp_epsilon=4.0)
    raw = pd.DataFrame(
        [
            {
                "tractor_vin": "MBNAA45TRK000001",
                "borrower_name": "Confidential Farmer",
                "phone_number": "+91-9999999999",
                "raw_gps_lat": 18.40,
                "raw_gps_lon": 76.56,
                "dpdp_consent_iot": 1,
                "iot_connected": 1,
                "iot_engine_hrs_per_wk": 22.0,
                "iot_utilization_zscore": -1.2,
                "iot_pto_load_ratio": 0.45,
                "iot_4wk_util_drop_pct": 35.0,
                "iot_idle_streak_days": 12.0,
                "iot_work_hull_ha": 3.1,
                "iot_maintenance_alert": 1,
            },
            {
                "tractor_vin": "MBNAA45TRK000002",
                "borrower_name": "Non-Consented Farmer",
                "phone_number": "+91-8888888888",
                "raw_gps_lat": 19.99,
                "raw_gps_lon": 73.78,
                "dpdp_consent_iot": 0,
                "iot_connected": 1,
                "iot_engine_hrs_per_wk": 30.0,
                "iot_utilization_zscore": 0.2,
                "iot_pto_load_ratio": 0.60,
                "iot_4wk_util_drop_pct": 0.0,
                "iot_idle_streak_days": 2.0,
                "iot_work_hull_ha": 2.5,
                "iot_maintenance_alert": 0,
            },
        ]
    )
    exported = cr.export_digisense_embeddings(raw)
    # Non-consented farmer MUST be blocked by DPDP consent gate
    assert len(exported) == 1
    # Zero forbidden PII columns allowed across boundary
    assert FORBIDDEN_PII_FIELDS.isdisjoint(set(exported.columns))
    assert exported["cleanroom_token"].iloc[0] == tokenize_identity("MBNAA45TRK000001", cr.epoch_salt)


def test_api_health_and_day90_gates():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["real_sentinel2_granules"] > 5000
    assert body["real_era5_daily_records"] > 20000

    ov = client.get("/api/overview").json()
    gates = ov["metrics_report"]["day90_go_no_go_gates"]
    assert all(g["passed"] for g in gates.values())

    # Strict progressive lift: Stage 3 > Stage 2 > Stage 1 > Stage 0
    ab = ov["metrics_report"]["progressive_vertical_ablation"]
    assert ab["stage_3_full_prithvi_fin"]["thin_file_auc"] > ab["stage_2_plus_krishe"]["thin_file_auc"]
    assert ab["stage_2_plus_krishe"]["thin_file_auc"] > ab["stage_1_mmfsl_plus_orbital"]["thin_file_auc"]
    assert ab["stage_1_mmfsl_plus_orbital"]["thin_file_auc"] > ab["stage_0_bureau_only"]["thin_file_auc"]


def test_live_underwriting_modality_dropout_and_latency():
    # Distress scenario vs Healthy scenario must show clear risk separation
    distress_res = client.post(
        "/api/underwrite",
        json={
            "district_id": "MH_LATUR",
            "is_thin_file": True,
            "has_borewell_irrigation": False,
            "ltv_ratio": 0.84,
            "rain_anomaly_override_pct": -48,
            "iot_engine_hrs_per_wk": 10,
            "iot_4wk_util_drop_pct": 60,
            "iot_idle_streak_days": 20,
            "krishe_sowing_delay_days": 25,
            "enable_orbital": True,
            "enable_krishe": True,
            "enable_iot": True,
        },
    ).json()

    healthy_res = client.post(
        "/api/underwrite",
        json={
            "district_id": "MP_INDORE",
            "is_thin_file": True,
            "has_borewell_irrigation": True,
            "ltv_ratio": 0.72,
            "rain_anomaly_override_pct": 12,
            "iot_engine_hrs_per_wk": 36,
            "iot_4wk_util_drop_pct": -5,
            "iot_idle_streak_days": 2,
            "krishe_sowing_delay_days": 3,
            "enable_orbital": True,
            "enable_krishe": True,
            "enable_iot": True,
        },
    ).json()

    assert distress_res["probabilities"]["active_pd_90dpd"] > healthy_res["probabilities"]["active_pd_90dpd"] + 0.15
    assert distress_res["latency_ms"] < 500.0
    assert len(distress_res["rbi_reason_codes"]) >= 2

    # Zero-Silo Day-1 Mode (Krish-e OFF, IoT OFF) must work cleanly via Modality Dropout
    zero_silo_res = client.post(
        "/api/underwrite",
        json={
            "district_id": "MH_LATUR",
            "enable_orbital": True,
            "enable_krishe": False,
            "enable_iot": False,
        },
    )
    assert zero_silo_res.status_code == 200
    assert "Stage 1" in zero_silo_res.json()["active_stage"]


def test_external_b2b_apis_and_dashboard():
    r1 = client.post("/api/v1/prithvi-risk/score", json={"district_id": "MH_LATUR", "rain_anomaly_override_pct": -40})
    assert r1.status_code == 200
    assert r1.json()["parametric_drought_insurance_trigger"] is True

    r2 = client.post("/api/v1/prithvi-mrv/verify", json={"district_id": "MP_INDORE", "plot_area_ha": 5.0})
    assert r2.status_code == 200
    assert r2.json()["mrv_metrics"]["estimated_annual_tco2e"] > 1.0

    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Project <span>PRITHVI-FIN</span>" in r_ui.text
