"""Vertical Silo Opportunity Cost & Win-Win-Win P&L Calculator for Mahindra Group.

Directly translates audited out-of-time model performance (Stage 0 -> Stage 1 -> Stage 2 -> Stage 3)
into realistic, CRO-defensible annual ₹ Crore P&L impact for EVERY Mahindra vertical so BU leadership sees:
  1. Unilateral Day-1 ROI for MMFSL (Stage 1: ZERO cross-BU data needed!)
  2. Exact ₹ Crore 'Silo Penalty' left on the table if Farm/DiGiSENSE & Krish-e stay isolated
  3. Direct P&L upside for Farm Equipment (service/retention) & Krish-e (zero-CAC acquisition)
"""

from __future__ import annotations

from typing import Any, Dict

from src.config import MMFSL_ADDRESSABLE_RURAL_AUM_CR


def compute_vertical_business_case(
    stage_metrics: Dict[str, Dict[str, Any]],
    *,
    addressable_aum_cr: float = MMFSL_ADDRESSABLE_RURAL_AUM_CR,
    baseline_credit_cost_bps: float = 210.0,   # ~2.10% annual rural/tractor credit cost proxy
    iot_penetration_pct: float = 0.55,
    krishe_penetration_pct: float = 0.52,
    avg_thin_file_spread_pct: float = 0.036,
) -> Dict[str, Any]:
    """Compute audited ₹ Cr annual P&L impact across Stages 0 -> 1 -> 2 -> 3 & per Mahindra BU."""
    base_gini = float(stage_metrics["stage_0_bureau_only"]["thin_file_gini"])

    stages_pnl = {}
    for key, label, bu_req in [
        ("stage_0_bureau_only", "Stage 0: Bureau Baseline (Status Quo)", "MMFSL Only (Current)"),
        ("stage_1_mmfsl_plus_orbital", "Stage 1: MMFSL + Public Satellite/Climate", "ZERO Cross-BU Data Needed!"),
        ("stage_2_plus_krishe", "Stage 2: + Krish-e Agronomy Clean-Room", "MMFSL + Krish-e"),
        ("stage_3_full_prithvi_fin", "Stage 3: Full 4-Layer (+ DiGiSENSE IoT)", "MMFSL + Krish-e + Farm IoT"),
    ]:
        m = stage_metrics[key]
        delta_gini = max(0.0, float(m["thin_file_gini"]) - base_gini)
        gini_rel_lift = (delta_gini / max(base_gini, 0.05)) * 100.0
        lead_days = float(m.get("avg_early_warning_lead_days", 0.0))

        # CRO-defensible translation scaled by absolute Gini points gained + early warning lead time
        # Example: +0.30 Gini & 80d lead -> ~33 bps credit cost saved (~15.7% reduction on 210 bps baseline)
        if key == "stage_0_bureau_only":
            bps_saved = 0.0
            approval_expansion_pct = 0.0
            collection_opex_cr = 0.0
        else:
            lead_bonus_frac = max(0.0, (lead_days - 30.0) / 100.0) * 0.06
            credit_cost_reduction_frac = min(0.20, 0.42 * delta_gini + lead_bonus_frac)
            bps_saved = round(baseline_credit_cost_bps * credit_cost_reduction_frac, 1)
            approval_expansion_pct = min(0.075, 0.21 * delta_gini)
            collection_opex_cr = round(
                (14.0 + 30.0 * min(1.0, max(0.0, (lead_days - 20.0) / 65.0))) * min(1.0, delta_gini / 0.28),
                1,
            )

        mmfsl_npa_savings_cr = round(addressable_aum_cr * (bps_saved / 10000.0), 1)
        mmfsl_growth_nii_cr = round(addressable_aum_cr * 0.45 * approval_expansion_pct * avg_thin_file_spread_pct, 1)

        # Win-Win-Win Vertical Upside for Farm Equipment (DiGiSENSE) & Krish-e
        farm_service_retention_cr = (
            round(64.0 * iot_penetration_pct, 1)
            if key == "stage_3_full_prithvi_fin"
            else 0.0
        )
        krishe_advisory_revenue_cr = (
            round(48.0 * krishe_penetration_pct * (1.0 if key == "stage_3_full_prithvi_fin" else 0.72), 1)
            if key in ("stage_2_plus_krishe", "stage_3_full_prithvi_fin")
            else 0.0
        )

        mmfsl_total = round(mmfsl_npa_savings_cr + mmfsl_growth_nii_cr + collection_opex_cr, 1)
        group_total = round(mmfsl_total + farm_service_retention_cr + krishe_advisory_revenue_cr, 1)

        stages_pnl[key] = {
            "label": label,
            "cross_bu_requirement": bu_req,
            "thin_file_auc": m["thin_file_auc"],
            "thin_file_gini": m["thin_file_gini"],
            "delta_gini_pts": round(delta_gini, 4),
            "thin_file_gini_lift_pct": round(gini_rel_lift, 1),
            "avg_lead_days": round(lead_days, 1),
            "credit_cost_bps_saved": bps_saved,
            "mmfsl_npa_savings_cr": mmfsl_npa_savings_cr,
            "mmfsl_thin_file_nii_cr": mmfsl_growth_nii_cr,
            "mmfsl_collection_opex_cr": collection_opex_cr,
            "mmfsl_total_cr": mmfsl_total,
            "farm_digisense_upside_cr": farm_service_retention_cr,
            "krishe_advisory_upside_cr": krishe_advisory_revenue_cr,
            "mahindra_group_total_cr": group_total,
        }

    s1_total = stages_pnl["stage_1_mmfsl_plus_orbital"]["mahindra_group_total_cr"]
    s3_total = stages_pnl["stage_3_full_prithvi_fin"]["mahindra_group_total_cr"]
    silo_penalty_cr = round(max(0.0, s3_total - s1_total), 1)

    return {
        "assumptions": {
            "addressable_rural_aum_cr": addressable_aum_cr,
            "baseline_credit_cost_bps": baseline_credit_cost_bps,
            "iot_penetration_pct": round(iot_penetration_pct * 100.0, 1),
            "krishe_penetration_pct": round(krishe_penetration_pct * 100.0, 1),
            "poc_90day_cost_cr": 0.12,  # ₹12 Lakhs midpoint
        },
        "stages": stages_pnl,
        "headline_takeaways": {
            "unilateral_day1_mmfsl_value_cr": s1_total,
            "full_4layer_group_value_cr": s3_total,
            "annual_cost_of_vertical_silos_cr": silo_penalty_cr,
            "farm_bu_annual_incentive_cr": stages_pnl["stage_3_full_prithvi_fin"]["farm_digisense_upside_cr"],
            "krishe_bu_annual_incentive_cr": stages_pnl["stage_3_full_prithvi_fin"]["krishe_advisory_upside_cr"],
            "poc_payback_days_at_10pct_capture": max(
                1, round((0.12 / max(s1_total * 0.10, 0.1)) * 365.0, 1)
            ),
        },
    }
