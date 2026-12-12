"""PyTorch Multimodal Cross-Attention Spatiotemporal Fusion Model (PrithviFinMultimodalNet).

Architecture mirrors the Project PRITHVI-FIN frontier design at local Apple Silicon scale:
  - 4 dedicated modality tokenizers (Financial, Orbital/Climate, Krish-e Agronomy, DiGiSENSE IoT)
  - Learned [MISSING_MODALITY] embeddings + Modality-Dropout training so ONE model gracefully
    handles Stage 0, Stage 1 (MMFSL-only + public satellite), Stage 2 (+Krish-e), and Stage 3 (Full).
  - Multi-Head Cross-Modal Self-Attention over [CLS, Financial, Orbital, Agronomy, Telemetry]
    returning interpretable per-borrower modality attention weights.
  - Multi-task heads:
      (1) 90+ DPD Default Probability (Underwriting & Early Distress)
      (2) Carbon Sequestration Estimate tCO2e/ha/yr (PrithviMRV)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

FINANCIAL_COLS: List[str] = [
    "is_thin_file",
    "borrower_age",
    "loan_amount_inr",
    "ltv_ratio",
    "tenure_months",
    "prior_emi_bounces_6m",
    "bureau_score",
    "bureau_missing_flag",
    "declared_land_ha",
    "has_borewell_irrigation",
    "vintage_months",
    "district_irrigation_pct",
    "district_npa_base",
]

ORBITAL_COLS: List[str] = [
    "rain_mm",
    "rain_3m_mm",
    "rain_3m_anomaly_pct",
    "temp_max_mean",
    "et0_mm",
    "water_balance_mm",
    "soil_moisture_top",
    "soil_moisture_root",
    "soil_moisture_zscore",
    "soil_moisture_delta2",
    "heat_stress_days",
    "heavy_rain_days",
    "s2_cloud_cover_mean",
    "s2_veg_pct_clear",
    "s2_bare_soil_pct",
    "s2_water_pct",
    "s2_veg_zscore",
    "all_weather_orbital_index",
    "orbital_3m_trend",
    "sar_fallback_active",
]

AGRONOMY_COLS: List[str] = [
    "krishe_sowing_delay_days",
    "krishe_soil_health_score",
    "krishe_crop_diversity_idx",
    "krishe_yield_gap_pct",
    "krishe_input_adherence",
]

TELEMETRY_COLS: List[str] = [
    "iot_engine_hrs_per_wk",
    "iot_utilization_zscore",
    "iot_pto_load_ratio",
    "iot_4wk_util_drop_pct",
    "iot_idle_streak_days",
    "iot_work_hull_ha",
    "iot_maintenance_alert",
]


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 48, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrithviFinMultimodalNet(nn.Module):
    """Cross-Attention Multimodal Fusion Network with Modality Dropout."""

    def __init__(
        self,
        fin_dim: int = len(FINANCIAL_COLS),
        orb_dim: int = len(ORBITAL_COLS),
        agr_dim: int = len(AGRONOMY_COLS),
        iot_dim: int = len(TELEMETRY_COLS),
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model

        self.fin_enc = ModalityEncoder(fin_dim, d_model, dropout)
        self.orb_enc = ModalityEncoder(orb_dim, d_model, dropout)
        self.agr_enc = ModalityEncoder(agr_dim, d_model, dropout)
        self.iot_enc = ModalityEncoder(iot_dim, d_model, dropout)

        # Learned tokens: [CLS] + learned [MISSING] token per optional modality + modality type embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.missing_orb = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.missing_agr = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.missing_iot = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.mod_type_emb = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)

        # Two explicit attention blocks so we can inspect CLS cross-attention weights cleanly
        self.attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm4 = nn.LayerNorm(d_model)

        # Multi-task prediction heads
        self.pd_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.mrv_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x_fin: torch.Tensor,
        x_orb: torch.Tensor,
        x_agr: torch.Tensor,
        x_iot: torch.Tensor,
        mask_orb: torch.Tensor,
        mask_agr: torch.Tensor,
        mask_iot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (pd_logits, mrv_pred, cls_to_modality_attention [B, 4])."""
        bsz = x_fin.shape[0]
        t_fin = self.fin_enc(x_fin)
        t_orb = torch.where(mask_orb.unsqueeze(-1) > 0.5, self.orb_enc(x_orb), self.missing_orb.expand(bsz, -1))
        t_agr = torch.where(mask_agr.unsqueeze(-1) > 0.5, self.agr_enc(x_agr), self.missing_agr.expand(bsz, -1))
        t_iot = torch.where(mask_iot.unsqueeze(-1) > 0.5, self.iot_enc(x_iot), self.missing_iot.expand(bsz, -1))

        cls = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.stack([t_fin, t_orb, t_agr, t_iot], dim=1)  # [B, 4, D]
        seq = torch.cat([cls, tokens], dim=1) + self.mod_type_emb  # [B, 5, D]

        # Key padding mask: False means attend, True means mask out missing modality
        # Keep CLS and Financial always unmasked
        pad_mask = torch.stack(
            [
                torch.zeros(bsz, dtype=torch.bool, device=x_fin.device),
                torch.zeros(bsz, dtype=torch.bool, device=x_fin.device),
                mask_orb < 0.5,
                mask_agr < 0.5,
                mask_iot < 0.5,
            ],
            dim=1,
        )

        h1, _ = self.attn1(seq, seq, seq, key_padding_mask=pad_mask, need_weights=False)
        seq = self.norm1(seq + h1)
        seq = self.norm2(seq + self.ffn1(seq))

        h2, attn_weights = self.attn2(seq, seq, seq, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=True)
        seq = self.norm3(seq + h2)
        seq = self.norm4(seq + self.ffn2(seq))

        cls_out = seq[:, 0, :]
        # Masked mean pooling over present modality tokens
        present = (~pad_mask[:, 1:]).float().unsqueeze(-1)  # [B, 4, 1]
        pooled = (seq[:, 1:, :] * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)

        pd_logit = self.pd_head(torch.cat([cls_out, pooled], dim=-1)).squeeze(-1)
        mrv_pred = self.mrv_head(pooled).squeeze(-1)

        # Extract CLS attention over the 4 modalities [Financial, Orbital, Agronomy, Telemetry], renormalized
        mod_attn = attn_weights[:, 0, 1:5]
        mod_attn = mod_attn / mod_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return pd_logit, mrv_pred, mod_attn


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def standardize_modality(
    train_arr: np.ndarray,
    *other_arrs: np.ndarray,
) -> Tuple[Dict[str, List[float]], List[np.ndarray]]:
    """NaN-safe z-score standardization fit strictly on training rows (zero leakage)."""
    means = np.nanmean(train_arr, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    stds = np.nanstd(train_arr, axis=0)
    stds = np.where((np.isnan(stds)) | (stds < 1e-6), 1.0, stds)

    def _transform(a: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(a), means, a)
        return np.clip((filled - means) / stds, -6.0, 6.0).astype(np.float32)

    transformed = [_transform(train_arr)] + [_transform(o) for o in other_arrs]
    stats = {"mean": means.tolist(), "std": stds.tolist()}
    return stats, transformed
