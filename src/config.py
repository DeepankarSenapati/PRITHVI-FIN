"""Core configuration for Project PRITHVI-FIN local prototype.

Covers 16 real Indian agricultural & rural-lending districts across 8 key Mahindra Finance
and Mahindra Farm Equipment states, spanning irrigated, semi-arid, and drought-prone zones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
FRONTEND_DIR = ROOT_DIR / "frontend"

for _d in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DistrictProfile:
    district_id: str
    name: str
    state: str
    lat: float
    lon: float
    agro_zone: str
    primary_kharif: str
    primary_rabi: str
    irrigation_pct: float        # % net sown area irrigated (real baseline proxy)
    soil_type: str
    avg_landholding_ha: float
    mmfsl_aum_share_cr: float    # Illustrative MMFSL rural/tractor exposure (₹ Cr)
    historical_npa_base: float   # Baseline thin-file default propensity proxy


DISTRICTS: List[DistrictProfile] = [
    # Maharashtra — high Mahindra tractor + MMFSL density, contrasts irrigated vs. drought-prone Marathwada
    DistrictProfile("MH_NASHIK", "Nashik", "Maharashtra", 19.9975, 73.7898, "Western Ghats & Plateau", "Soybean/Onion", "Wheat/Grapes", 0.42, "Black Cotton", 1.8, 3850.0, 0.085),
    DistrictProfile("MH_LATUR", "Latur", "Maharashtra", 18.4088, 76.5604, "Marathwada Drought Belt", "Soybean/Tur", "Rabi Sorghum/Gram", 0.16, "Medium Black", 2.1, 2400.0, 0.145),
    DistrictProfile("MH_AHMEDNAGAR", "Ahmednagar", "Maharashtra", 19.0948, 74.7480, "Scarcity Zone", "Sugarcane/Bajra", "Wheat/Onion", 0.34, "Black Loam", 1.7, 3600.0, 0.105),
    DistrictProfile("MH_YAVATMAL", "Yavatmal", "Maharashtra", 20.3888, 78.1204, "Vidarbha Rainfed", "Cotton/Soybean", "Gram/Wheat", 0.14, "Deep Black", 2.4, 2150.0, 0.155),

    # Madhya Pradesh — India's #1 tractor growth belt (Soybean + Wheat)
    DistrictProfile("MP_INDORE", "Indore", "Madhya Pradesh", 22.7196, 75.8577, "Malwa Plateau", "Soybean", "Wheat/Gram", 0.62, "Deep Black", 2.8, 4100.0, 0.072),
    DistrictProfile("MP_UJJAIN", "Ujjain", "Madhya Pradesh", 23.1765, 75.7885, "Malwa Plateau", "Soybean/Maize", "Wheat/Garlic", 0.58, "Black Clay", 2.9, 3450.0, 0.080),
    DistrictProfile("MP_VIDISHA", "Vidisha", "Madhya Pradesh", 23.5251, 77.8081, "Vindhya Plateau", "Soybean/Paddy", "Wheat/Gram", 0.48, "Medium Black", 3.1, 2750.0, 0.095),

    # Uttar Pradesh — massive rural/tractor + thin-file volume
    DistrictProfile("UP_LUCKNOW", "Lucknow", "Uttar Pradesh", 26.8467, 80.9462, "Central Gangetic Plain", "Paddy/Sugarcane", "Wheat/Potato", 0.78, "Alluvial", 1.1, 4300.0, 0.078),
    DistrictProfile("UP_BAREILLY", "Bareilly", "Uttar Pradesh", 28.3670, 79.4304, "Rohilkhand Plain", "Paddy/Sugarcane", "Wheat/Mustard", 0.84, "Alluvial", 1.3, 3550.0, 0.070),
    DistrictProfile("UP_JHANSI", "Jhansi", "Uttar Pradesh", 25.4484, 78.5685, "Bundelkhand Semi-Arid", "Sesame/Urad", "Wheat/Gram", 0.28, "Red-Black Mix", 2.0, 2050.0, 0.138),

    # Punjab — high mechanization, high irrigation stability
    DistrictProfile("PB_LUDHIANA", "Ludhiana", "Punjab", 30.9010, 75.8573, "Trans-Gangetic Irrigated", "Paddy", "Wheat", 0.98, "Alluvial Loam", 3.9, 4600.0, 0.042),
    DistrictProfile("PB_BATHINDA", "Bathinda", "Punjab", 30.2110, 74.9455, "South-West Cotton Belt", "Cotton/Paddy", "Wheat/Mustard", 0.94, "Sandy Alluvial", 4.2, 3200.0, 0.062),

    # Gujarat & Rajasthan — cash crops + high monsoon variability
    DistrictProfile("GJ_RAJKOT", "Rajkot", "Gujarat", 22.3039, 70.8022, "Saurashtra Semi-Arid", "Groundnut/Cotton", "Wheat/Cumin", 0.46, "Medium Black", 2.7, 3700.0, 0.088),
    DistrictProfile("RJ_KOTA", "Kota", "Rajasthan", 25.2138, 75.8648, "Hadoti Canal Belt", "Soybean/Paddy", "Wheat/Mustard", 0.68, "Clay Loam", 2.5, 2900.0, 0.082),

    # South India — Deltaic & Commercial Agri
    DistrictProfile("TN_THANJAVUR", "Thanjavur", "Tamil Nadu", 10.7870, 79.1378, "Cauvery Delta", "Paddy (Kuruvai)", "Paddy (Samba)/Pulses", 0.86, "Deltaic Alluvial", 1.2, 3100.0, 0.068),
    DistrictProfile("AP_GUNTUR", "Guntur", "Andhra Pradesh", 16.3067, 80.4365, "Coastal Krishna Belt", "Cotton/Chilli", "Paddy/Maize", 0.64, "Black Cotton", 1.6, 3350.0, 0.084),
]

DISTRICT_BY_ID: Dict[str, DistrictProfile] = {d.district_id: d for d in DISTRICTS}

# Temporal window for real historical public data ingestion (4 full agricultural years)
DATA_START_DATE = "2022-01-01"
DATA_END_DATE = "2025-12-31"

# Strict Out-of-Time split (zero future leakage)
TRAIN_CUTOFF_DATE = "2024-06-30"   # Originations / observation windows <= Jun 2024 in Train
TEST_START_DATE = "2024-07-01"     # Unseen Kharif 2024 + Rabi 2024-25 + Kharif 2025 in Out-of-Time Test

# Mahindra Group macro scale parameters (from verified FY26 dossier)
MMFSL_TOTAL_AUM_CR = 134096.0
MMFSL_ADDRESSABLE_RURAL_AUM_CR = 65000.0
MMFSL_CUSTOMERS_MILLIONS = 12.0
RANDOM_SEED = 42
