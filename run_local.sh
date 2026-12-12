#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[PRITHVI-FIN] Creating local Python virtual environment..."
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi

if [ ! -f "data/processed/district_monthly_orbital_climate.csv" ]; then
  echo "[PRITHVI-FIN] Fetching real public Sentinel-2 & ERA5-Land data..."
  PYTHONPATH=. python3 src/data/fetch_real_public_data.py
fi

if [ ! -f "models/prithvi_fin_artifacts.joblib" ]; then
  echo "[PRITHVI-FIN] Building grounded dataset & training PyTorch Cross-Attention Fusion..."
  PYTHONPATH=. python3 src/data/build_grounded_dataset.py
  PYTHONPATH=. python3 src/models/train_and_evaluate.py
fi

echo ""
echo "=========================================================================="
echo "  Project PRITHVI-FIN — Local Executive Command Center"
echo "  Dashboard:  http://127.0.0.1:8000"
echo "  Swagger UI: http://127.0.0.1:8000/docs"
echo "=========================================================================="
echo ""
PYTHONPATH=. uvicorn src.api.app:app --host 127.0.0.1 --port 8000
