#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "${ROOT}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found."
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
# Prefer repo env; fall back to existing "gmt" conda env on your machine
if conda env list | awk '{print $1}' | grep -qx imo-zone-explorer; then
  conda activate imo-zone-explorer
elif conda env list | awk '{print $1}' | grep -qx gmt; then
  conda activate gmt
else
  echo "No conda env found. Create one with:"
  echo "  conda env create -f environment.yml"
  echo "  conda activate imo-zone-explorer"
  exit 1
fi
pip install -q dash plotly 2>/dev/null || true

echo "Starting IMO zone explorer (default: data/sample_imo.csv)."
echo "Full catalog: export IMO_CATALOG_PATH=/path/to/imo_iceland_1994_present.csv"
echo "Or: ./run.sh --catalog /path/to/full.csv"

# Auto-pick port if 8050 is taken (e.g. previous run still open)
PORT=8050
if [[ "$*" != *"--port"* ]]; then
  while lsof -ti :"${PORT}" >/dev/null 2>&1; do
    echo "Port ${PORT} is in use — trying next port …"
    PORT=$((PORT + 1))
    if [[ "${PORT}" -gt 8060 ]]; then
      echo "ERROR: no free port between 8050–8060."
      echo "Stop the old server: kill \$(lsof -ti :8050)"
      exit 1
    fi
  done
  if [[ "${PORT}" != 8050 ]]; then
    echo "Using port ${PORT} instead (close old tab or run: kill \$(lsof -ti :8050))"
  fi
  exec python app.py --port "${PORT}" "$@"
else
  exec python app.py "$@"
fi
