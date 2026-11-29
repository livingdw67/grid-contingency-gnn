#!/usr/bin/env bash
# References, then the factorial grid (resumable).
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/venvs/gridgnn/bin/activate
export PYTHONUNBUFFERED=1
python scripts/lab_grid.py refs
python scripts/lab_grid.py grid --epochs 15
