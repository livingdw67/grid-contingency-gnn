#!/usr/bin/env bash
# Run a command in the WSL training venv from the repo root:
#   wsl -d Ubuntu-24.04 -- bash scripts/wsl.sh python scripts/train_gnn.py --name test
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/venvs/gridgnn/bin/activate
export PYTHONUNBUFFERED=1
exec "$@"
