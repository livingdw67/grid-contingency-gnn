#!/usr/bin/env bash
# One-time setup of the GPU training environment inside WSL (Ubuntu 24.04).
#   wsl -d Ubuntu-24.04 -- bash /mnt/c/Users/<you>/Repos/grid-contingency-gnn/scripts/setup_wsl.sh
# Creates ~/venvs/gridgnn with CUDA 12.8 PyTorch (needed for RTX 50-series GPUs) and PyG.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"

if ! python3 -m venv --help >/dev/null 2>&1 || ! dpkg -s python3.12-venv >/dev/null 2>&1; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-venv python3-pip >/dev/null
fi

python3 -m venv ~/venvs/gridgnn
source ~/venvs/gridgnn/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install --quiet -r "$REPO/requirements-train.txt"
python -m pip install --quiet --no-deps -e "$REPO"
python - <<'EOF'
import torch, torch_geometric, xgboost
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("pyg", torch_geometric.__version__, "xgboost", xgboost.__version__)
x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) != 0)
EOF
