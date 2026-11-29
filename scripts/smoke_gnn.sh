#!/usr/bin/env bash
# Two epochs of every layer type on 2,000 training cases: catches shape and API errors fast.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/venvs/gridgnn/bin/activate
GRAPH="${1:-homo}"
for c in gcn sage gat gatv2 gine transformer; do
  python scripts/train_gnn.py --name "smoke_${GRAPH}_$c" --graph "$GRAPH" --conv "$c" --layers 4 --hidden 64 --epochs 2 \
    --train_limit 2000 --out results/smoke 2>&1 | grep -E "params|val:|epoch|Error|error|Traceback" || true
done
