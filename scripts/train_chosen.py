"""Train the configuration a search chose (DESIGN.md selection rule) with several seeds.

    python scripts/train_chosen.py --study results/optuna_gnn_physics.json --seeds 0 1 2

Runs are named <prefix>_s<seed>, which is what scripts/evaluate.py groups on. A seed whose run already
has predictions is skipped, so the script can be rerun after an interruption.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prefix_of(cfg: dict) -> str:
    tag = "phys" if cfg.get("physics") else "plain"
    return f"{tag}_{cfg['graph']}_{cfg['conv']}_L{cfg['layers']}_h{cfg['hidden']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=str(ROOT / "results" / "optuna_gnn_physics.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    args = ap.parse_args()

    study = json.loads(Path(args.study).read_text())
    cfg = dict(study["chosen_config"])
    prefix = prefix_of(cfg)
    print(f"chosen trial {study['chosen']}: {prefix}  {cfg}")
    for seed in args.seeds:
        name = f"{prefix}_s{seed}"
        if (Path(args.out) / name / "predictions.npz").exists():
            print(f"{name}: already trained, skipping")
            continue
        cfg["seed"] = seed
        cmd = [sys.executable, str(ROOT / "scripts" / "train_gnn.py"), "--name", name, "--out", args.out]
        for k, v in cfg.items():
            cmd += [f"--{k}", str(v)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(f"done: evaluate with  python scripts/evaluate.py --gnn {prefix} ...")


if __name__ == "__main__":
    main()
