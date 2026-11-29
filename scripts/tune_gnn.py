"""Two-objective Optuna search over the GNN design space, scored on validation (unseen outages).

    python scripts/tune_gnn.py --trials 30 --epochs 20

Objectives: validation MAE of post-contingency loading (minimise) and validation F2 for overload
detection (maximise). Searches the architecture as well as the optimiser: graph type (homogeneous or
heterogeneous), layer type, depth, width, attention heads, neighbourhood aggregation, the virtual node,
dropout, learning rate, weight decay, batch size, Huber delta and the near-limit loss weight.

The final configuration is picked by the rule in DESIGN.md: among completed trials, the highest
validation F2 whose validation MAE is within 5% of the best. Each trial's training time is recorded for
the accuracy-versus-cost chart. Writes results/optuna_gnn.json (and an SQLite study you can resume).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import metrics  # noqa: E402
from gridgnn.data import TRAIN, VAL, Dataset  # noqa: E402
from gridgnn.gnn import CONVS, GNNConfig, GridTensors, param_count  # noqa: E402
from gridgnn.train import predict, train  # noqa: E402

MAE_SLACK = 1.05   # selection rule: within 5% of the best validation MAE


def suggest(trial, epochs, physics) -> GNNConfig:
    conv = trial.suggest_categorical("conv", CONVS)
    cfg = GNNConfig(
        physics=physics,
        graph=trial.suggest_categorical("graph", ["homo", "hetero"]),
        conv=conv,
        layers=trial.suggest_int("layers", 2, 10),
        hidden=trial.suggest_categorical("hidden", [64, 128, 192]),
        virtual_node=trial.suggest_categorical("virtual_node", [True, False]),
        dropout=trial.suggest_float("dropout", 0.0, 0.2),
        lr=trial.suggest_float("lr", 2e-4, 2e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
        huber_delta=trial.suggest_float("huber_delta", 0.05, 2.0, log=True),
        hot_weight=trial.suggest_categorical("hot_weight", [0.0, 1.0, 3.0, 10.0, 30.0]),
        epochs=epochs,
    )
    if conv in ("gat", "gatv2", "transformer"):
        cfg.heads = trial.suggest_categorical("heads", [2, 4, 8])
    if conv in ("sage", "gine"):
        cfg.aggr = trial.suggest_categorical("aggr", ["add", "mean", "max"])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "gen" / "case118_s300_seed0.npz"))
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--physics", action="store_true", help="DC-change input, AC residual target")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--timeout_minutes", type=float, default=330)
    ap.add_argument("--out", default=str(ROOT / "results" / "optuna_gnn.json"))
    ap.add_argument("--storage", default=f"sqlite:///{ROOT / 'results' / 'optuna_gnn.db'}")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset.load(args.data)
    gt = GridTensors(ds, device, physics=args.physics)
    tr, va = ds.cases(TRAIN), ds.cases(VAL)
    gt.fit_norm(torch.as_tensor(tr, device=device))
    val_true = np.where(ds.scored(va), ds["post_loading"][va], np.nan)
    m = ~np.isnan(val_true)

    def objective(trial):
        cfg = suggest(trial, args.epochs, args.physics)
        trial.set_user_attr("config", cfg.to_dict())
        t0 = time.time()
        model, info = train(cfg, gt, tr, va, val_true, patience=6, log=lambda *_: None)
        p = predict(model, gt, va)[m]
        thr = metrics.best_threshold(p, val_true[m])
        sc = metrics.summary(p, val_true[m], thr)
        trial.set_user_attr("seconds", time.time() - t0)
        trial.set_user_attr("n_params", param_count(model))
        trial.set_user_attr("best_epoch", info["best_epoch"])
        trial.set_user_attr("val", sc)
        trial.set_user_attr("curve", [round(h["val_mae"], 4) for h in info["history"]])
        print(f"trial {trial.number}: MAE {sc['mae']:.3f}  F2 {sc['f2']:.3f}  {cfg.graph} {cfg.conv} "
              f"L{cfg.layers} h{cfg.hidden} vn={cfg.virtual_node} hot={cfg.hot_weight}  "
              f"{time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
        return sc["mae"], sc["f2"]

    study = optuna.create_study(
        study_name="gnn_mae_f2", storage=args.storage, load_if_exists=True, directions=["minimize", "maximize"],
        sampler=optuna.samplers.TPESampler(seed=0, multivariate=True, group=True, n_startup_trials=10),
    )
    remaining = args.trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, timeout=args.timeout_minutes * 60,
                       catch=(torch.cuda.OutOfMemoryError,))

    pareto = {t.number for t in study.best_trials}
    trials = [{"number": t.number, "state": t.state.name,
               "mae": t.values[0] if t.values else None, "f2": t.values[1] if t.values else None,
               "pareto": t.number in pareto, "params": t.params, **t.user_attrs} for t in study.trials]
    chosen = metrics.select_trial(trials, MAE_SLACK)
    out = {"objectives": ["val_mae (min)", "val_f2 (max)"],
           "selection_rule": f"highest val F2 among trials within {MAE_SLACK:.2f}x the best val MAE",
           "chosen": chosen["number"], "chosen_config": chosen["config"], "epochs": args.epochs,
           "trials": trials}
    Path(args.out).write_bytes(json.dumps(out, indent=1).encode())
    print(f"chosen trial {chosen['number']}: MAE {chosen['mae']:.3f}  F2 {chosen['f2']:.3f}  {chosen['config']}")


if __name__ == "__main__":
    main()
