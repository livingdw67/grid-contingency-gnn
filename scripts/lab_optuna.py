"""Optuna study for the GNN lab: two objectives on the lab's cross-validation (resumable).

    python scripts/lab_optuna.py --trials 20

Objectives are the pooled unseen-outage MAE (minimise) and F2 (maximise) over the 3 folds. Every value
it tries comes from lab.OPTIONS, the same lists the app's widgets offer, and every trial's full result is
saved to results/lab/runs, so "Load Optuna's best" in the app always lands on a computed configuration.
Physics input stays on (the factorial grid shows what it does). The sampler's seed is the number of
trials already in the study, so resuming after a battery stop doesn't replay earlier start-up trials.
Writes results/lab/optuna_lab.json (trials, Pareto front, the chosen trial, parameter importance).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import lab  # noqa: E402
from gridgnn.data import Dataset  # noqa: E402
from gridgnn.metrics import select_trial  # noqa: E402

STORAGE = f"sqlite:///{ROOT / 'results' / 'lab' / 'optuna_lab.db'}"
SEARCHED = ["graph", "conv", "layers", "hidden", "dropout", "lr", "hot_weight", "huber_delta"]


def suggest(trial) -> dict:
    o = lab.OPTIONS
    cfg = {k: trial.suggest_categorical(k, o[k]) for k in SEARCHED}
    cfg["virtual_node"] = trial.suggest_categorical("virtual_node", [False, True])
    if cfg["conv"] in lab.ATTENTION:
        cfg["heads"] = trial.suggest_categorical("heads", o["heads"])
    if cfg["conv"] in lab.AGGREGATING:
        cfg["aggr"] = trial.suggest_categorical("aggr", o["aggr"])
    return lab.normalize(cfg)


def export(study, path: Path):
    pareto = {t.number for t in study.best_trials}
    trials = [{"number": t.number, "state": t.state.name, "mae": t.values[0] if t.values else None,
               "f2": t.values[1] if t.values else None, "pareto": t.number in pareto, "params": t.params,
               **t.user_attrs} for t in study.trials]
    done = [t for t in trials if t["state"] == "COMPLETE"]
    out = {"n_trials": len(trials), "trials": trials}
    if done:
        chosen = select_trial(trials)
        out.update(chosen=chosen["number"], chosen_key=chosen["key"], chosen_config=chosen["config"])
    if len(done) >= 4:
        try:
            imp = optuna.importance.get_param_importances(study, target=lambda t: t.values[0])
            out["importance_mae"] = {k: float(v) for k, v in imp.items()}
        except Exception as e:   # needs enough variety in the finished trials
            out["importance_error"] = str(e)
    path.write_bytes(json.dumps(out, indent=1).encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    ds = Dataset.load()
    folds = lab.load_folds()
    from gridgnn.gnn import GNNConfig
    known = lab.load_results()
    cache = {}

    study = optuna.create_study(study_name="lab", storage=STORAGE, load_if_exists=True,
                                directions=["minimize", "maximize"])
    study.sampler = optuna.samplers.TPESampler(seed=len(study.trials), multivariate=True, group=True,
                                               n_startup_trials=8)
    out_path = lab.LAB_DIR / "optuna_lab.json"

    def objective(trial):
        cfg = suggest(trial)
        key = lab.config_key(cfg)
        trial.set_user_attr("key", key)
        trial.set_user_attr("config", cfg)
        if key in known:   # already cross-validated (grid cell or an earlier trial): reuse, don't retrain
            res = known[key]
        else:
            res, preds = lab.cv_gnn(GNNConfig(**cfg), ds, folds, cache)
            lab.save_result(res, preds)
            known[key] = res
        trial.set_user_attr("seconds", res["seconds"])
        trial.set_user_attr("seen_mae", res["seen"]["mae"])
        print(f"trial {trial.number}: MAE {res['unseen']['mae']:.3f}  F2 {res['unseen']['f2']:.3f}  "
              f"{cfg['graph']} {cfg['conv']} L{cfg['layers']} h{cfg['hidden']} vn={cfg['virtual_node']}  "
              f"{res['seconds']:.0f}s", flush=True)
        return res["unseen"]["mae"], res["unseen"]["f2"]

    remaining = args.trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining,
                       callbacks=[lambda s, t: export(s, out_path)])
    export(study, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
