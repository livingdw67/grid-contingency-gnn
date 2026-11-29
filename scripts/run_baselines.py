"""Baselines: no change, DC power flow, and XGBoost with NetworkX graph features (Optuna-tuned on validation).

    python scripts/run_baselines.py --trials 30

Writes results/runs/<baseline>/predictions.npz in the same format as the GNN runs. Test metrics are left
to scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import metrics  # noqa: E402
from gridgnn.data import EVAL_SETS, TRAIN, VAL, Dataset  # noqa: E402
from gridgnn.tabular import COLS, PHYSICS_COLS, build_rows, topo_cache  # noqa: E402


def to_matrix(ds, cases, case_of, br_of, post_pred):
    pos = {c: i for i, c in enumerate(cases)}
    out = np.full((len(cases), ds.n_branch), np.nan, np.float32)
    out[[pos[c] for c in case_of], br_of] = post_pred
    return out


def save(name, preds, val_true, info, out_root):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz",
                        **{k: (v.astype(np.float32) if k.endswith("_pred") else v) for k, v in preds.items()})
    vp = preds["val_pred"]
    m = ~np.isnan(val_true)
    thr = metrics.best_threshold(vp[m], val_true[m])
    val = metrics.summary(vp[m], val_true[m], thr)
    (out / "run.json").write_bytes(json.dumps({"name": name, "val": val, **info}, indent=1).encode())
    print(f"{name:>14}: val MAE {val['mae']:.3f}  F2 {val['f2']:.3f}  recall {val['recall']:.3f}  "
          f"precision {val['precision']:.3f}  thr {thr:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "gen" / "case118_s300_seed0.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tune_rows", type=int, default=1_500_000, help="training rows per Optuna trial")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--name", default="xgb_graph_features")
    ap.add_argument("--nthread", type=int, default=16)
    ap.add_argument("--physics", action="store_true", help="DC-change features, AC residual target")
    ap.add_argument("--skip_xgb", action="store_true", help="only the simple baselines")
    args = ap.parse_args()
    out_root = Path(args.out)

    ds = Dataset.load(args.data)
    va = ds.cases(VAL)
    val_true = np.where(ds.scored(va), ds["post_loading"][va], np.nan)
    sets = {name: ds.cases(sid) for name, sid in EVAL_SETS.items()}

    # 1. no change, 2. DC power flow on its own, 3. DC change added to the AC base case (how operators use it)
    def simple(name, c):
        pre = ds.pre_loading(c)
        if name == "no_change":
            return pre
        if name == "dc_power_flow":
            return ds["dc_loading"][c]
        return pre + ds["dc_loading"][c] - ds["dc_pre_loading"][ds["case_scenario"][c]]

    for name in ("no_change", "dc_power_flow", "dc_change"):
        preds = {}
        for s, c in sets.items():
            preds[f"{s}_cases"] = c
            preds[f"{s}_pred"] = np.where(ds.scored(c), simple(name, c), np.nan).astype(np.float32)
        save(name, preds, val_true, {"model": name}, out_root)
    if args.skip_xgb:
        return

    # 3. XGBoost
    import optuna
    import xgboost as xgb

    t0 = time.time()
    all_cases = np.concatenate([ds.cases(TRAIN)] + list(sets.values()))
    cache = topo_cache(ds, all_cases, workers=args.workers, path=ROOT / "data" / "gen" / "topo_cache.npz")
    print(f"topology features for {len(cache)} outage sets: {time.time() - t0:.0f}s")
    cols = COLS + (PHYSICS_COLS if args.physics else [])
    Xtr, ytr, _, _, base_tr = build_rows(ds, ds.cases(TRAIN), cache, args.physics)
    Xva, yva, cva, bva, base_va = build_rows(ds, va, cache, args.physics)
    print(f"rows: train {len(ytr):,}  val {len(yva):,}  ({time.time() - t0:.0f}s)")

    rng = np.random.default_rng(0)
    sub = rng.choice(len(ytr), min(args.tune_rows, len(ytr)), replace=False)
    post_tr = ytr + base_tr
    hot_tr = post_tr >= 90                       # same near-limit weighting the GNN search can use
    dva = xgb.DMatrix(Xva, label=yva, feature_names=cols)
    val_post = base_va + yva
    hot_choices = [0.0, 1.0, 3.0, 10.0, 30.0]
    dtr_sub = {hw: xgb.DMatrix(Xtr[sub], label=ytr[sub], weight=1.0 + hw * hot_tr[sub], feature_names=cols)
               for hw in hot_choices}

    def params_of(trial):
        return {
            "objective": "reg:pseudohubererror", "huber_slope": trial.suggest_float("huber_slope", 0.5, 10, log=True),
            "eval_metric": "mae", "tree_method": "hist", "device": args.device,
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "eta": trial.suggest_float("eta", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 200, log=True),
            "lambda": trial.suggest_float("lambda", 1e-3, 10, log=True),
            "max_bin": trial.suggest_categorical("max_bin", [256, 512]),
            **({"nthread": args.nthread} if args.device == "cpu" else {}),
        }

    def objective(trial):
        p = params_of(trial)
        hw = trial.suggest_categorical("hot_weight", hot_choices)
        t1 = time.time()
        bst = xgb.train(p, dtr_sub[hw], num_boost_round=3000, evals=[(dva, "val")], early_stopping_rounds=100,
                        verbose_eval=False)
        pred = base_va + bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
        thr = metrics.best_threshold(pred, val_post)
        sc = metrics.summary(pred, val_post, thr)
        trial.set_user_attr("rounds", bst.best_iteration + 1)
        trial.set_user_attr("seconds", time.time() - t1)
        trial.set_user_attr("val", sc)
        print(f"xgb trial {trial.number}: MAE {sc['mae']:.3f}  F2 {sc['f2']:.3f}  hot={hw}  {time.time() - t1:.0f}s",
              flush=True)
        return sc["mae"], sc["f2"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(directions=["minimize", "maximize"],
                                sampler=optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=10))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)
    pareto = {t.number for t in study.best_trials}
    trials = [{"number": t.number, "state": t.state.name, "mae": t.values[0], "f2": t.values[1],
               "pareto": t.number in pareto, "params": t.params, **t.user_attrs} for t in study.trials]
    best = metrics.select_trial(trials)                         # same rule as the GNN search (DESIGN.md)
    print(f"chosen trial {best['number']}: val MAE {best['mae']:.3f}  F2 {best['f2']:.3f}  {best['params']}  "
          f"({time.time() - t0:.0f}s)")

    # refit on every training row; stop on validation, as the GNN keeps its best validation epoch
    bp = dict(best["params"])
    hw = bp.pop("hot_weight")
    p = params_of(optuna.trial.FixedTrial(bp))
    dtr = xgb.DMatrix(Xtr, label=ytr, weight=1.0 + hw * hot_tr, feature_names=cols)
    bst = xgb.train(p, dtr, num_boost_round=5000, evals=[(dva, "val")], early_stopping_rounds=100,
                    verbose_eval=False)
    rounds = bst.best_iteration + 1
    preds = {}
    for s, c in sets.items():
        X, _, case_of, br_of, base = build_rows(ds, c, cache, args.physics)
        d = bst.predict(xgb.DMatrix(X, feature_names=cols), iteration_range=(0, rounds))
        preds[f"{s}_cases"] = c
        preds[f"{s}_pred"] = to_matrix(ds, c, case_of, br_of, base + d)
    gain = bst.get_score(importance_type="total_gain")
    save(args.name, preds, val_true,
         {"model": "xgboost", "physics": args.physics, "params": p, "hot_weight": hw, "rounds": rounds, "chosen_trial": best["number"],
          "trials": trials, "seconds": time.time() - t0,
          "importance_total_gain": dict(sorted(gain.items(), key=lambda kv: -kv[1]))}, out_root)
    bst.save_model(out_root / args.name / "model.json")


if __name__ == "__main__":
    main()
