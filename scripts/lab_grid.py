"""Precompute the GNN lab: folds, reference models and the factorial grid (resumable).

    python scripts/lab_grid.py folds                    # deal and save results/lab/folds.json
    python scripts/lab_grid.py refs                     # no change, DC change, XGBoost (plain and physics)
    python scripts/lab_grid.py grid --epochs 15         # graph x layer x physics at the lab defaults
    python scripts/lab_grid.py one --graph hetero --conv gatv2 --physics true --layers 4

A configuration already in results/lab/runs is skipped, so a run stopped by the battery watchdog picks
up where it left off.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import lab  # noqa: E402
from gridgnn.data import Dataset  # noqa: E402

GRID = {"graph": ["homo", "hetero"], "conv": ["gcn", "sage", "gat", "gatv2", "gine", "transformer"],
        "physics": [False, True]}


def lab_default():
    """The lab's base settings (gridgnn.lab.LAB_DEFAULT): the tuned model's optimiser settings at a lab size."""
    from gridgnn.gnn import GNNConfig
    return GNNConfig(**lab.LAB_DEFAULT)


def run_cfg(cfg, ds, folds, cache, done):
    key = lab.config_key(asdict(cfg))
    if key in done:
        print(f"skip {key} (done): {cfg.graph} {cfg.conv} physics={cfg.physics} L{cfg.layers} h{cfg.hidden}")
        return
    print(f"{key}: {cfg.graph} {cfg.conv} physics={cfg.physics} L{cfg.layers} h{cfg.hidden} "
          f"vn={cfg.virtual_node} epochs={cfg.epochs}", flush=True)
    res, preds = lab.cv_gnn(cfg, ds, folds, cache)
    lab.save_result(res, preds)
    done.add(key)
    print(f"  -> unseen MAE {res['unseen']['mae']:.3f}  F2 {res['unseen']['f2']:.3f}  seen MAE "
          f"{res['seen']['mae']:.3f}  ({res['seconds']:.0f}s)", flush=True)


def refs(ds, folds):
    """Untrained baselines and XGBoost with the main study's tuned settings, on the same folds."""
    import xgboost as xgb

    from gridgnn.tabular import COLS, PHYSICS_COLS, build_rows, topo_cache
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_baselines import to_matrix

    cache = topo_cache(ds, np.r_[ds.cases(1), ds.cases(2)], path=ROOT / "data" / "gen" / "topo_cache.npz")
    for name in ("no_change", "dc_change", "xgb_graph_features", "xgb_graph_features_physics"):
        res = {"key": name, "model": name, "config": {"name": name}, "folds": []}
        t0 = time.time()
        if name.startswith("xgb"):
            info = json.loads((ROOT / "results" / "runs" / name / "run.json").read_text())
            physics = bool(info.get("physics"))
            cols = COLS + (PHYSICS_COLS if physics else [])
            params = {k: v for k, v in info["params"].items()}
            params["device"] = "cuda"
            params.pop("nthread", None)
        for i in range(folds["k"]):
            fc = lab.fold_cases(ds, folds, i)
            out = {}
            if name.startswith("xgb"):
                X, y, _, _, base = build_rows(ds, fc["train"], cache, physics)
                post = y + base
                w = 1.0 + info["hot_weight"] * (post >= 90)
                bst = xgb.train(params, xgb.DMatrix(X, label=y, weight=w, feature_names=cols),
                                num_boost_round=info["rounds"])
            for part in ("unseen", "seen"):
                c = fc[part]
                true = np.where(ds.scored(c), ds["post_loading"][c], np.nan)
                pre = ds.pre_loading(c)
                if name == "no_change":
                    p = pre
                elif name == "dc_change":
                    p = pre + ds["dc_loading"][c] - ds["dc_pre_loading"][ds["case_scenario"][c]]
                else:
                    X, _, case_of, br_of, base = build_rows(ds, c, cache, physics)
                    d = bst.predict(xgb.DMatrix(X, feature_names=cols))
                    p = to_matrix(ds, c, case_of, br_of, base + d)
                p = np.where(ds.scored(c), p, np.nan)
                out[part] = (lab.case_stats(p, true), c)
            res["folds"].append({"fold": i, "unseen": lab.summarize(out["unseen"][0]),
                                 "seen": lab.summarize(out["seen"][0]),
                                 "unseen_cases": out["unseen"][1].tolist(),
                                 "unseen_stats": out["unseen"][0].round(4).tolist()})
        lab.finish(res, time.time() - t0)
        lab.save_result(res)
        print(f"{name}: unseen MAE {res['unseen']['mae']:.3f}  F2 {res['unseen']['f2']:.3f}  seen MAE "
              f"{res['seen']['mae']:.3f}  ({res['seconds']:.0f}s)", flush=True)


def main():
    from gridgnn.gnn import GNNConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["folds", "refs", "grid", "one"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=15)
    for f in fields(GNNConfig):
        if f.name == "epochs":
            continue
        kind = type(f.default)
        conv = (lambda s: s.lower() in ("1", "true", "yes")) if kind is bool else kind
        ap.add_argument(f"--{f.name}", type=conv, default=None)
    args = ap.parse_args()
    ds = Dataset.load()

    if args.what == "folds":
        folds = lab.make_folds(ds, k=args.k, seed=0)
        lab.LAB_DIR.mkdir(parents=True, exist_ok=True)
        (lab.LAB_DIR / "folds.json").write_bytes(json.dumps(folds, indent=1).encode())
        for i in range(folds["k"]):
            fc = lab.fold_cases(ds, folds, i)
            print(f"fold {i}: train {len(fc['train'])} cases, unseen {len(fc['unseen'])}, seen {len(fc['seen'])}")
        return

    folds = lab.load_folds()
    if args.what == "refs":
        refs(ds, folds)
        return
    done = set(lab.load_results())
    cache = {}
    base = replace(lab_default(), epochs=args.epochs)
    overrides = {f.name: getattr(args, f.name) for f in fields(GNNConfig)
                 if f.name != "epochs" and getattr(args, f.name) is not None}
    base = replace(base, **overrides)
    if args.what == "one":
        run_cfg(base, ds, folds, cache, done)
        return
    for graph, conv, physics in itertools.product(*GRID.values()):
        cfg = lab.normalize({**asdict(base), "graph": graph, "conv": conv, "physics": physics})
        run_cfg(GNNConfig(**cfg), ds, folds, cache, done)


if __name__ == "__main__":
    main()
