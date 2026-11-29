"""Rewrite saved predictions in float32 from the saved models (no retraining).

The first test scoring (2026-11-29) used predictions stored as float16, whose step near 100% loading is
0.0625 percentage points: as large as some of the differences being measured, and coarse enough to move
the overload threshold. Models are unchanged; only the stored predictions are recomputed.

    python scripts/repredict.py --gnn phys_hetero_gatv2_L4_h192_s0 ... --xgb xgb_graph_features_physics ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn.data import EVAL_SETS, TRAIN, Dataset  # noqa: E402

RUNS = ROOT / "results" / "runs"


def save(name, preds):
    np.savez_compressed(RUNS / name / "predictions.npz",
                        **{k: (v.astype(np.float32) if k.endswith("_pred") else v) for k, v in preds.items()})
    print(f"{name}: rewritten in float32")


def simple(ds, sets, name):
    preds = {}
    for s, c in sets.items():
        pre = ds.pre_loading(c)
        if name == "no_change":
            p = pre
        elif name == "dc_power_flow":
            p = ds["dc_loading"][c]
        else:
            p = pre + ds["dc_loading"][c] - ds["dc_pre_loading"][ds["case_scenario"][c]]
        preds[f"{s}_cases"], preds[f"{s}_pred"] = c, np.where(ds.scored(c), p, np.nan)
    save(name, preds)


def xgb_run(ds, sets, name):
    import xgboost as xgb

    from gridgnn.tabular import COLS, PHYSICS_COLS, build_rows, topo_cache
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_baselines import to_matrix

    info = json.loads((RUNS / name / "run.json").read_text())
    physics = bool(info.get("physics", False))
    cols = COLS + (PHYSICS_COLS if physics else [])
    bst = xgb.Booster()
    bst.load_model(RUNS / name / "model.json")
    cache = topo_cache(ds, np.concatenate(list(sets.values())), path=ROOT / "data" / "gen" / "topo_cache.npz")
    preds = {}
    for s, c in sets.items():
        X, _, case_of, br_of, base = build_rows(ds, c, cache, physics)
        d = bst.predict(xgb.DMatrix(X, feature_names=cols), iteration_range=(0, info["rounds"]))
        preds[f"{s}_cases"], preds[f"{s}_pred"] = c, to_matrix(ds, c, case_of, br_of, base + d)
    save(name, preds)


def gnn_run(ds, sets, name, cache={}):
    import torch

    from gridgnn.gnn import GNNConfig, GridTensors, build_model
    from gridgnn.train import predict

    info = json.loads((RUNS / name / "run.json").read_text())
    cfg = GNNConfig(**info["config"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = cfg.physics
    if key not in cache:   # same normalisation as training: fitted on the training cases
        gt = GridTensors(ds, device, physics=cfg.physics)
        tr = ds.cases(TRAIN)
        if info.get("train_cases") and info["train_cases"] < len(tr):
            tr = tr[: info["train_cases"]]
        gt.fit_norm(torch.as_tensor(tr, device=device))
        cache[key] = gt
    gt = cache[key]
    model = build_model(cfg, gt).to(device)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location=device))
    old = np.load(RUNS / name / "predictions.npz")
    preds = {}
    for s, c in sets.items():
        p = predict(model, gt, c)
        # sanity: the new float32 predictions must round to the stored float16 ones
        gap = np.nanmax(np.abs(p.astype(np.float16).astype(np.float32) - old[f"{s}_pred"].astype(np.float32)))
        assert gap <= 0.07, f"{name} {s}: predictions differ from the stored run by {gap}"
        preds[f"{s}_cases"], preds[f"{s}_pred"] = c, p
    save(name, preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simple", nargs="*", default=["no_change", "dc_power_flow", "dc_change"])
    ap.add_argument("--xgb", nargs="*", default=[])
    ap.add_argument("--gnn", nargs="*", default=[])
    args = ap.parse_args()
    ds = Dataset.load()
    sets = {name: ds.cases(sid) for name, sid in EVAL_SETS.items()}
    for n in args.simple:
        simple(ds, sets, n)
    for n in args.xgb:
        xgb_run(ds, sets, n)
    for n in args.gnn:
        gnn_run(ds, sets, n)


if __name__ == "__main__":
    main()
