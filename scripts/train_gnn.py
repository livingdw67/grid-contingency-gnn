"""Train one GNN configuration; save validation metrics and predictions for every evaluation set.

    python scripts/train_gnn.py --conv gine --layers 8 --hidden 128 --name gine_l8_h128_s0

Test-set metrics are not printed here: scripts/evaluate.py scores every model on the test sets once.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import metrics  # noqa: E402
from gridgnn.data import EVAL_SETS, TRAIN, VAL, Dataset  # noqa: E402
from gridgnn.gnn import GNNConfig, GridTensors, param_count  # noqa: E402
from gridgnn.train import predict, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for f in fields(GNNConfig):
        kind = type(f.default)
        if kind is bool:
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(f"--{f.name}", type=kind, default=f.default)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "gen" / "case118_s300_seed0.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--train_limit", type=int, default=0, help="use only the first N training cases (smoke tests)")
    args = ap.parse_args()
    cfg = GNNConfig(**{f.name: getattr(args, f.name) for f in fields(GNNConfig)})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Dataset.load(args.data)
    gt = GridTensors(ds, device, physics=cfg.physics)
    tr, va = ds.cases(TRAIN), ds.cases(VAL)
    if args.train_limit:
        tr = tr[: args.train_limit]
    gt.fit_norm(torch.as_tensor(tr, device=device))
    val_true = np.where(ds.scored(va), ds["post_loading"][va], np.nan)

    print(f"{args.name}: {cfg.to_dict()}  device={device}  train cases {len(tr)}  val cases {len(va)}")
    model, info = train(cfg, gt, tr, va, val_true)
    print(f"params {param_count(model):,}  best val MAE {info['best_val_mae']:.3f} at epoch {info['best_epoch']}"
          f"  ({info['seconds']:.0f}s)")

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    preds = {}
    for name, sid in EVAL_SETS.items():
        c = ds.cases(sid)
        preds[f"{name}_cases"] = c
        preds[f"{name}_pred"] = predict(model, gt, c).astype(np.float32)
    np.savez_compressed(out / "predictions.npz", **preds)

    # validation metrics (threshold for overload detection chosen on validation)
    vp = preds["val_pred"]
    m = ~np.isnan(val_true)
    thr = metrics.best_threshold(vp[m], val_true[m])
    val = metrics.summary(vp[m], val_true[m], thr)
    meta = {"name": args.name, "config": cfg.to_dict(), "params": param_count(model),
            "best_epoch": info["best_epoch"], "seconds": info["seconds"], "val": val,
            "history": info["history"], "train_cases": int(len(tr))}
    (out / "run.json").write_bytes(json.dumps(meta, indent=1).encode())
    torch.save(model.state_dict(), out / "model.pt")
    print(f"val: MAE {val['mae']:.3f}  F2 {val['f2']:.3f}  recall {val['recall']:.3f}  "
          f"precision {val['precision']:.3f}  (threshold {thr:.1f}%)")


if __name__ == "__main__":
    main()
