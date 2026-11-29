"""GNN lab: grouped k-fold cross-validation on the development data, for the Streamlit app.

Exploratory by design: the confirmatory result is the single test-set scoring (results/RESULTS.md).
The lab never touches the 26 test outages or the 45 test scenarios.

Data: the 45 validation scenarios were generated with all 151 development outages (train + validation
outages), a complete scenario x outage cross of 6,795 cases. Outages and scenarios are each dealt into k
groups (seeded; outages stratified by how many overloads they cause, scenarios by total load). Fold i:

- train:        outage group != i  and  scenario group != i
- unseen:       outage group == i  and  scenario group == i   (the lab's primary score)
- seen outages: outage group != i  and  scenario group == i   (same outages as training, new loads)

Cases with outage group == i and scenario group != i are left out of fold i. Across the k folds every
outage and every scenario is scored as "unseen" exactly once. Training runs a fixed number of epochs (no
early stopping) and overloads are flagged at a fixed 100% threshold, so nothing is chosen on the scored
cases.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gridgnn.data import VAL, VAL_SEEN, Dataset

ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = ROOT / "results" / "lab"
OVERLOAD = 100.0

# The lab's base configuration: the tuned model's optimiser settings (results/optuna_gnn_physics.json,
# trial 13) at a lab-sized width and 15 epochs. Every GNNConfig field is listed, so a config built from
# this dict has the same key with or without torch installed (the app may run without it).
LAB_DEFAULT = {"physics": True, "graph": "hetero", "conv": "gatv2", "hidden": 128, "layers": 4, "heads": 4,
               "dropout": 0.05, "aggr": "add", "virtual_node": False, "lr": 0.00075, "weight_decay": 1.3e-05,
               "batch_size": 256, "epochs": 15, "hot_weight": 1.0, "huber_delta": 0.48, "seed": 0}

# Values the app's widgets offer and the lab's Optuna study searches, so every Optuna trial is a
# configuration a visitor can select (and its cross-validated result is already on disk).
OPTIONS = {
    "graph": ["homo", "hetero"],
    "conv": ["gcn", "sage", "gat", "gatv2", "gine", "transformer"],
    "layers": list(range(2, 11)),
    "hidden": [64, 128, 192],
    "heads": [2, 4, 8],
    "aggr": ["add", "mean", "max"],
    "dropout": [0.0, 0.05, 0.1, 0.15, 0.2],
    "lr": [0.0002, 0.0003, 0.0005, 0.00075, 0.001, 0.0015, 0.002],
    "epochs": [5, 10, 15, 20, 30],
    "hot_weight": [0.0, 1.0, 3.0, 10.0, 30.0],
    "huber_delta": [0.1, 0.25, 0.48, 1.0, 2.0],
}
ATTENTION = {"gat", "gatv2", "transformer"}   # layers with attention heads
AGGREGATING = {"sage", "gine"}                # layers with a choice of neighbourhood aggregation


def normalize(cfg: dict) -> dict:
    """Settings a layer type ignores go back to the default, so equivalent configs share one key."""
    cfg = {**LAB_DEFAULT, **cfg}
    if cfg["conv"] not in ATTENTION:
        cfg["heads"] = LAB_DEFAULT["heads"]
    if cfg["conv"] not in AGGREGATING:
        cfg["aggr"] = LAB_DEFAULT["aggr"]
    return cfg


# ---------------------------------------------------------------- folds

def make_folds(ds: Dataset, k: int = 3, seed: int = 0) -> dict:
    """Seeded, stratified outage and scenario groups over the complete 45 x 151 block."""
    rng = np.random.default_rng(seed)
    cases = np.r_[ds.cases(VAL), ds.cases(VAL_SEEN)]
    out = ds["case_out1"][cases]
    scen = ds["case_scenario"][cases]
    outages = np.unique(out)
    scenarios = np.unique(scen)

    # outage severity: overloaded branch-cases it causes across the block (ties broken at random)
    post = ds["post_loading"][cases]
    over = np.nansum(post > OVERLOAD, axis=1)
    severity = np.array([over[out == o].sum() for o in outages])
    load = ds["load_p"].sum(1)[scenarios]

    def deal(units, score):
        order = np.lexsort((rng.random(len(units)), score))      # sort by score, random tiebreak
        groups = np.empty(len(units), int)
        for start in range(0, len(units), k):                    # deal each block of k at random
            idx = order[start:start + k]
            groups[idx] = rng.permutation(k)[: len(idx)]
        return {int(u): int(g) for u, g in zip(units, groups)}

    return {"k": k, "seed": seed, "outage_group": deal(outages, severity),
            "scenario_group": deal(scenarios, load), "n_outages": int(len(outages)),
            "n_scenarios": int(len(scenarios))}


def fold_cases(ds: Dataset, folds: dict, i: int) -> dict:
    cases = np.r_[ds.cases(VAL), ds.cases(VAL_SEEN)]
    og = np.array([folds["outage_group"][int(o)] for o in ds["case_out1"][cases]])
    sg = np.array([folds["scenario_group"][int(s)] for s in ds["case_scenario"][cases]])
    return {"train": np.sort(cases[(og != i) & (sg != i)]),
            "unseen": np.sort(cases[(og == i) & (sg == i)]),
            "seen": np.sort(cases[(og != i) & (sg == i)])}


def load_folds(path: Path = LAB_DIR / "folds.json") -> dict:
    d = json.loads(Path(path).read_text())
    d["outage_group"] = {int(k): v for k, v in d["outage_group"].items()}
    d["scenario_group"] = {int(k): v for k, v in d["scenario_group"].items()}
    return d


# ---------------------------------------------------------------- scoring

def case_stats(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Per case [abs error sum, rows, tp, fp, fn] at the fixed 100% threshold (nan = not scored)."""
    m = ~np.isnan(true) & ~np.isnan(pred)
    err = np.where(m, np.abs(pred - true), 0.0).sum(1)
    y, yhat = (true > OVERLOAD) & m, (pred > OVERLOAD) & m
    return np.c_[err, m.sum(1), (y & yhat).sum(1), (~y & yhat & m).sum(1), (y & ~yhat).sum(1)]


def summarize(stats: np.ndarray) -> dict:
    e, n, tp, fp, fn = stats.sum(0)
    f2 = 5 * tp / max(5 * tp + 4 * fn + fp, 1e-9)
    return {"mae": float(e / n), "f2": float(f2), "recall": float(tp / max(tp + fn, 1)),
            "precision": float(tp / max(tp + fp, 1)), "overloads": int(tp + fn)}


def config_key(cfg: dict) -> str:
    """Stable short id for a configuration (everything that changes the model)."""
    keep = {k: cfg[k] for k in sorted(cfg) if k != "seed"}
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- GNN cross-validation

def cv_gnn(cfg, ds: Dataset, folds: dict, gt_cache: dict | None = None, log=print, store_preds=True) -> dict:
    """Train cfg on every fold; return per-fold metrics, curves and per-case stats."""
    import torch

    from gridgnn.gnn import GridTensors, param_count
    from gridgnn.train import predict, train

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_cache = {} if gt_cache is None else gt_cache
    if cfg.physics not in gt_cache:
        gt_cache[cfg.physics] = GridTensors(ds, device, physics=cfg.physics)
    gt = gt_cache[cfg.physics]
    result = {"config": asdict(cfg), "key": config_key(asdict(cfg)), "model": "gnn", "folds": []}
    preds = {}
    t_all = time.time()
    for i in range(folds["k"]):
        fc = fold_cases(ds, folds, i)
        gt.fit_norm(torch.as_tensor(fc["train"], device=device))
        true_u = np.where(ds.scored(fc["unseen"]), ds["post_loading"][fc["unseen"]], np.nan)
        t0 = time.time()
        model, info = train(cfg, gt, fc["train"], fc["unseen"], true_u, patience=10**6, log=lambda *_: None,
                            select_best=False)
        secs = time.time() - t0
        pu = predict(model, gt, fc["unseen"])
        ps = predict(model, gt, fc["seen"])
        true_s = np.where(ds.scored(fc["seen"]), ds["post_loading"][fc["seen"]], np.nan)
        su, ss = case_stats(pu, true_u), case_stats(ps, true_s)
        result["folds"].append({
            "fold": i, "seconds": secs, "params": param_count(model),
            "unseen": summarize(su), "seen": summarize(ss),
            "curve": [round(h["val_mae"], 4) for h in info["history"]],
            "train_loss": [round(h["train_loss"], 6) for h in info["history"]],
            "unseen_cases": fc["unseen"].tolist(), "unseen_stats": su.round(4).tolist(),
        })
        if store_preds:
            preds[f"fold{i}_cases"], preds[f"fold{i}_pred"] = fc["unseen"], pu.astype(np.float32)
        log(f"  fold {i}: unseen MAE {result['folds'][-1]['unseen']['mae']:.3f} "
            f"F2 {result['folds'][-1]['unseen']['f2']:.3f} | seen MAE {result['folds'][-1]['seen']['mae']:.3f}"
            f"  ({secs:.0f}s)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finish(result, time.time() - t_all)
    return result, preds


def finish(result: dict, seconds: float):
    """Pool the folds: each outage is scored once, so pooled stats cover all of them."""
    stats = np.concatenate([np.array(f["unseen_stats"]) for f in result["folds"]])
    result["unseen"] = summarize(stats)
    seen = [f["seen"] for f in result["folds"]]
    result["seen"] = {"mae": float(np.mean([s["mae"] for s in seen])), "f2": float(np.mean([s["f2"] for s in seen]))}
    result["seconds"] = seconds
    result["fold_mae"] = [f["unseen"]["mae"] for f in result["folds"]]


def save_result(result: dict, preds: dict | None = None, lab_dir: Path = LAB_DIR):
    d = lab_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{result['key']}.json").write_bytes(json.dumps(result).encode())
    if preds:
        np.savez_compressed(d / f"{result['key']}_preds.npz", **preds)


def load_results(lab_dir: Path = LAB_DIR) -> dict:
    out = {}
    for p in sorted((lab_dir / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        out[r["key"]] = r
    return out


# ---------------------------------------------------------------- paired comparison

def outage_of_cases(ds: Dataset, cases: list[int]) -> np.ndarray:
    return ds["case_out1"][np.asarray(cases)]


def paired_bootstrap(ra: dict, rb: dict, ds: Dataset, n: int = 2000, seed: int = 0) -> dict:
    """A minus B on the pooled unseen cases, resampling whole outages (paired: same folds, same cases)."""
    def per_outage(r):
        cases = np.concatenate([f["unseen_cases"] for f in r["folds"]])
        stats = np.concatenate([np.array(f["unseen_stats"]) for f in r["folds"]])
        order = np.argsort(cases)
        return cases[order], stats[order]

    ca, sa = per_outage(ra)
    cb, sb = per_outage(rb)
    assert np.array_equal(ca, cb), "both runs must use the same folds"
    outs = outage_of_cases(ds, ca)
    u, inv = np.unique(outs, return_inverse=True)
    A, B = np.zeros((len(u), 5)), np.zeros((len(u), 5))
    np.add.at(A, inv, sa)
    np.add.at(B, inv, sb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (n, len(u)))
    a, b = A[idx].sum(1), B[idx].sum(1)
    f2 = lambda s: 5 * s[..., 2] / np.maximum(5 * s[..., 2] + 4 * s[..., 4] + s[..., 3], 1e-9)  # noqa: E731
    d_mae = a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1]
    d_f2 = f2(a) - f2(b)
    pa, pb = A.sum(0), B.sum(0)
    return {"outages": int(len(u)),
            "mae_diff": float(pa[0] / pa[1] - pb[0] / pb[1]),
            "mae_ci": [float(np.quantile(d_mae, 0.025)), float(np.quantile(d_mae, 0.975))],
            "f2_diff": float(f2(pa) - f2(pb)),
            "f2_ci": [float(np.quantile(d_f2, 0.025)), float(np.quantile(d_f2, 0.975))]}
