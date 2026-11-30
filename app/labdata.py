"""Data access for the GNN Lab app: precomputed cross-validated runs, folds, the grid and live training."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import lab  # noqa: E402
from gridgnn.data import DEFAULT_FILE, Dataset  # noqa: E402

RUNS = lab.LAB_DIR / "runs"
APP_DATA = ROOT / "app" / "data"   # slim bundle for the deployed app (scripts/build_app_data.py)
# The deployed app has neither the full dataset nor PyTorch. GNN_LAB_SLIM=1 simulates that locally.
SLIM = bool(os.environ.get("GNN_LAB_SLIM")) or not DEFAULT_FILE.exists()

GRAPH_LABELS = {"homo": "Homogeneous", "hetero": "Heterogeneous"}
GRAPH_HELP = {
    "homo": "One node type (buses) and one edge type (branches). Loads and generators are summed onto their "
            "bus as features, and every branch shares one message function.",
    "hetero": "Three node types (buses, generators, loads) and three edge types (lines, transformers, impedance "
              "branches). Each relation gets its own weights, so a transformer can pass messages differently "
              "from a line.",
}
CONV_LABELS = {"gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT", "gatv2": "GATv2", "gine": "GINE",
               "transformer": "Graph Transformer"}
CONV_NOTES = {
    "gcn": ("Averages neighbours with fixed weights from the graph (here, branch susceptance).",
            "Only one number per edge, as a weight"),
    "sage": ("Aggregates neighbours (mean, max or sum) and mixes in the node itself. Built for big graphs: it "
             "can sample neighbours.", "None: impedances and flows are invisible"),
    "gat": ("Learns attention weights: how much each neighbour matters. GAT's ranking of neighbours is the same "
            "for every node (static attention).", "Yes, inside the attention score"),
    "gatv2": ("GAT with dynamic attention: the nonlinearity comes first, so each node ranks its neighbours its "
              "own way. The tuned model uses it.", "Yes, inside the attention score"),
    "gine": ("Sums neighbour messages that include the edge's features, then a small MLP. As expressive as a "
             "message-passing GNN gets (the WL test).", "Yes, added to every message"),
    "transformer": ("Attention like a transformer (queries, keys, values) restricted to graph neighbours.",
                    "Yes, in keys and values"),
}
REFS = {
    "dc_change": "DC change (operators' estimate)",
    "xgb_graph_features_physics": "XGBoost + graph features + DC",
    "xgb_graph_features": "XGBoost + graph features (no DC)",
    "no_change": "No change",
}
DEFAULT_KEY = lab.config_key(lab.LAB_DEFAULT)


@st.cache_resource
def dataset() -> Dataset:
    return Dataset.load(APP_DATA / "lab_data.npz" if SLIM else DEFAULT_FILE)


@st.cache_data
def folds() -> dict:
    return lab.load_folds()


def _signature() -> tuple:
    """Changes whenever a run is added, so cached results reload after new training."""
    return tuple(sorted((p.name, p.stat().st_mtime) for p in RUNS.glob("*.json")))


@st.cache_data(max_entries=4)
def _results(sig: tuple) -> dict:
    return lab.load_results()


def results() -> dict:
    return _results(_signature())


def gnn_results() -> dict:
    return {k: r for k, r in results().items() if r.get("model") == "gnn"}


@st.cache_data(max_entries=256)
def bootstrap(key_a: str, key_b: str, sig: tuple) -> dict:
    res = results()
    return lab.paired_bootstrap(res[key_a], res[key_b], dataset())


def compare(key_a: str, key_b: str) -> dict:
    return bootstrap(key_a, key_b, _signature())


def verdict(b: dict) -> tuple[str, str]:
    lo, hi = b["mae_ci"]
    if hi < 0:
        return "better", f"Lower error than the reference by {abs(b['mae_diff']):.3f} points of loading."
    if lo > 0:
        return "worse", f"Higher error than the reference by {b['mae_diff']:.3f} points of loading."
    return "tie", ("Can't tell apart from the reference: the interval includes zero, so a difference this size "
                   "could come from which outages landed in the validation folds.")


def describe(cfg: dict) -> str:
    parts = [GRAPH_LABELS[cfg["graph"]].lower(), CONV_LABELS[cfg["conv"]], f"{cfg['layers']} layers",
             f"width {cfg['hidden']}"]
    if cfg["conv"] in lab.ATTENTION:
        parts.append(f"{cfg['heads']} heads")
    if cfg["virtual_node"]:
        parts.append("virtual node")
    parts.append("DC input" if cfg["physics"] else "no DC input")
    return ", ".join(parts)


def nearest(cfg: dict, k: int = 5) -> list[tuple[int, dict]]:
    """Computed GNN configs closest to cfg (number of settings that differ)."""
    out = []
    for r in gnn_results().values():
        c = r["config"]
        diff = sum(c.get(f) != cfg.get(f) for f in lab.LAB_DEFAULT if f != "seed")
        out.append((diff, r))
    return sorted(out, key=lambda t: (t[0], t[1]["unseen"]["mae"]))[:k]


@st.cache_data
def optuna_study():
    p = lab.LAB_DIR / "optuna_lab.json"
    return json.loads(p.read_text()) if p.exists() else None


def suggested_bands(study, top: int = 5) -> dict:
    """(low, high) option per searched setting: where the `top` lowest-error trials landed."""
    done = sorted((t for t in study["trials"] if t["state"] == "COMPLETE"), key=lambda t: t["mae"])[:top]
    bands = {}
    for k, opts in lab.OPTIONS.items():
        vals = [t["config"][k] for t in done if k in t["params"]]
        if vals and all(v in opts for v in vals) and not isinstance(vals[0], str):
            bands[k] = (min(vals), max(vals))
    return bands


def curves(r: dict) -> pd.DataFrame:
    rows = [{"fold": f"Fold {f['fold'] + 1}", "epoch": e + 1, "val_mae": v}
            for f in r["folds"] for e, v in enumerate(f.get("curve", []))]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- live training (needs torch: run in WSL)

def can_train() -> bool:
    if SLIM:
        return False
    try:
        import torch  # noqa: F401
        import torch_geometric  # noqa: F401
        return True
    except Exception:
        return False


@st.cache_resource
def _gt_cache():
    return {}


def train_now(cfg: dict, log) -> dict:
    from gridgnn.gnn import GNNConfig
    res, preds = lab.cv_gnn(GNNConfig(**cfg), dataset(), folds(), _gt_cache(), log=log)
    lab.save_result(res, preds)
    return res


# ---------------------------------------------------------------- the grid, for the case viewer

@st.cache_resource
def layout() -> dict:
    """Bus positions: Kamada-Kawai on the bus graph (deterministic), scaled to [0, 1]."""
    ds = dataset()
    if "bus_x" in ds.a:          # precomputed in the slim bundle (no scipy needed)
        return {"x": ds["bus_x"], "y": ds["bus_y"]}
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(range(ds.n_bus))
    g.add_edges_from(zip(ds["br_from"].tolist(), ds["br_to"].tolist()))
    pos = nx.kamada_kawai_layout(g)
    xy = np.array([pos[i] for i in range(ds.n_bus)])
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    return {"x": xy[:, 0], "y": xy[:, 1]}


@st.cache_data(max_entries=16)
def predictions(key: str) -> dict | None:
    p = RUNS / f"{key}_preds.npz"
    if not p.exists():
        p = APP_DATA / "preds" / f"{key}_preds.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- the factorial grid

FACTORS = {"graph": "Graph approach", "physics": "DC input", "conv": "Layer type"}


def grid_results() -> list[dict]:
    """Computed cells of the graph x layer x physics grid at the lab's default settings."""
    fixed = {k: v for k, v in lab.LAB_DEFAULT.items() if k not in ("graph", "conv", "physics", "seed")}
    out = []
    for r in gnn_results().values():
        c = lab.normalize(r["config"])
        base = lab.normalize({**lab.LAB_DEFAULT, "graph": c["graph"], "conv": c["conv"], "physics": c["physics"]})
        if all(c[k] == base[k] for k in fixed):
            out.append(r)
    return out


@st.cache_data(max_entries=8)
def _per_outage(keys: tuple, sig: tuple):
    """[configs, outages] sums of absolute error and rows, outages in sorted order."""
    res, ds = results(), dataset()
    E, N, outs = [], [], None
    for k in keys:
        r = res[k]
        cases = np.concatenate([f["unseen_cases"] for f in r["folds"]])
        stats = np.concatenate([np.array(f["unseen_stats"]) for f in r["folds"]])
        o = ds["case_out1"][cases]
        u, inv = np.unique(o, return_inverse=True)
        if outs is None:
            outs = u
        assert np.array_equal(u, outs)
        E.append(np.bincount(inv, weights=stats[:, 0], minlength=len(u)))
        N.append(np.bincount(inv, weights=stats[:, 1], minlength=len(u)))
    return np.array(E), np.array(N)


@st.cache_data(max_entries=8)
def factorial(sig: tuple, n_boot: int = 1000):
    """Cell table, main effects and two-way means, each with a 95% interval from resampling outages
    (the same draw for every configuration, so the comparisons stay paired)."""
    cells = grid_results()
    if not cells:
        return None
    keys = tuple(r["key"] for r in cells)
    E, N = _per_outage(keys, sig)
    rng = np.random.default_rng(0)
    counts = rng.multinomial(E.shape[1], np.full(E.shape[1], 1 / E.shape[1]), size=n_boot)   # [B, outages]
    boot = (E @ counts.T) / (N @ counts.T)                                                    # [configs, B]
    point = E.sum(1) / N.sum(1)
    table = pd.DataFrame([{"graph": GRAPH_LABELS[r["config"]["graph"]], "conv": CONV_LABELS[r["config"]["conv"]],
                           "physics": "On" if r["config"]["physics"] else "Off", "mae": p,
                           "f2": r["unseen"]["f2"], "key": r["key"]} for r, p in zip(cells, point)])

    def summarise(mask_sets):
        rows = []
        for labels, mask in mask_sets:
            m = np.asarray(mask)
            draws = boot[m].mean(0)
            rows.append({**labels, "mae": float(point[m].mean()), "lo": float(np.quantile(draws, 0.025)),
                         "hi": float(np.quantile(draws, 0.975)), "cells": int(m.sum())})
        return pd.DataFrame(rows)

    mains = []
    for f, title in FACTORS.items():
        for lvl in table[f].unique():
            mains.append(({"factor": title, "level": lvl}, (table[f] == lvl).values))
    main = summarise(mains)
    two = {}
    for a, b in (("conv", "physics"), ("conv", "graph"), ("graph", "physics")):
        sets = [({a: x, b: y}, ((table[a] == x) & (table[b] == y)).values)
                for x in table[a].unique() for y in table[b].unique()]
        two[(a, b)] = summarise([s for s in sets if s[1].any()])
    # paired contrasts for the two-level factors: level difference within matched cells
    contrasts = {}
    for f, (hi_lvl, lo_lvl) in {"physics": ("On", "Off"), "graph": ("Heterogeneous", "Homogeneous")}.items():
        others = [g for g in FACTORS if g != f]
        pairs = []
        for idx, grp in table.groupby(others):
            if set(grp[f]) == {hi_lvl, lo_lvl}:
                i_hi = grp.index[grp[f] == hi_lvl][0]
                i_lo = grp.index[grp[f] == lo_lvl][0]
                pairs.append((i_hi, i_lo))
        if pairs:
            d_point = np.mean([point[i] - point[j] for i, j in pairs])
            d_boot = np.mean([boot[i] - boot[j] for i, j in pairs], axis=0)
            contrasts[f] = {"diff": float(d_point), "lo": float(np.quantile(d_boot, 0.025)),
                            "hi": float(np.quantile(d_boot, 0.975)), "pairs": len(pairs), "hi_level": hi_lvl,
                            "lo_level": lo_lvl}
    return {"table": table, "main": main, "two": two, "contrasts": contrasts, "cells": len(table)}

def effects():
    return factorial(_signature())
