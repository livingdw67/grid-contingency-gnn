"""Rows for the tabular baseline: one per scored branch per case (see DESIGN.md, Inputs)."""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gridgnn.data import Dataset
from gridgnn.grid import TRAFO
from gridgnn.topo import TOPO_COLS, TopoFeatures

COLS = (["is_trafo", "r", "x", "b", "rating", "kv_from", "kv_to",
         "pre_loading", "pre_p", "pre_q", "pre_p_over_rating", "vm_from", "vm_to", "va_diff",
         "total_load_p", "slack_p",
         "n_out", "out_p_abs_sum", "out_pre_loading_max", "dom_out_p", "dom_out_x", "dom_out_rating",
         "dom_out_is_trafo"]
        + TOPO_COLS
        + ["div_p", "est_post_p", "est_loading"])
PHYSICS_COLS = ["dc_post_loading", "dc_delta", "dc_change"]   # added with physics=True

_TF: TopoFeatures | None = None


def _init_topo(f, t, x):
    global _TF
    _TF = TopoFeatures(f, t, x)


def _topo_job(outs):
    return outs, _TF.get(outs)


def topo_cache(ds: Dataset, cases: np.ndarray, workers: int = 16, path: Path | None = None) -> dict:
    """Topology features for every distinct outage set in `cases` (parallel; cached on disk)."""
    cache: dict = {}
    if path and Path(path).exists():
        with np.load(path, allow_pickle=True) as z:
            cache = z["cache"].item()
    todo = sorted({o for o in ds.outages(cases)} - set(cache))
    if todo:
        args = (ds["br_from"], ds["br_to"], ds["br_x"])
        with Pool(workers, initializer=_init_topo, initargs=args) as pool:
            for outs, val in pool.imap_unordered(_topo_job, todo, chunksize=4):
                cache[outs] = val
        if path:
            np.savez(path, cache=np.array(cache, dtype=object))
    return cache


def build_rows(ds: Dataset, cases: np.ndarray, cache: dict, physics: bool = False):
    """X, y = post - base, case id, branch id and base of each row.

    base is the pre-contingency loading, or with physics=True the DC-change estimate (AC pre + DC change),
    in which case the three DC columns are appended to COLS.
    """
    a = ds.a
    nb = ds.n_branch
    f, t = a["br_from"], a["br_to"]
    rating = a["br_rating"]
    static = np.c_[a["br_kind"] == TRAFO, a["br_r"], a["br_x"], a["br_b"], rating,
                   a["bus_kv"][f], a["bus_kv"][t]].astype(np.float32)
    scored = ds.scored(cases)
    n_rows = int(scored.sum())
    cols_n = len(COLS) + (len(PHYSICS_COLS) if physics else 0)
    X = np.empty((n_rows, cols_n), np.float32)
    base_of = np.empty(n_rows, np.float32)
    y = np.empty(n_rows, np.float32)
    case_of = np.empty(n_rows, np.int64)
    br_of = np.empty(n_rows, np.int64)
    pos = 0
    for i, c in enumerate(cases):
        s = a["case_scenario"][c]
        outs = ds.outages(c)[0]
        m = scored[i]
        k = int(m.sum())
        pre_l, pre_p, pre_q = a["pre_loading"][s], a["pre_p"][s], a["pre_q"][s]
        vm, va = a["pre_vm"][s], a["pre_va"][s]
        topo, w = cache[outs]
        out_p = pre_p[list(outs)]
        div = w @ out_p                                   # signed MW each branch would pick up
        dom = np.argmax(np.abs(w * out_p[None, :]), axis=1)
        dom_k = np.asarray(outs)[dom]
        est_post = pre_p + div
        cols = np.c_[
            static,
            pre_l, pre_p, pre_q, pre_p / rating, vm[f], vm[t], va[f] - va[t],
            np.full(nb, a["load_p"][s].sum()), np.full(nb, a["slack_p"][s]),
            np.full(nb, len(outs)), np.full(nb, np.abs(out_p).sum()), np.full(nb, pre_l[list(outs)].max()),
            np.abs(pre_p[dom_k]), a["br_x"][dom_k], rating[dom_k], a["br_kind"][dom_k] == TRAFO,
            topo,
            div, est_post, np.abs(est_post) / rating * 100,
        ]
        base = pre_l
        if physics:
            dc_post = a["dc_loading"][c]
            dc_delta = dc_post - a["dc_pre_loading"][s]
            base = pre_l + dc_delta
            cols = np.c_[cols, dc_post, dc_delta, base]
        X[pos:pos + k] = cols[m]
        y[pos:pos + k] = a["post_loading"][c][m] - base[m]
        base_of[pos:pos + k] = base[m]
        case_of[pos:pos + k] = c
        br_of[pos:pos + k] = np.flatnonzero(m)
        pos += k
    return X, y, case_of, br_of, base_of
