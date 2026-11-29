"""Metrics and the paired cluster bootstrap (DESIGN.md, Targets and metrics).

Everything is computed from per-row arrays: predicted post-contingency loading, true loading, and a
cluster label per row (the outaged branch, or the outage pair for double outages).
"""
from __future__ import annotations

import numpy as np

OVERLOAD = 100.0


def fbeta(tp, fp, fn, beta=2.0):
    b2 = beta * beta
    den = (1 + b2) * tp + b2 * fn + fp
    return np.where(den > 0, (1 + b2) * tp / np.maximum(den, 1e-12), 0.0)


def best_threshold(pred: np.ndarray, true: np.ndarray, beta=2.0) -> float:
    """Threshold on predicted loading that maximizes F-beta for overload detection (true > 100%)."""
    y = true > OVERLOAD
    order = np.argsort(-pred)
    p_sorted, y_sorted = pred[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    fn = y.sum() - tp
    score = fbeta(tp, fp, fn, beta)
    # only cut between distinct predicted values
    last = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    i = int(np.argmax(np.where(last, score, -1)))
    return float(p_sorted[i])


def summary(pred: np.ndarray, true: np.ndarray, thr: float) -> dict:
    y = true > OVERLOAD
    yhat = pred >= thr
    tp, fp, fn = int((y & yhat).sum()), int((~y & yhat).sum()), int((y & ~yhat).sum())
    hot = true > 80
    return {
        "mae": float(np.abs(pred - true).mean()),
        "mae_above_80": float(np.abs(pred - true)[hot].mean()) if hot.any() else None,
        "f2": float(fbeta(tp, fp, fn)),
        "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
        "tp": tp, "fp": fp, "fn": fn, "threshold": thr,
        "recall_at_95_precision": recall_at_precision(pred, true, 0.95),
        "rows": int(len(true)), "overloads": int(y.sum()),
    }


def recall_at_precision(pred, true, target=0.95) -> float:
    y = true > OVERLOAD
    order = np.argsort(-pred)
    tp = np.cumsum(y[order])
    k = np.arange(1, len(y) + 1)
    ok = tp / k >= target
    return float(tp[ok].max() / max(y.sum(), 1)) if ok.any() else 0.0


def _cluster_stats(pred, true, thr, cl):
    """Per-cluster sums: abs error, rows, tp, fp, fn."""
    u, inv = np.unique(cl, return_inverse=True)
    y, yhat = true > OVERLOAD, pred >= thr
    stats = np.zeros((len(u), 5))
    np.add.at(stats[:, 0], inv, np.abs(pred - true))
    np.add.at(stats[:, 1], inv, 1)
    np.add.at(stats[:, 2], inv, y & yhat)
    np.add.at(stats[:, 3], inv, ~y & yhat)
    np.add.at(stats[:, 4], inv, y & ~yhat)
    return u, stats


def paired_bootstrap(pred_a, thr_a, pred_b, thr_b, true, clusters, n=2000, seed=0) -> dict:
    """95% intervals for (A - B) in MAE and F2, resampling whole clusters."""
    u, sa = _cluster_stats(pred_a, true, thr_a, clusters)
    _, sb = _cluster_stats(pred_b, true, thr_b, clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n, len(u)))
    A, B = sa[idx].sum(1), sb[idx].sum(1)          # [n, 5]
    d_mae = A[:, 0] / A[:, 1] - B[:, 0] / B[:, 1]
    d_f2 = fbeta(A[:, 2], A[:, 3], A[:, 4]) - fbeta(B[:, 2], B[:, 3], B[:, 4])
    point_mae = sa[:, 0].sum() / sa[:, 1].sum() - sb[:, 0].sum() / sb[:, 1].sum()
    point_f2 = float(fbeta(*sa[:, 2:].sum(0)) - fbeta(*sb[:, 2:].sum(0)))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    return {"clusters": int(len(u)), "mae_diff": float(point_mae), "mae_diff_ci": q(d_mae),
            "f2_diff": point_f2, "f2_diff_ci": q(d_f2)}


def select_trial(trials: list[dict], mae_slack: float = 1.05) -> dict:
    """DESIGN.md selection rule for every tuned model: the highest validation F2 among completed trials
    whose validation MAE is within `mae_slack` of the best."""
    done = [t for t in trials if t["state"] == "COMPLETE"]
    best_mae = min(t["mae"] for t in done)
    ok = [t for t in done if t["mae"] <= mae_slack * best_mae]
    return max(ok, key=lambda t: (t["f2"], -t["mae"]))