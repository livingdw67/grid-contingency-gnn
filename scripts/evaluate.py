"""Score every saved run on the test sets once (DESIGN.md), and compare GNNs with XGBoost.

    python scripts/evaluate.py --gnn gine_l8_h128 --baseline xgb_graph_features

Each run's overload threshold comes from its validation predictions. GNN configurations are trained
with several seeds (run names ending _s0, _s1, ...): each seed is compared with the baseline by a paired
cluster bootstrap, and the GNN counts as better only if every seed's interval excludes zero.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import metrics  # noqa: E402
from gridgnn.data import Dataset  # noqa: E402

TEST_SETS = ["test_A", "test_B", "test_C"]
LABELS = {"val": "Validation (unseen outages)", "test_A": "A: seen outages, new loads",
          "test_B": "B: unseen outages (primary)", "test_C": "C: double outages"}


def load_run(path: Path):
    with np.load(path / "predictions.npz") as z:
        return {k: z[k] for k in z.files}


def flat(ds, preds, name):
    """Rows of scored branches: predicted, true, cluster label."""
    c = preds[f"{name}_cases"]
    p = preds[f"{name}_pred"].astype(np.float32)
    true = ds["post_loading"][c]
    m = ds.scored(c) & ~np.isnan(p)
    o1, o2 = ds["case_out1"][c], ds["case_out2"][c]
    cl = np.where(o2 >= 0, o1 * 1000 + o2, o1)
    return p[m], true[m], np.broadcast_to(cl[:, None], m.shape)[m]


def score_run(ds, preds):
    pv, tv, _ = flat(ds, preds, "val")
    thr = metrics.best_threshold(pv, tv)
    out = {"val": metrics.summary(pv, tv, thr)}
    for s in TEST_SETS:
        p, t, _ = flat(ds, preds, s)
        out[s] = metrics.summary(p, t, thr)
    return thr, out


def compare_runs(ds, preds_a, thr_a, preds_b, thr_b):
    out = {}
    for s in TEST_SETS:
        pa, t, cl = flat(ds, preds_a, s)
        pb, tb, clb = flat(ds, preds_b, s)
        assert np.array_equal(t, tb) and np.array_equal(cl, clb), "runs must score the same rows"
        out[s] = metrics.paired_bootstrap(pa, thr_a, pb, thr_b, t, cl)
    return out


def fmt_ci(d):
    return (f"MAE {d['mae_diff']:+.3f} [{d['mae_diff_ci'][0]:+.3f}, {d['mae_diff_ci'][1]:+.3f}], "
            f"F2 {d['f2_diff']:+.3f} [{d['f2_diff_ci'][0]:+.3f}, {d['f2_diff_ci'][1]:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "gen" / "case118_s300_seed0.npz"))
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--gnn", nargs="+", required=True, help="GNN run-name prefixes (without _sN)")
    ap.add_argument("--baselines", nargs="+", default=["xgb_graph_features"],
                    help="runs every GNN seed is compared with")
    ap.add_argument("--others", nargs="*", default=["no_change", "dc_power_flow"], help="table only")
    ap.add_argument("--pairs", nargs="*", default=[], help="extra single-run comparisons, as runA,runB")
    ap.add_argument("--tag", default="", help="suffix for RESULTS<tag>.md and test_metrics<tag>.json")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    ds = Dataset.load(args.data)
    runs = Path(args.runs)

    table, compare, loaded = {}, {}, {}
    for name in dict.fromkeys(args.baselines + args.others + [x for p in args.pairs for x in p.split(",")]):
        loaded[name] = load_run(runs / name)
        thr, table[name] = score_run(ds, loaded[name])
        loaded[name] = (loaded[name], thr)

    for prefix in args.gnn:
        seeds = sorted(p for p in runs.glob(f"{prefix}_s*") if (p / "predictions.npz").exists())
        assert seeds, f"no runs named {prefix}_s*"
        per_seed, vs = [], {b: [] for b in args.baselines}
        for sp in seeds:
            preds = load_run(sp)
            thr, sc = score_run(ds, preds)
            per_seed.append(sc)
            for b in args.baselines:
                vs[b].append(compare_runs(ds, preds, thr, *loaded[b]))
        table[prefix] = {s: {k: {"mean": float(np.mean([r[s][k] for r in per_seed])),
                                 "sd": float(np.std([r[s][k] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0}
                             for k in ("mae", "mae_above_80", "f2", "recall", "precision", "recall_at_95_precision")}
                         for s in ["val"] + TEST_SETS}
        compare[prefix] = {"seeds": [p.name for p in seeds], "vs": {
            b: {s: {"mae_lower_all_seeds": all(c[s]["mae_diff_ci"][1] < 0 for c in cs),
                    "f2_higher_all_seeds": all(c[s]["f2_diff_ci"][0] > 0 for c in cs),
                    "per_seed": [c[s] for c in cs]} for s in TEST_SETS}
            for b, cs in vs.items()}}
    pairs = {p: compare_runs(ds, *loaded[p.split(",")[0]], *loaded[p.split(",")[1]]) for p in args.pairs}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"test_metrics{args.tag}.json").write_bytes(
        json.dumps({"table": table, "compare": compare, "pairs": pairs}, indent=1).encode())

    lines = [f"# Test results{args.tag}", "", "Thresholds for overload detection were chosen on validation; "
             "each test set was scored once. GNN rows: mean ± sd over seeds. MAE in percentage points of "
             "loading; lower is better. F2 for overload detection (loading > 100%); higher is better.", ""]
    for s in ["val"] + TEST_SETS:
        lines += [f"## {LABELS[s]}", "", "| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |",
                  "|---|---|---|---|---|---|"]
        for name, sc in table.items():
            r = sc[s]
            if isinstance(r.get("mae"), dict):
                fmt = lambda k: f"{r[k]['mean']:.3f} ± {r[k]['sd']:.3f}"  # noqa: E731
            else:
                fmt = lambda k: "n/a" if r[k] is None else f"{r[k]:.3f}"  # noqa: E731
            lines.append(f"| {name} | {fmt('mae')} | {fmt('mae_above_80')} | {fmt('f2')} | {fmt('recall')} | "
                         f"{fmt('precision')} |")
        lines.append("")
    lines += ["## Comparisons (paired cluster bootstrap, 95% intervals)", "",
              "Negative MAE difference and positive F2 difference favour the first model.", ""]
    for prefix, c in compare.items():
        for b, sets in c["vs"].items():
            for s in TEST_SETS:
                v = sets[s]
                ivs = "; ".join(fmt_ci(d) for d in v["per_seed"])
                lines.append(f"- **{prefix} minus {b}, {LABELS[s]}** ({v['per_seed'][0]['clusters']} clusters), "
                             f"per seed: {ivs}. Lower MAE on every seed: {v['mae_lower_all_seeds']}; "
                             f"higher F2 on every seed: {v['f2_higher_all_seeds']}.")
    for p, sets in pairs.items():
        a, b = p.split(",")
        for s in TEST_SETS:
            lines.append(f"- **{a} minus {b}, {LABELS[s]}** ({sets[s]['clusters']} clusters): {fmt_ci(sets[s])}.")
    (out / f"RESULTS{args.tag}.md").write_bytes(("\n".join(lines) + "\n").encode())
    print("\n".join(lines))

if __name__ == "__main__":
    main()
