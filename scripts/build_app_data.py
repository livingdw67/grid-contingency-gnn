"""Build the slim data bundle the deployed app reads (no 92 MB dataset, no PyTorch on Streamlit Cloud).

    python scripts/build_app_data.py

Writes app/data/lab_data.npz: the arrays the app uses, with post-contingency results kept only for the
lab's development cases (45 validation scenarios x 151 outages). Every other case's outcome is blanked,
so the test sets' results are not shipped with the app. Case ids stay the same as in the full dataset,
so the saved lab results (results/lab/runs/*.json) line up with it. Also stores the grid layout and copies
a few models' saved predictions for the case viewer into app/data/preds/.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridgnn import lab  # noqa: E402
from gridgnn.data import VAL, VAL_SEEN, Dataset  # noqa: E402

OUT = ROOT / "app" / "data"
KEEP = ["bus_kv", "bus_type", "br_from", "br_to", "br_kind", "br_r", "br_x", "br_rating", "gen_bus", "load_bus",
        "slack_bus", "outage_candidates", "outage_split", "scenario_id", "scenario_split", "load_p", "pre_loading",
        "dc_pre_loading", "pre_p", "case_scenario", "case_set", "case_out1", "case_out2", "converged"]
PER_CASE = ["post_loading", "dc_loading"]


def main():
    ds = Dataset.load()
    a = ds.a
    lab_rows = np.zeros(len(a["case_set"]), bool)
    lab_rows[np.isin(a["case_set"], [VAL, VAL_SEEN])] = True

    out = {k: a[k] for k in KEEP}
    for k in PER_CASE:
        arr = a[k].astype(np.float32).copy()
        arr[~lab_rows] = np.nan            # only the lab's cases ship with the app
        out[k] = arr

    g = nx.Graph()
    g.add_nodes_from(range(ds.n_bus))
    g.add_edges_from(zip(a["br_from"].tolist(), a["br_to"].tolist()))
    pos = nx.kamada_kawai_layout(g)
    xy = np.array([pos[i] for i in range(ds.n_bus)])
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    out["bus_x"], out["bus_y"] = xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "lab_data.npz", **out)
    print(f"lab_data.npz: {(OUT / 'lab_data.npz').stat().st_size / 1e6:.1f} MB, "
          f"{int(lab_rows.sum())} lab cases of {len(lab_rows)}")

    # predictions for the case viewer: every DC-input grid cell, the lab default and the Optuna Pareto front
    runs = lab.load_results()
    keys = {lab.config_key(lab.LAB_DEFAULT)}
    for r in runs.values():
        c = r.get("config", {})
        if r.get("model") == "gnn" and c.get("physics") and c.get("epochs") == 15 and c.get("layers") == 4 \
                and c.get("hidden") == 128 and c.get("lr") == lab.LAB_DEFAULT["lr"]:
            keys.add(r["key"])
    study = lab.LAB_DIR / "optuna_lab.json"
    if study.exists():
        s = json.loads(study.read_text())
        keys |= {t["key"] for t in s["trials"] if t.get("pareto") and t.get("key")}
    pdir = OUT / "preds"
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir()
    total = 0
    for k in sorted(keys):
        src = lab.LAB_DIR / "runs" / f"{k}_preds.npz"
        if src.exists():
            shutil.copy2(src, pdir / src.name)
            total += src.stat().st_size
    print(f"preds: {len(list(pdir.glob('*.npz')))} models, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
