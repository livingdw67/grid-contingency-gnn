import numpy as np
import pandas as pd
import streamlit as st

import labdata as ld
import viz
from gridgnn import lab
from gridgnn.grid import IMPEDANCE, TRAFO

ds = ld.dataset()
folds = ld.folds()
pos = ld.layout()

st.caption("Pick one outage under one load scenario and see what the grid does: which branches pick up the "
           "lost flow, which overload, and what the model predicted. Every case here is one the model never "
           "trained on (its fold's unseen outages).")

# which model: the Build page's current one if its predictions are on disk, else the lab default
avail = {k: r for k, r in ld.gnn_results().items() if ld.predictions(k) is not None}
if not avail:
    st.info("No saved predictions yet: run the lab grid first.", icon=":material/hourglass_empty:")
    st.stop()
current = None
if "lab_graph" in st.session_state:
    current = lab.config_key(lab.normalize({
        "graph": st.session_state["lab_graph"], "conv": st.session_state["lab_conv"],
        "layers": st.session_state["lab_layers"], "hidden": st.session_state["lab_hidden"],
        "heads": st.session_state["lab_heads"], "aggr": st.session_state["lab_aggr"],
        "dropout": st.session_state["lab_dropout"], "lr": st.session_state["lab_lr"],
        "epochs": st.session_state["lab_epochs"], "hot_weight": st.session_state["lab_hot_weight"],
        "huber_delta": st.session_state["lab_huber_delta"], "physics": st.session_state["lab_physics"],
        "virtual_node": st.session_state["lab_vn"]}))
keys = sorted(avail, key=lambda k: avail[k]["unseen"]["mae"])
start = current if current in avail else ld.DEFAULT_KEY if ld.DEFAULT_KEY in avail else keys[0]
model_key = st.selectbox("Model", keys, index=keys.index(start),
                         format_func=lambda k: f"{ld.describe(avail[k]['config'])} (MAE {avail[k]['unseen']['mae']:.3f})",
                         help="Models whose cross-validated predictions are saved. The Build page's current model "
                              "is preselected when it has them.")
preds = ld.predictions(model_key)

kind_name = {0: "line", TRAFO: "transformer", IMPEDANCE: "impedance"}
f_, t_ = ds["br_from"], ds["br_to"]


def outage_label(b):
    return f"Branch {b}: {kind_name[int(ds['br_kind'][b])]}, bus {f_[b] + 1} to {t_[b] + 1}"


with st.container(horizontal=True):
    fold = st.segmented_control("Fold", [1, 2, 3], default=1, required=True, key="inside_fold") - 1
    cases = preds[f"fold{fold}_cases"]
    outs = np.unique(ds["case_out1"][cases])
    # default to the outage with the most overloads in this fold, the interesting ones
    post = ds["post_loading"][cases]
    n_over = pd.Series(np.nansum(post > 100, axis=1)).groupby(ds["case_out1"][cases]).sum()
    outage = st.selectbox("Outage", outs.tolist(), index=int(np.argmax(n_over.reindex(outs).values)),
                          format_func=outage_label, key=f"inside_outage_{fold}")
    in_out = cases[ds["case_out1"][cases] == outage]
    scen_ids = ds["case_scenario"][in_out]
    loads = ds["load_p"].sum(1)[scen_ids]
    order = np.argsort(loads)
    pick = st.select_slider("Load scenario (by total load)", options=list(range(len(order))),
                            value=len(order) - 1, format_func=lambda i: f"{loads[order[i]]:,.0f} MW",
                            key=f"inside_scen_{fold}_{outage}")
c = int(in_out[order[pick]])
row = int(np.flatnonzero(cases == c)[0])
s = int(ds["case_scenario"][c])

pre = ds["pre_loading"][s]
true = ds["post_loading"][c]
mine = preds[f"fold{fold}_pred"][row]
dc = pre + ds["dc_loading"][c] - ds["dc_pre_loading"][s]
scored = ds.scored(np.array([c]))[0]

view = st.segmented_control("Show", ["AC truth", "Your model", "DC estimate", "Your model's error"],
                            default="AC truth", required=True, key="inside_view")
value = {"AC truth": true - pre, "Your model": mine - pre, "DC estimate": dc - pre,
         "Your model's error": mine - true}[view]
over = {"AC truth": true, "Your model": mine, "DC estimate": dc, "Your model's error": true}[view] > 100

x, y = pos["x"], pos["y"]
edges = pd.DataFrame({"branch": np.arange(ds.n_branch), "x": x[f_], "y": y[f_], "x2": x[t_], "y2": y[t_],
                      "mx": (x[f_] + x[t_]) / 2, "my": (y[f_] + y[t_]) / 2,
                      "kind": [kind_name[int(k)] for k in ds["br_kind"]], "pre": pre,
                      "post": {"AC truth": true, "Your model": mine, "DC estimate": dc,
                               "Your model's error": mine}[view],
                      "delta": np.nan_to_num(value), "out": np.arange(ds.n_branch) == outage,
                      "overload": np.nan_to_num(over, nan=False).astype(bool) & scored})
edges["absdelta"] = edges["delta"].abs()
nodes = pd.DataFrame({"bus": np.arange(ds.n_bus) + 1, "x": x, "y": y})
limit = float(max(np.nanquantile(np.abs(true - pre)[scored], 0.99), 5.0))

left, right = st.columns([3, 2], gap="large")
with left:
    title = {"AC truth": "Loading change, AC power flow (the truth)", "Your model": "Loading change, your model",
             "DC estimate": "Loading change, DC estimate", "Your model's error": "Your model minus the truth"}[view]
    st.altair_chart(viz.grid_map(edges, nodes, limit, title), alt=f"118-bus grid map: {title}")
    st.caption("Dashed white: the outaged branch. Amber: loading rises; teal: it falls; thicker means a bigger "
               "change. White rings: branches above 100% (on the error view, the true overloads). Layout is "
               "Kamada-Kawai on the network graph, not geography.")
with right:
    m = scored
    tp = int(((true > 100) & (mine > 100) & m).sum())
    fn = int(((true > 100) & ~(mine > 100) & m).sum())
    fp = int((~(true > 100) & (mine > 100) & m).sum())
    st.metric("Overloads in this case", f"{int(((true > 100) & m).sum())}", border=True,
              help="Branches the AC power flow puts above 100% of rating after the outage.")
    a, b = st.columns(2)
    a.metric("Your model caught", f"{tp}", border=True, delta=f"{fn} missed" if fn else "none missed",
             delta_color="inverse" if fn else "off")
    b.metric("False alarms", f"{fp}", border=True)
    a.metric("Your model's error", f"{np.nanmean(np.abs(mine - true)[m]):.3f}", border=True,
             help="MAE over this case's branches, points of loading.")
    b.metric("DC estimate's error", f"{np.nanmean(np.abs(dc - true)[m]):.3f}", border=True)
    st.subheader("Biggest changes", anchor=False)
    top = np.argsort(-np.nan_to_num(np.abs(true - pre)))[:10]
    st.dataframe(pd.DataFrame({"Branch": top, "Kind": [kind_name[int(ds["br_kind"][i])] for i in top],
                               "Before": pre[top], "Truth": true[top], "Your model": mine[top], "DC": dc[top]}),
                 hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="%.1f")
                                for k in ("Before", "Truth", "Your model", "DC")})
    st.caption("Loading in percent of rating, after the outage. The flow that branch "
               f"{outage} carried ({ds['pre_p'][s, outage]:+.0f} MW) has to go somewhere: usually onto the "
               "nearest parallel paths.")
