import pandas as pd
import streamlit as st

import labdata as ld
import viz
from gridgnn import lab

O = lab.OPTIONS
STUDY = ld.optuna_study()
BANDS = ld.suggested_bands(STUDY) if STUDY and STUDY.get("chosen_config") else {}
BEST = STUDY.get("chosen_config") if STUDY else None
N_DONE = len([t for t in STUDY["trials"] if t["state"] == "COMPLETE"]) if STUDY else 0

# numeric settings: label, help. All are select sliders over lab.OPTIONS except depth.
SIZE = {
    "layers": ("Depth: message-passing layers",
               "Each layer lets information travel one more branch. An outage's effect spreads several branches "
               "away, but too many layers blur every bus into the same vector (over-smoothing)."),
    "hidden": ("Width: hidden units per node", "How many numbers describe each bus after every layer."),
    "dropout": ("Dropout", "Share of hidden units switched off at random while training, a guard against overfitting."),
    "lr": ("Learning rate", "Peak step size of the optimiser (one-cycle schedule)."),
    "epochs": ("Epochs", "Passes over each fold's 3,000 training cases. The lab keeps the last epoch."),
    "hot_weight": ("Extra weight on near-limit branches",
                   "Branches whose true loading ends at 90% or more count this many extra times in the loss. "
                   "Overload detection lives there."),
    "huber_delta": ("Huber delta (in standard deviations)",
                    "Errors smaller than this are squared, larger ones count linearly, so a few huge changes "
                    "don't dominate training."),
}


def load(cfg: dict):
    for k in ("graph", "conv", "layers", "hidden", "heads", "aggr", "dropout", "lr", "epochs", "hot_weight",
              "huber_delta"):
        st.session_state[f"lab_{k}"] = cfg[k]
    st.session_state["lab_physics"] = cfg["physics"]
    st.session_state["lab_vn"] = cfg["virtual_node"]


def reset():
    load(lab.LAB_DEFAULT)


def load_optuna():
    load(BEST)


if "lab_graph" not in st.session_state:
    reset()

st.caption("**The task:** when a transmission line or transformer trips, predict the loading of every other "
           "branch and flag the ones pushed past their rating. The models are graph neural networks (PyTorch "
           "Geometric) on the IEEE 118-bus test grid.")
st.caption("Change how the GNN sees the grid and how it's built, then see how it does on outages it never "
           "trained on. Every model is scored by 3-fold cross-validation on 6,795 development cases (151 "
           "outages x 45 load scenarios); the 26 test outages are never used here. Lab models are small (3,000 "
           "training cases a fold), so their errors run higher than the main study's: compare them with each "
           "other.")

positions = {"lab_layers": lambda v: (v - 2) / 8}
for k in ("hidden", "dropout", "lr", "epochs", "hot_weight", "huber_delta"):
    positions[f"lab_{k}"] = (lambda opts: (lambda v: opts.index(v) / (len(opts) - 1)))(O[k])
if BEST:
    st.html(viz.slider_guides(positions, {f"lab_{k}": BEST[k] for k in SIZE},
                              {f"lab_{k}": v for k, v in BANDS.items() if k in SIZE}))

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("How the model sees the grid", anchor=False)
    graph = st.segmented_control("Graph approach", list(ld.GRAPH_LABELS), format_func=ld.GRAPH_LABELS.get,
                                 key="lab_graph", required=True)
    st.caption(ld.GRAPH_HELP[graph])
    st.toggle("DC estimate as an input (physics)", key="lab_physics",
              help="On: every branch also gets the DC power flow's predicted change, and the model learns the "
                   "AC correction on top of it. Off: the model predicts the change from scratch.")
    st.subheader("Layer type", anchor=False)
    conv = st.segmented_control("Message-passing layer", list(ld.CONV_LABELS), format_func=ld.CONV_LABELS.get,
                                key="lab_conv", required=True)
    what, edges = ld.CONV_NOTES[conv]
    st.markdown(f"{what}  \n**Sees edge features (impedance, flows):** {edges}.")
    with st.container(horizontal=True):
        st.segmented_control("Attention heads", O["heads"], key="lab_heads", required=True,
                             disabled=conv not in lab.ATTENTION,
                             help="Attention layers only: several attention patterns in parallel, concatenated.")
        st.segmented_control("Neighbour aggregation", O["aggr"], key="lab_aggr", required=True,
                             disabled=conv not in lab.AGGREGATING,
                             help="GraphSAGE and GINE only: how incoming messages are combined.")
    st.toggle("Virtual node", key="lab_vn",
              help="A hidden node connected to every bus: each layer, every bus writes to it and reads from it, a "
                   "shortcut for effects that travel far.")

with right:
    st.subheader("Size and training", anchor=False)
    for k, (label, help_text) in SIZE.items():
        guide = ""
        if BEST:
            guide = f" Optuna's best: {BEST[k]}." + (f" The 5 best trials: {BANDS[k][0]} to {BANDS[k][1]}."
                                                    if k in BANDS else "")
        if k == "layers":
            st.slider(label, 2, 10, key="lab_layers", help=help_text + guide)
        else:
            st.select_slider(label, O[k], key=f"lab_{k}", help=help_text + guide)
    if BEST:
        st.html(viz.slider_legend(5, N_DONE))

with st.container(horizontal=True):
    st.button("Reset to the lab default", icon=":material/restart_alt:", on_click=reset,
              help="Heterogeneous GATv2 with the DC input: the tuned model's design at lab size.")
    st.button("Load Optuna's best", icon=":material/auto_awesome:", on_click=load_optuna, disabled=not BEST,
              help="The trial the selection rule picked from the lab's Optuna study (see the Optuna page)."
                   if BEST else "The lab's Optuna study hasn't run yet.")

cfg = lab.normalize({
    "graph": st.session_state["lab_graph"], "conv": st.session_state["lab_conv"],
    "layers": st.session_state["lab_layers"], "hidden": st.session_state["lab_hidden"],
    "heads": st.session_state["lab_heads"], "aggr": st.session_state["lab_aggr"],
    "dropout": st.session_state["lab_dropout"], "lr": st.session_state["lab_lr"],
    "epochs": st.session_state["lab_epochs"], "hot_weight": st.session_state["lab_hot_weight"],
    "huber_delta": st.session_state["lab_huber_delta"], "physics": st.session_state["lab_physics"],
    "virtual_node": st.session_state["lab_vn"]})
key = lab.config_key(cfg)
res = ld.results().get(key)
default = ld.results().get(ld.DEFAULT_KEY)
is_default = key == ld.DEFAULT_KEY

st.divider()
st.subheader("How your model did", anchor=False)
st.caption(ld.describe(cfg))

if res is None:
    similar = [r for d, r in ld.nearest(cfg, 20) if r["config"]["graph"] == cfg["graph"]
               and r["config"]["conv"] == cfg["conv"]]
    est = sum(r["seconds"] for r in similar) / len(similar) if similar else 120
    est *= cfg["epochs"] / 15
    if ld.can_train():
        st.info(f"Nobody has trained this one yet. Training it runs all 3 folds (about {est / 60:.0f} min on the "
                "GPU) and saves the result for next time.", icon=":material/model_training:")
        if st.button("Train it now", type="primary", icon=":material/play_arrow:"):
            with st.status("Training 3 folds...", expanded=True) as status:
                ld.train_now(cfg, log=st.write)
                status.update(label="Done", state="complete")
            st.rerun()
    else:
        st.info("This combination isn't in the precomputed set, and the online app can't train models. The closest "
                "ones that are computed are below: set the controls to one of them.", icon=":material/info:")
    rows = [{"Settings that differ": d, "Configuration": ld.describe(r["config"]),
             "Unseen MAE": r["unseen"]["mae"], "F2": r["unseen"]["f2"]} for d, r in ld.nearest(cfg)]
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={"Unseen MAE": st.column_config.NumberColumn(format="%.3f"),
                                "F2": st.column_config.NumberColumn(format="%.3f")})
    st.stop()

refs = {k: v for k, v in ld.REFS.items() if k in ld.results()}
choices = {} if is_default or default is None else {ld.DEFAULT_KEY: "Lab default"}
choices.update(refs)
if st.session_state.get("lab_ref") not in choices:
    st.session_state["lab_ref"] = next(iter(choices))
ref_key = st.segmented_control("Compare with", list(choices), format_func=choices.get, key="lab_ref",
                               required=True)
ref = ld.results()[ref_key]
b = ld.compare(key, ref_key)
outcome, sentence = ld.verdict(b)

scores, verdict_col = st.columns(2, gap="large")
with scores:
    top, bottom = st.columns(2), st.columns(2)
    top[0].metric("Unseen-outage error (MAE)", f"{res['unseen']['mae']:.3f}", border=True,
                  delta=f"{res['unseen']['mae'] - ref['unseen']['mae']:+.3f} vs {choices[ref_key]}",
                  delta_color="inverse",
                  help="Mean absolute error of post-contingency loading, in percentage points, over every branch of "
                       "every validation case whose outage the model never trained on.")
    top[1].metric("Overload detection (F2)", f"{res['unseen']['f2']:.3f}", border=True,
                  delta=f"{res['unseen']['f2'] - ref['unseen']['f2']:+.3f}",
                  help="Flags a branch when predicted loading tops 100%. F2 weighs a missed overload four times a "
                       "false alarm.")
    bottom[0].metric("Seen outages, new loads (MAE)", f"{res['seen']['mae']:.3f}", border=True,
                     help="The same outages the model trained on, under load scenarios it didn't. The gap to the "
                          "unseen score is how much the model memorises outages.")
    bottom[1].metric("Training time, 3 folds", f"{res['seconds'] / 60:.1f} min", border=True,
                     help=f"{res['folds'][0]['params']:,} parameters, on the RTX 5060.")
with verdict_col:
    alert = {"better": st.success, "worse": st.warning, "tie": st.info}[outcome]
    alert(f"{sentence} 95% interval for the difference: {b['mae_ci'][0]:+.3f} to {b['mae_ci'][1]:+.3f} points. "
          f"F2 difference {b['f2_diff']:+.3f} ({b['f2_ci'][0]:+.3f} to {b['f2_ci'][1]:+.3f}).",
          title={"better": f"Better than {choices[ref_key]}", "worse": f"Worse than {choices[ref_key]}",
                 "tie": "No real difference"}[outcome],
          icon={"better": ":material/trending_down:", "worse": ":material/trending_up:",
                "tie": ":material/balance:"}[outcome])
    with st.expander("About this test: a paired bootstrap over outages", icon=":material/science:"):
        st.markdown(f"""
**Why it's needed.** Two models' errors never match exactly, so "0.01 lower" on its own says nothing:
a different set of outages could flip it.

**What it does.** Both models were scored on the same {b['outages']} outages (the same folds, so the
comparison is paired). It resamples whole outages, with replacement, 2,000 times, and recomputes the
difference each time. The middle 95% of those differences is the interval.

**In plain terms.** Entirely below zero: your model's errors are reliably smaller. Entirely above: reliably
larger. Across zero: can't tell them apart on these outages.

**Assumptions.** Outages are the unit: the {len(ld.folds()['scenario_group'])} load scenarios of one outage
move together, so they're resampled as a block rather than counted as independent cases. It treats the
outages as a sample of outages like them, and it can't see seed-to-seed training noise (about 0.005 MAE in
the main study). This is exploratory: many configurations are compared here, so a lone "better" can be
luck.
""")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Learning curves", anchor=False)
    st.caption("Unseen-outage error after each epoch: one thin line per fold, the thick line their mean. The dashed "
               "line is DC change, the operators' estimate. A curve still falling at the end wants more epochs; one "
               "that turns up is overfitting.")
    dc = ld.results().get("dc_change")
    ch = viz.curves(ld.curves(res), dc["unseen"]["mae"] if dc else None, "DC change")
    if ch is not None:
        st.altair_chart(ch, alt="Validation error by epoch for each fold")
with right:
    st.subheader("Against the others", anchor=False)
    rows = [{"name": viz.YOURS, "role": viz.YOURS, "mae": res["unseen"]["mae"], "f2": res["unseen"]["f2"],
             "seen": res["seen"]["mae"], "unseen": res["unseen"]["mae"]}]
    if default and not is_default:
        rows.append({"name": viz.DEFAULT, "role": viz.DEFAULT, "mae": default["unseen"]["mae"],
                     "f2": default["unseen"]["f2"], "seen": default["seen"]["mae"], "unseen": default["unseen"]["mae"]})
    for k, label in refs.items():
        r = ld.results()[k]
        rows.append({"name": label, "role": "ref", "mae": r["unseen"]["mae"], "f2": r["unseen"]["f2"],
                     "seen": r["seen"]["mae"], "unseen": r["unseen"]["mae"]})
    frame = pd.DataFrame(rows)
    st.altair_chart(viz.compare(frame), alt="Unseen-outage MAE for your model and the references")
    st.caption("In the lab, XGBoost with hand-built graph features and the DC input tends to lead: its features "
               "need little data, and lab models see only about 3,000 cases a fold. In the main study, with "
               "26,000 training cases, the GNN led on unseen and double outages. How much data a model needs "
               "is part of the choice.")
    st.caption("Seen vs unseen outages: the further apart, the more the model leans on having seen the outage.")
    keep = [viz.YOURS, viz.DEFAULT, ld.REFS["xgb_graph_features_physics"], ld.REFS["dc_change"]]
    st.altair_chart(viz.gap(frame[frame["name"].isin(keep)]), alt="Seen-outage and unseen-outage error per model")

with st.expander("Each fold", icon=":material/table_rows:"):
    st.dataframe(pd.DataFrame([{"Fold": f["fold"] + 1, "Unseen MAE": f["unseen"]["mae"], "Unseen F2": f["unseen"]["f2"],
                                "Overloads": f["unseen"]["overloads"], "Seen MAE": f["seen"]["mae"],
                                "Seconds": f["seconds"]} for f in res["folds"]]), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("Unseen MAE", "Unseen F2", "Seen MAE")} |
                 {"Seconds": st.column_config.NumberColumn(format="%.0f")})
