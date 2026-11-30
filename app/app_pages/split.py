import numpy as np
import pandas as pd
import streamlit as st

import labdata as ld
import viz
from gridgnn.data import SET_NAMES

ds = ld.dataset()
folds = ld.folds()

st.caption("Every case is one outage under one load scenario, so a case can leak information two ways: through "
           "its outage and through its load scenario. Both splits below keep both apart.")

st.subheader("The main study: one split, scored once", anchor=False)
rows = []
labels = {"train": "Training", "val": "Validation (tuning, model choice)", "val_seen": "Validation, seen outages",
          "test_A_seen_outages": "Test A: seen outages, new loads",
          "test_B_unseen_outages": "Test B: unseen outages (primary)",
          "test_C_double_outages": "Test C: double outages"}
for sid, name in enumerate(SET_NAMES):
    c = ds.cases(sid)
    rows.append({"Set": labels[name], "Cases": len(c), "Outages (distinct)": len(set(ds.outages(c))),
                 "Load scenarios": len(np.unique(ds["case_scenario"][c]))})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("For test C, each outage is a pair of branches out at the same time.")
st.markdown("""
- **Outages** that don't split the grid into islands (177) were dealt 124 / 27 / 26 into train / validation / test.
  Test B's 26 outages never appear in training or validation.
- **Load scenarios** (300) were dealt 210 / 45 / 45 the same way, so test cases also run under loads the model
  never saw.
- Test sets were scored **once**, after every model and setting was fixed. That's why the lab below never
  touches them.
""")

st.subheader("The lab: 3-fold cross-validation, grouped two ways", anchor=False)
st.markdown(f"""
The lab uses only development data: the 45 validation load scenarios, which were run against all
{folds['n_outages']} development outages (a complete cross of {folds['n_outages'] * folds['n_scenarios']:,} cases).
Outages and scenarios are each dealt into {folds['k']} groups. For fold *i*: train on outage groups other
than *i* under scenario groups other than *i*; score on outage group *i* under scenario group *i*.
""")
cases = np.r_[ds.cases(1), ds.cases(2)]
og = np.array([folds["outage_group"][int(o)] for o in ds["case_out1"][cases]])
sg = np.array([folds["scenario_group"][int(s)] for s in ds["case_scenario"][cases]])
cells = []
for i in range(folds["k"]):
    for g in range(folds["k"]):
        for h in range(folds["k"]):
            role = ("Scored: unseen outages" if g == i and h == i else "Scored: seen outages, new loads"
                    if h == i else "Not used in this fold" if g == i else "Train")
            cells.append({"fold": f"Fold {i + 1}", "out": g + 1, "scen": h + 1, "role": role,
                          "cases": int(((og == g) & (sg == h)).sum())})
st.altair_chart(viz.fold_map(pd.DataFrame(cells)), alt="Which outage-group x scenario-group cells train and "
                "score in each fold")
st.markdown("""
- **Every outage and every scenario is scored as unseen exactly once** across the three folds, so the lab's
  score covers all 151 development outages instead of the 27 a single validation set has.
- The cells that share a scenario group but not an outage group (**seen outages, new loads**) cost nothing extra
  and show how much a model relies on having seen the outage.
- Cells that pair the scored outage group with training scenario groups are left out of that fold. Training on
  them would leak the scored outages; scoring them would reuse training load scenarios.
- Groups are dealt with a fixed seed. Outages are stratified by how many overloads they cause, so each fold gets
  some severe ones; scenarios by total load. The assignment is committed in `results/lab/folds.json`.
- Training runs a fixed number of epochs and overloads are flagged at exactly 100%, so nothing is chosen on the
  scored cases. Choosing the best epoch on them would flatter every model.
""")

st.subheader("Why not plain k-fold over cases?", anchor=False)
res = ld.results()
d = res.get(ld.DEFAULT_KEY)
x = res.get("xgb_graph_features_physics")
if d and x:
    st.markdown(f"""
A random k-fold would scatter each outage's 45 cases across every fold, so nearly every scored case would have
its outage in training. Those cases score like the **seen** column, not the unseen one:

| Model | Seen outages, new loads | Unseen outages |
|---|---|---|
| Lab default GNN | {d['seen']['mae']:.3f} | {d['unseen']['mae']:.3f} |
| XGBoost + graph features + DC | {x['seen']['mae']:.3f} | {x['unseen']['mae']:.3f} |

Plain k-fold would report the left column and call it generalisation. XGBoost's gap is the bigger one: its
outage-specific features let it memorise outages it has seen.
""")
else:
    st.info("Run the lab references and grid to fill in this comparison.", icon=":material/hourglass_empty:")

with st.expander("Does sampling 45 scenarios lose anything?", icon=":material/science:"):
    st.markdown("""
The 45 scenarios were drawn at random before anything was trained, from the same load distribution as the
rest, so they're a fair sample. What the lab gives up is training-set size: about 3,000 cases a fold against the
main study's 26,000, so lab errors run higher. Rankings between configurations are what the lab is for; for the
real accuracy of the chosen design, the main study's test scoring is the number.
""")
