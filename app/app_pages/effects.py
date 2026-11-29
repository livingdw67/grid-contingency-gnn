import pandas as pd
import streamlit as st

import labdata as ld
import viz

st.caption("A full factorial experiment: every combination of graph approach (2) x layer type (6) x DC input (2) "
           "trained at the lab's default size and settings, all on the same folds. Averaging over the other two "
           "factors gives each factor's main effect; lines that aren't parallel show an interaction (a choice "
           "whose effect depends on another).")

fx = ld.effects()
if fx is None:
    st.info("The factorial grid hasn't been computed yet: run `python scripts/lab_grid.py grid`.",
            icon=":material/hourglass_empty:")
    st.stop()
if fx["cells"] < 24:
    st.warning(f"{fx['cells']} of the 24 cells are computed so far, so averages lean on the cells that exist. "
               "Run `python scripts/lab_grid.py grid` to finish (it skips the cells already done).",
               icon=":material/hourglass_top:")

main, table, con = fx["main"], fx["table"], fx["contrasts"]

st.subheader("Main effects", anchor=False)
cols = st.columns(len(con) + 1)
for i, (f, c) in enumerate(con.items()):
    sig = c["hi"] < 0 or c["lo"] > 0
    cols[i].metric(f"{c['hi_level']} minus {c['lo_level'].lower()}" if f == "graph" else "DC input on minus off",
                   f"{c['diff']:+.3f} MAE", border=True,
                   help=f"Average over {c['pairs']} matched pairs of cells that differ only in this factor. 95% "
                        f"interval {c['lo']:+.3f} to {c['hi']:+.3f}: "
                        + ("clear of zero." if sig else "includes zero, so no clear effect."))
lay = main[main["factor"] == "Layer type"].sort_values("mae")
if len(lay) > 1:
    cols[-1].metric("Best layer type, on average", lay.iloc[0]["level"], border=True,
                    delta=f"{lay.iloc[0]['mae'] - lay.iloc[-1]['mae']:+.3f} vs {lay.iloc[-1]['level']}",
                    delta_color="inverse")
st.altair_chart(viz.effects(main), alt="Mean unseen-outage MAE at each level of each factor, with 95% intervals")
st.caption("Dots: mean unseen-outage MAE over every cell at that level. Bars: 95% interval from resampling the 151 "
           "outages (the same draw for every cell, so levels are compared on the same outages).")

st.subheader("Interactions", anchor=False)
t1, t2, t3 = st.tabs(["Layer type x DC input", "Layer type x graph approach", "Graph approach x DC input"])
order = [ld.CONV_LABELS[k] for k in ld.CONV_LABELS]
with t1:
    st.altair_chart(viz.interaction(fx["two"][("conv", "physics")], "conv", "Layer type", "physics", "DC input",
                                    order), alt="MAE by layer type, one line per DC-input setting")
    st.caption("If the DC input helps every layer type by about the same amount, the lines run parallel. Layers "
               "that can't see edge features (GraphSAGE) or see them only as a weight (GCN) may lean on it more.")
with t2:
    st.altair_chart(viz.interaction(fx["two"][("conv", "graph")], "conv", "Layer type", "graph", "Graph approach",
                                    order), alt="MAE by layer type, one line per graph approach")
    st.caption("Heterogeneous graphs give each relation its own weights. If that only pays for some layer types, "
               "the lines cross.")
with t3:
    st.altair_chart(viz.interaction(fx["two"][("graph", "physics")], "graph", "Graph approach", "physics",
                                    "DC input", ["Homogeneous", "Heterogeneous"]),
                    alt="MAE by graph approach, one line per DC-input setting")

st.subheader("Every cell", anchor=False)
pivot = table.pivot_table(index="conv", columns=["graph", "physics"], values="mae").reindex(order)
pivot.columns = [f"{g}, DC {p.lower()}" for g, p in pivot.columns]
st.dataframe(pivot, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in pivot.columns})
if pivot.isna().any().any():
    st.caption("Empty cells aren't computed yet.")

with st.expander("How to read this, and what it can't tell you", icon=":material/science:"):
    st.markdown("""
**Why a factorial.** Changing one setting at a time can't show interactions, and needs more runs for the same
precision. Crossing every level of every factor means each cell's result feeds every main effect.

**What a main effect is.** The average error at one level, over every combination of the other factors. "DC
input on minus off" compares cells that are identical except for that switch, then averages the 12 differences.

**The interval.** Each bootstrap draw resamples the 151 outages once and rescores every cell on that draw, so
two levels are always compared on the same outages (a paired design). Outages are the unit because that's what
"unseen outage" generalises over.

**Limits.** One training seed per cell (seed noise was about 0.005 MAE in the main study). Small models trained
on 3,000 cases a fold, at one depth and width. And it's exploratory: 24 cells and many comparisons, so treat a
single surprising cell as a lead to check, not a finding. The confirmatory result is the main study's test-set
scoring.
""")
