import pandas as pd
import streamlit as st

import labdata as ld
import viz

study = ld.optuna_study()
st.caption("Optuna searched the lab's settings with two goals at once: low unseen-outage error (MAE) and good "
           "overload detection (F2), scored by the same 3-fold cross-validation as every model in the lab. "
           "Its picks become the violet marks on the Build page's sliders.")

if not study or not any(t["state"] == "COMPLETE" for t in study["trials"]):
    st.info("The lab's Optuna study hasn't run yet: `python scripts/lab_optuna.py --trials 20` (resumable; about "
            "2 minutes a trial on the GPU).", icon=":material/hourglass_empty:")
    st.stop()

trials = [t for t in study["trials"] if t["state"] == "COMPLETE"]
df = pd.DataFrame([{"number": t["number"], "mae": t["mae"], "f2": t["f2"], "pareto": t["pareto"],
                    "seconds": t.get("seconds"), "desc": ld.describe(t["config"]), "config": t["config"]}
                   for t in trials])
chosen = study.get("chosen")
best = df.loc[df["number"] == chosen].iloc[0] if chosen is not None else None

c1, c2, c3 = st.columns(3)
c1.metric("Trials", f"{len(df)}", border=True, help="Completed trials. Each is a full 3-fold cross-validation.")
c2.metric("On the Pareto front", f"{int(df['pareto'].sum())}", border=True,
          help="Trials no other trial beats on both MAE and F2 at once.")
if best is not None:
    c3.metric("Chosen trial", f"#{chosen}", border=True,
              help="The selection rule from the main study: the highest F2 among trials within 5% of the best MAE.")
    st.success(f"**Chosen: trial {chosen}.** {best['desc']}. Unseen MAE {best['mae']:.3f}, F2 {best['f2']:.3f}.",
               icon=":material/auto_awesome:")


left, right = st.columns(2, gap="large")
with left:
    st.subheader("Error against overload detection", anchor=False)
    st.altair_chart(viz.optuna_scatter(df, "mae", "Unseen MAE (points), lower is better", "f2",
                                       "F2, higher is better", chosen), alt="Optuna trials: MAE against F2")
    st.caption("Down-and-right is worse on both. The violet front is the trade-off: moving along it buys F2 with "
               "MAE. The ringed dot is the chosen trial.")
with right:
    st.subheader("Error against training time", anchor=False)
    st.altair_chart(viz.optuna_scatter(df, "seconds", "Training time, 3 folds (seconds)", "mae",
                                       "Unseen MAE (points)", chosen), alt="Optuna trials: training time against MAE")
    st.caption("Bigger models cost more time. If the cheap dots sit as low as the expensive ones, the extra size "
               "isn't buying anything.")

if study.get("importance_mae"):
    st.subheader("Which settings moved the error", anchor=False)
    st.altair_chart(viz.importance(study["importance_mae"]), alt="Optuna parameter importance for MAE")
    st.caption("fANOVA importance: how much of the variation in MAE across trials each setting explains. With "
               "this few trials it's a rough guide, and it only covers the ranges Optuna tried.")

st.subheader("Every trial", anchor=False)
st.caption("Select a row and load it into the Build page to see its curves and comparisons.")
show = df.sort_values("mae")[["number", "desc", "mae", "f2", "seconds", "pareto"]]
event = st.dataframe(show, hide_index=True, on_select="rerun", selection_mode="single-row", key="optuna_table",
                     column_config={"number": "Trial", "desc": "Configuration",
                                    "mae": st.column_config.NumberColumn("Unseen MAE", format="%.3f"),
                                    "f2": st.column_config.NumberColumn("F2", format="%.3f"),
                                    "seconds": st.column_config.NumberColumn("Seconds", format="%.0f"),
                                    "pareto": "Pareto"})
sel = event.selection.rows if event else []
if sel:
    cfg = df.set_index("number").loc[show.iloc[sel[0]]["number"], "config"]
    if st.button(f"Open trial {show.iloc[sel[0]]['number']} in Build a model", icon=":material/open_in_new:"):
        for k in ("graph", "conv", "layers", "hidden", "heads", "aggr", "dropout", "lr", "epochs", "hot_weight",
                  "huber_delta"):
            st.session_state[f"lab_{k}"] = cfg[k]
        st.session_state["lab_physics"] = cfg["physics"]
        st.session_state["lab_vn"] = cfg["virtual_node"]
        st.switch_page("app_pages/build.py")
