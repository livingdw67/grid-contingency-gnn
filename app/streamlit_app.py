"""GNN Lab: learn graph neural networks by changing them and watching what happens.

Run (in WSL, so "Train it now" can use the GPU):
    bash scripts/wsl.sh streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))   # pages import labdata and viz from here

st.set_page_config(page_title="GNN Lab: grid contingency screening", page_icon=":material/hub:", layout="wide")

page = st.navigation([
    st.Page("app_pages/build.py", title="Build a model", icon=":material/tune:", default=True),
    st.Page("app_pages/effects.py", title="What matters", icon=":material/insights:"),
    st.Page("app_pages/inside.py", title="Look inside a case", icon=":material/hub:"),
    st.Page("app_pages/optuna_lab.py", title="Optuna study", icon=":material/auto_awesome:"),
    st.Page("app_pages/split.py", title="How the data is split", icon=":material/grid_view:"),
], position="top")

# Keep the Build page's settings when visiting other pages: Streamlit drops a widget's state when its page
# isn't drawn, unless the key is re-assigned on every run.
for k in [k for k in st.session_state if k.startswith("lab_")]:
    st.session_state[k] = st.session_state[k]

st.title(page.title, anchor=False)
page.run()
