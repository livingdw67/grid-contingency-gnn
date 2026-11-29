"""Every app page runs without an exception (headless, Streamlit AppTest)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
LAB = Path(__file__).resolve().parents[1] / "results" / "lab" / "runs"
pytestmark = pytest.mark.skipif(not LAB.exists(), reason="run scripts/lab_grid.py first")
PAGES = ["app_pages/build.py", "app_pages/effects.py", "app_pages/inside.py", "app_pages/optuna_lab.py",
         "app_pages/split.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    if page != PAGES[0]:
        at.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_build_page_switches_layer_and_graph():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    for conv in ("sage", "gcn", "gine"):
        at.session_state["lab_conv"] = conv
        at.session_state["lab_graph"] = "homo"
        at.run()
        assert not at.exception, [e.value for e in at.exception]
