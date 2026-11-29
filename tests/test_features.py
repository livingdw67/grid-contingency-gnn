"""Checks on the grid arrays, the dataset splits and the topology (detour) features."""
from pathlib import Path

import numpy as np
import pytest

from gridgnn.data import TEST_B, TEST_C, TRAIN, VAL, Dataset
from gridgnn.grid import IMPEDANCE
from gridgnn.topo import TopoFeatures

DATA = Path(__file__).resolve().parents[1] / "data" / "gen" / "case118_s300_seed0.npz"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="run python -m gridgnn.generate first")


@pytest.fixture(scope="module")
def ds():
    return Dataset.load(DATA)


@pytest.fixture(scope="module")
def tf(ds):
    return TopoFeatures(ds["br_from"], ds["br_to"], ds["br_x"])


def test_grid_shape(ds):
    assert ds.n_bus == 118 and ds.n_branch == 186
    assert (ds["br_kind"] == IMPEDANCE).sum() == 2
    assert len(ds["outage_candidates"]) == 177


def test_unseen_outages_never_in_training(ds):
    train_out = set(ds["case_out1"][ds.cases(TRAIN)])
    for sid in (VAL, TEST_B):
        assert not train_out & set(ds["case_out1"][ds.cases(sid)])
    assert (ds["case_out2"][ds.cases(TRAIN)] == -1).all()
    assert (ds["case_out2"][ds.cases(TEST_C)] >= 0).all()


def test_scenarios_do_not_cross_splits(ds):
    scen = lambda sid: set(ds["case_scenario"][ds.cases(sid)])  # noqa: E731
    assert not scen(TRAIN) & scen(VAL)
    assert not scen(TRAIN) & scen(TEST_B)


def test_detour_conserves_flow(ds, tf):
    """The diverted flow leaving the outaged branch's from-bus along detour branches sums to 1."""
    f, t = ds["br_from"], ds["br_to"]
    for k in ds["outage_candidates"][:40]:
        _, w = tf.get((int(k),))
        u = f[k]
        out_of_u = np.where(f == u, w[:, 0], 0) - np.where(t == u, w[:, 0], 0)
        assert out_of_u.sum() == pytest.approx(1.0, abs=1e-5)


def test_detour_estimate_tracks_ac_flow_change(ds, tf):
    """Signed diverted flow should correlate with the AC power-flow change in branch flows."""
    cases = ds.cases(TRAIN)[:300]
    est, act = [], []
    for c in cases:
        s = ds["case_scenario"][c]
        k = int(ds["case_out1"][c])
        _, w = tf.get((k,))
        m = ds.scored(np.array([c]))[0]
        est.append((w[:, 0] * ds["pre_p"][s, k])[m])
        act.append((ds["post_p"][c] - ds["pre_p"][s])[m])
    r = np.corrcoef(np.concatenate(est), np.concatenate(act))[0, 1]
    assert r > 0.6, r
