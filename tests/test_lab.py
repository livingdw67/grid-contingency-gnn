"""The lab's folds: no leakage in either direction, and every development outage scored once."""
from pathlib import Path

import numpy as np
import pytest

from gridgnn import lab
from gridgnn.data import TEST_B, Dataset

DATA = Path(__file__).resolve().parents[1] / "data" / "gen" / "case118_s300_seed0.npz"
FOLDS = lab.LAB_DIR / "folds.json"
pytestmark = pytest.mark.skipif(not (DATA.exists() and FOLDS.exists()), reason="needs data and lab folds")


@pytest.fixture(scope="module")
def ds():
    return Dataset.load(DATA)


@pytest.fixture(scope="module")
def folds():
    return lab.load_folds(FOLDS)


def test_no_leakage_between_train_and_scored(ds, folds):
    for i in range(folds["k"]):
        fc = lab.fold_cases(ds, folds, i)
        tr_out, tr_scen = set(ds["case_out1"][fc["train"]]), set(ds["case_scenario"][fc["train"]])
        assert not tr_out & set(ds["case_out1"][fc["unseen"]]), "unseen outages appear in training"
        assert not tr_scen & set(ds["case_scenario"][fc["unseen"]]), "unseen-cell scenarios appear in training"
        assert not tr_scen & set(ds["case_scenario"][fc["seen"]]), "seen-cell scenarios appear in training"
        assert set(ds["case_out1"][fc["seen"]]) <= tr_out, "seen cell should reuse training outages"


def test_every_outage_and_scenario_scored_once(ds, folds):
    unseen = np.concatenate([lab.fold_cases(ds, folds, i)["unseen"] for i in range(folds["k"])])
    assert len(unseen) == len(set(unseen.tolist()))
    assert len(set(ds["case_out1"][unseen])) == folds["n_outages"] == 151
    assert len(set(ds["case_scenario"][unseen])) == folds["n_scenarios"] == 45


def test_lab_never_uses_test_outages(ds, folds):
    test_out = set(ds["case_out1"][ds.cases(TEST_B)])
    assert not test_out & set(folds["outage_group"])


def test_folds_are_balanced(folds):
    sizes = np.bincount(list(folds["outage_group"].values()))
    assert sizes.max() - sizes.min() <= 1


def test_normalize_gives_equivalent_configs_one_key():
    a = lab.normalize({"conv": "gcn", "heads": 8, "aggr": "max"})
    b = lab.normalize({"conv": "gcn"})
    assert lab.config_key(a) == lab.config_key(b)
    assert lab.config_key(lab.normalize({"conv": "gat", "heads": 8})) != lab.config_key(lab.normalize({"conv": "gat"}))
