"""Batching and model checks for the GNN (run in the WSL training environment; CPU is enough)."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from gridgnn.data import TEST_C, TRAIN, Dataset  # noqa: E402
from gridgnn.gnn import CONVS, GNNConfig, GridTensors, build_model  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "gen" / "case118_s300_seed0.npz"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="run python -m gridgnn.generate first")


@pytest.fixture(scope="module")
def ds():
    return Dataset.load(DATA)


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "physics"])
def gt(ds, request):
    g = GridTensors(ds, torch.device("cpu"), physics=request.param)
    g.fit_norm(torch.as_tensor(ds.cases(TRAIN)[:512]))
    return g


def test_outaged_branches_leave_the_graph(ds, gt):
    cases = torch.as_tensor(ds.cases(TEST_C)[:8])           # double outages
    b = gt.batch(cases)
    for i, c in enumerate(cases.tolist()):
        outs = {int(ds["case_out1"][c]), int(ds["case_out2"][c])}
        in_case = (b["edge_index"][0] // gt.nbus) == i
        present = set(b["edge_br"][in_case].tolist())
        assert not outs & present
        assert len(present) == gt.nbr - 2                    # every other branch, both directions
        assert int(in_case.sum()) == 2 * (gt.nbr - 2)


def test_outage_injection_balances(ds, gt):
    cases = torch.as_tensor(ds.cases(TRAIN)[:16])
    b = gt.batch(cases, normalize=False)
    inj = b["x"].reshape(len(cases), gt.nbus, -1)[..., 9]   # P injection column
    assert torch.allclose(inj.sum(1), torch.zeros(len(cases)), atol=1e-5)


def test_hetero_edge_types_cover_all_branches(ds, gt):
    cases = torch.as_tensor(ds.cases(TRAIN)[:4])
    b = gt.batch(cases, graph="hetero")
    n_branch_edges = sum(v.shape[1] for k, v in b["edge_index_dict"].items() if k[0] == k[2] == "bus")
    assert n_branch_edges == b["edge_index"].shape[1]
    assert b["x_dict"]["gen"].shape == (4 * 54, 2) and b["x_dict"]["load"].shape == (4 * 99, 2)


def test_base_matches_definition(ds, gt):
    c = ds.cases(TRAIN)[:50]
    pre = np.nan_to_num(ds.pre_loading(c))
    expect = pre
    if gt.physics:
        expect = pre + np.nan_to_num(ds["dc_loading"][c]) - np.nan_to_num(ds["dc_pre_loading"][ds["case_scenario"][c]])
    assert np.allclose(gt.base[torch.as_tensor(c)].numpy() * 100, expect, atol=1e-3)


@pytest.mark.parametrize("graph", ["homo", "hetero"])
@pytest.mark.parametrize("conv", CONVS)
def test_every_model_runs_and_scores_every_branch(ds, gt, graph, conv):
    cfg = GNNConfig(graph=graph, conv=conv, hidden=32, layers=2, heads=2, physics=gt.physics)
    model = build_model(cfg, gt)
    b = gt.batch(torch.as_tensor(ds.cases(TRAIN)[:3]), graph=graph)
    out = model(b)
    assert out.shape == (3 * gt.nbr,) and torch.isfinite(out).all()
