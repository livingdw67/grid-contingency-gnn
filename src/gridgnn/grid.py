"""The IEEE 118-bus grid (PGLib-OPF limits) as arrays: buses, branches, generators, loads.

Branches follow pandapower's internal (ppc) order: lines, then transformers, then impedance elements.
Every array index used elsewhere in the project ("branch id", "bus position") refers to this order.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

LINE, TRAFO, IMPEDANCE = 0, 1, 2
PQ, PV, SLACK = 0, 1, 2

CASE_FILE = Path(__file__).resolve().parents[2] / "data" / "raw" / "pglib_opf_case118_ieee.m"


def load_net(path: Path | str = CASE_FILE):
    """pandapower net for the PGLib case (60 Hz)."""
    import pandapower  # noqa: F401  (import order: pandapower before its converter)
    from pandapower.converter.matpower import from_mpc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return from_mpc(str(path), f_hz=60)


@dataclass(frozen=True)
class Grid:
    """Static description of the network. Bus positions run 0..n_bus-1."""

    n_bus: int
    bus_kv: np.ndarray        # [bus] nominal kV
    bus_type: np.ndarray      # [bus] PQ / PV / SLACK
    br_from: np.ndarray       # [branch] bus position
    br_to: np.ndarray         # [branch] bus position
    br_kind: np.ndarray       # [branch] LINE / TRAFO / IMPEDANCE
    br_r: np.ndarray          # [branch] p.u. on 100 MVA
    br_x: np.ndarray
    br_b: np.ndarray
    br_rating: np.ndarray     # [branch] MVA (nan for impedance branches)
    gen_bus: np.ndarray       # [gen] bus position
    load_bus: np.ndarray      # [load] bus position
    slack_bus: int

    @property
    def n_branch(self) -> int:
        return len(self.br_from)

    def is_connected(self, out: tuple[int, ...] = ()) -> bool:
        """True if the grid stays one island with the given branches out of service."""
        g = nx.MultiGraph()
        g.add_nodes_from(range(self.n_bus))
        keep = np.ones(self.n_branch, bool)
        keep[list(out)] = False
        g.add_edges_from(zip(self.br_from[keep], self.br_to[keep]))
        return nx.is_connected(g)


def build_grid(net) -> Grid:
    """Read the static arrays from a pandapower net (runs one power flow for pandapower's lookups)."""
    import pandapower as pp
    from pandapower.pypower.idx_brch import BR_B, BR_R, BR_X

    net = copy.deepcopy(net)
    pp.runpp(net)
    lookup = net._pd2ppc_lookups["branch"]
    assert lookup["line"] == (0, len(net.line)), lookup
    assert lookup["trafo"][0] == len(net.line), lookup
    ppc_br = net._ppc["branch"]

    pos = {b: i for i, b in enumerate(net.bus.index)}
    sqrt3 = np.sqrt(3.0)

    frm = np.r_[net.line.from_bus.map(pos), net.trafo.hv_bus.map(pos), net.impedance.from_bus.map(pos)]
    to = np.r_[net.line.to_bus.map(pos), net.trafo.lv_bus.map(pos), net.impedance.to_bus.map(pos)]
    kind = np.r_[np.full(len(net.line), LINE), np.full(len(net.trafo), TRAFO),
                 np.full(len(net.impedance), IMPEDANCE)]
    line_rating = (net.line.max_i_ka * net.bus.vn_kv.loc[net.line.from_bus].values * sqrt3
                   * net.line.parallel).values
    rating = np.r_[line_rating, net.trafo.sn_mva.values, np.full(len(net.impedance), np.nan)]
    n_br = len(frm)
    assert ppc_br.shape[0] == n_br, (ppc_br.shape, n_br)

    bus_type = np.full(len(net.bus), PQ)
    bus_type[net.gen.bus.map(pos).values] = PV
    slack = pos[int(net.ext_grid.bus.iloc[0])]
    bus_type[slack] = SLACK

    return Grid(
        n_bus=len(net.bus),
        bus_kv=net.bus.vn_kv.values.astype(np.float32),
        bus_type=bus_type,
        br_from=frm.astype(np.int64),
        br_to=to.astype(np.int64),
        br_kind=kind,
        br_r=ppc_br[:, BR_R].real.astype(np.float32),
        br_x=ppc_br[:, BR_X].real.astype(np.float32),
        br_b=ppc_br[:, BR_B].real.astype(np.float32),
        br_rating=rating.astype(np.float32),
        gen_bus=net.gen.bus.map(pos).values.astype(np.int64),
        load_bus=net.load.bus.map(pos).values.astype(np.int64),
        slack_bus=slack,
    )


def set_branch_service(net, branch: int, in_service: bool, n_line: int, n_trafo: int) -> None:
    """Switch a branch (by branch id) in or out of service."""
    if branch < n_line:
        net.line.iat[branch, net.line.columns.get_loc("in_service")] = in_service
    elif branch < n_line + n_trafo:
        net.trafo.iat[branch - n_line, net.trafo.columns.get_loc("in_service")] = in_service
    else:
        raise ValueError(f"branch {branch} is an impedance element; it is never outaged")
