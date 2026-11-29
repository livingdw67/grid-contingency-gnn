"""Bus-graph GNNs for contingency screening: homogeneous and heterogeneous.

Homogeneous: nodes are the 118 buses (loads and generators summed onto their bus); edges are the
in-service branches in both directions, all sharing one message function.
Heterogeneous: buses, generators and loads are separate node types, and lines, transformers and
impedance branches are separate edge types, each with its own message function.

Every case shares the same buses and branch list, so a batch of cases is built on the GPU by offsetting
one directed edge list and dropping each case's outaged branches. The head scores every branch from its
two end buses.

Inputs per case (the same information the tabular model gets): scenario loads, dispatch, pre-contingency
voltages and branch flows, network parameters, and the outage. The outage enters twice: the branch is
removed from the graph, and its pre-contingency flow is placed on its two end buses as the injection
the rest of the network must now carry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, GINEConv, HeteroConv, SAGEConv, TransformerConv
from torch_geometric.utils import scatter

from gridgnn.data import Dataset
from gridgnn.grid import IMPEDANCE, PV, SLACK, TRAFO

CONVS = ["gcn", "sage", "gat", "gatv2", "gine", "transformer"]
EDGE_AWARE = {"gat", "gatv2", "gine", "transformer"}   # gcn uses susceptance as a scalar weight; sage sees none


@dataclass
class GNNConfig:
    physics: bool = False       # DC-change estimate as an input; predict the AC residual from it
    graph: str = "homo"         # "homo" (buses only) or "hetero" (bus / generator / load; line / trafo / impedance)
    conv: str = "gine"
    hidden: int = 128
    layers: int = 8
    heads: int = 4
    dropout: float = 0.0
    aggr: str = "add"           # sage / gine neighbourhood aggregation
    virtual_node: bool = True   # a global node every bus reads from and writes to each layer
    lr: float = 5e-4
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 60
    hot_weight: float = 0.0     # extra loss weight on branches whose true post-contingency loading is >= 90%
    huber_delta: float = 0.25   # in units of the training loading change's standard deviation
    seed: int = 0

    def to_dict(self):
        return asdict(self)


class GridTensors:
    """Everything the batcher needs, on one device."""

    def __init__(self, ds: Dataset, device, physics: bool = False):
        """physics=True: the DC-change estimate is an input on every branch, and the model predicts the
        AC truth's residual from it (instead of the change from pre-contingency loading)."""
        a = ds.a
        self.device = device
        self.physics = physics
        self.nbus, self.nbr = ds.n_bus, ds.n_branch
        f = torch.as_tensor(a["br_from"], device=device)
        t = torch.as_tensor(a["br_to"], device=device)
        self.f, self.t = f, t
        nbus = self.nbus

        # scenario-level bus features [S, bus, 9]
        S = len(a["scenario_id"])
        load_p = np.zeros((S, nbus), np.float32)
        load_q = np.zeros((S, nbus), np.float32)
        gen_p = np.zeros((S, nbus), np.float32)
        gen_vm = np.zeros((S, nbus), np.float32)
        np.add.at(load_p.T, a["load_bus"], a["load_p"].T)
        np.add.at(load_q.T, a["load_bus"], a["load_q"].T)
        np.add.at(gen_p.T, a["gen_bus"], a["gen_p"].T)
        gen_vm[:, a["gen_bus"]] = a["gen_vm"]
        gen_p[:, int(a["slack_bus"])] += a["slack_p"]
        is_pv = np.broadcast_to(a["bus_type"] == PV, (S, nbus))
        is_slack = np.broadcast_to(a["bus_type"] == SLACK, (S, nbus))
        kv = np.broadcast_to(a["bus_kv"] / 345.0, (S, nbus))
        node = np.stack([load_p / 100, load_q / 100, gen_p / 100, gen_vm, is_pv, is_slack, kv,
                         a["pre_vm"], np.deg2rad(a["pre_va"])], -1).astype(np.float32)
        self.scen_node = torch.as_tensor(node, device=device)

        # heterogeneous graph: generator nodes (53 generators + the slack's external grid) and load nodes
        slack = int(a["slack_bus"])
        gp = np.c_[a["gen_p"], a["slack_p"]] / 100
        gv = np.c_[a["gen_vm"], a["pre_vm"][:, slack]]
        self.scen_gen = torch.as_tensor(np.stack([gp, gv], -1).astype(np.float32), device=device)   # [S, 54, 2]
        self.gen_bus = torch.as_tensor(np.r_[a["gen_bus"], slack], device=device)
        self.scen_load = torch.as_tensor(np.stack([a["load_p"] / 100, a["load_q"] / 100], -1).astype(np.float32),
                                         device=device)                                              # [S, 99, 2]
        self.load_bus = torch.as_tensor(a["load_bus"], device=device)
        self.br_kind = torch.as_tensor(a["br_kind"], device=device)

        # branch features: static [br, 6] and scenario-level [S, br, 3]
        rating = np.nan_to_num(a["br_rating"], nan=0.0)
        static = np.c_[a["br_r"], a["br_x"], a["br_b"], rating / 100, a["br_kind"] == TRAFO,
                       a["br_kind"] == IMPEDANCE].astype(np.float32)
        self.static_br = torch.as_tensor(static, device=device)
        self.pre_p = torch.as_tensor(a["pre_p"] / 100, device=device)
        self.pre_q = torch.as_tensor(a["pre_q"] / 100, device=device)
        self.pre_loading = torch.as_tensor(np.nan_to_num(a["pre_loading"]) / 100, device=device)
        self.susceptance = torch.as_tensor(1.0 / (np.abs(a["br_x"]) + 1e-4), device=device)

        # cases
        self.case_scen = torch.as_tensor(a["case_scenario"], device=device)
        self.case_out = torch.as_tensor(np.c_[a["case_out1"], a["case_out2"]], device=device)
        post = a["post_loading"]
        scored = ds.scored(np.arange(len(post)))
        pre_c = np.nan_to_num(a["pre_loading"])[a["case_scenario"]]
        dc_delta = np.nan_to_num(a["dc_loading"]) - np.nan_to_num(a["dc_pre_loading"])[a["case_scenario"]]
        base = pre_c + dc_delta if physics else pre_c                 # what the model's output is added to
        self.base = torch.as_tensor((base / 100).astype(np.float32), device=device)
        self.dc_delta = torch.as_tensor((dc_delta / 100).astype(np.float32), device=device)
        dy = (post - base) / 100
        self.y = torch.as_tensor(np.where(scored, dy, 0.0).astype(np.float32), device=device)
        self.scored = torch.as_tensor(scored, device=device)
        self.hot = torch.as_tensor(scored & (np.nan_to_num(post) >= 90), device=device)

        # directed edges: branch b forward (f->t, sign +1) and backward (t->f, sign -1)
        br = torch.arange(self.nbr, device=device)
        self.e_br = torch.cat([br, br])
        self.e_src = torch.cat([f, t])
        self.e_dst = torch.cat([t, f])
        self.e_sign = torch.cat([torch.ones(self.nbr, device=device), -torch.ones(self.nbr, device=device)])

        # normalisation from training scenarios
        self.node_mu = self.node_sd = self.edge_mu = self.edge_sd = None

    @property
    def node_dim(self):
        return self.scen_node.shape[-1] + 3

    @property
    def edge_dim(self):
        return self.static_br.shape[-1] + 4 + int(self.physics)

    HETERO_BUS_COLS = list(range(4, 12))   # hetero buses drop the load / generator sums (cols 0-3)

    @property
    def hetero_dims(self):
        return {"bus": len(self.HETERO_BUS_COLS), "gen": 2, "load": 2}

    def fit_norm(self, cases: torch.Tensor):
        cases = cases[: min(len(cases), 2048)]
        b = self.batch(cases, normalize=False)
        self.node_mu, self.node_sd = b["x"].mean(0), b["x"].std(0).clamp_min(1e-3)
        self.edge_mu, self.edge_sd = b["edge_attr"].mean(0), b["edge_attr"].std(0).clamp_min(1e-3)
        # keep flags and the direction sign un-normalised
        for idx in (4, 5, 11):
            self.node_mu[idx], self.node_sd[idx] = 0.0, 1.0
        for idx in (4, 5, 9):
            self.edge_mu[idx], self.edge_sd[idx] = 0.0, 1.0
        s = self.case_scen[cases]
        g, ld = self.scen_gen[s].reshape(-1, 2), self.scen_load[s].reshape(-1, 2)
        self.gen_mu, self.gen_sd = g.mean(0), g.std(0).clamp_min(1e-3)
        self.load_mu, self.load_sd = ld.mean(0), ld.std(0).clamp_min(1e-3)
        # the model predicts the loading change in units of its training standard deviation
        self.y_sd = float(self.y[cases][self.scored[cases]].std())

    def batch(self, cases: torch.Tensor, normalize=True, graph: str = "homo") -> dict:
        b = self._batch_homo(cases, normalize)
        if graph == "hetero":
            b.update(self._hetero_parts(cases, b, normalize))
        return b

    def _hetero_parts(self, cases, b, normalize) -> dict:
        B, nbus = len(cases), self.nbus
        s = self.case_scen[cases]
        rows = torch.arange(B, device=self.device)
        ng, nl = len(self.gen_bus), len(self.load_bus)
        xg, xl = self.scen_gen[s].reshape(B * ng, 2), self.scen_load[s].reshape(B * nl, 2)
        if normalize:
            xg, xl = (xg - self.gen_mu) / self.gen_sd, (xl - self.load_mu) / self.load_sd
        g_src = (torch.arange(ng, device=self.device)[None, :] + (rows * ng)[:, None]).reshape(-1)
        g_dst = (self.gen_bus[None, :] + (rows * nbus)[:, None]).reshape(-1)
        l_src = (torch.arange(nl, device=self.device)[None, :] + (rows * nl)[:, None]).reshape(-1)
        l_dst = (self.load_bus[None, :] + (rows * nbus)[:, None]).reshape(-1)

        kind = self.br_kind[b["edge_br"]]
        ei, ea, ew = {}, {}, {}
        for name, k in (("line", 0), ("trafo", TRAFO), ("impedance", IMPEDANCE)):
            m = kind == k
            et = ("bus", name, "bus")
            ei[et], ea[et], ew[et] = b["edge_index"][:, m], b["edge_attr"][m], b["edge_weight"][m]
        ei[("gen", "feeds", "bus")] = torch.stack([g_src, g_dst])
        ei[("bus", "feeds_rev", "gen")] = torch.stack([g_dst, g_src])
        ei[("load", "draws", "bus")] = torch.stack([l_src, l_dst])
        ei[("bus", "draws_rev", "load")] = torch.stack([l_dst, l_src])
        x_bus = b["x"][:, self.HETERO_BUS_COLS]
        return {"x_dict": {"bus": x_bus, "gen": xg, "load": xl}, "edge_index_dict": ei,
                "edge_attr_dict": ea, "edge_weight_dict": ew}

    def _batch_homo(self, cases: torch.Tensor, normalize=True) -> dict:
        B, nbus, nbr = len(cases), self.nbus, self.nbr
        s = self.case_scen[cases]
        outs = self.case_out[cases]                                   # [B, 2], -1 = none
        in_service = torch.ones(B, nbr, dtype=torch.bool, device=self.device)
        rows = torch.arange(B, device=self.device)
        for j in range(2):
            ok = outs[:, j] >= 0
            in_service[rows[ok], outs[ok, j]] = False

        # outage injection on the end buses of each outaged branch
        inj = torch.zeros(B, nbus, 3, device=self.device)
        for j in range(2):
            ok = outs[:, j] >= 0
            k = outs[ok, j]
            r = rows[ok]
            p, q = self.pre_p[s[ok], k], self.pre_q[s[ok], k]
            inj[r, self.f[k], 0] += p
            inj[r, self.t[k], 0] -= p
            inj[r, self.f[k], 1] += q
            inj[r, self.t[k], 1] -= q
            inj[r, self.f[k], 2] += 1
            inj[r, self.t[k], 2] += 1
        x = torch.cat([self.scen_node[s], inj], -1).reshape(B * nbus, -1)

        # directed edges of in-service branches, offset per case
        keep = in_service[:, self.e_br]                               # [B, 2*nbr]
        bi, ei = keep.nonzero(as_tuple=True)
        brs = self.e_br[ei]
        sign = self.e_sign[ei]
        sb = s[bi]
        edge_index = torch.stack([self.e_src[ei] + bi * nbus, self.e_dst[ei] + bi * nbus])
        dyn = [sign * self.pre_p[sb, brs], sign * self.pre_q[sb, brs], self.pre_loading[sb, brs], sign]
        if self.physics:
            dyn.append(self.dc_delta[cases[bi], brs])
        dyn = torch.stack(dyn, -1)
        edge_attr = torch.cat([self.static_br[brs], dyn], -1)
        edge_weight = self.susceptance[brs]

        # branch head inputs: every branch, forward orientation
        allb = torch.arange(nbr, device=self.device)
        br_dyn = [self.pre_p[s], self.pre_q[s], self.pre_loading[s], torch.ones(B, nbr, device=self.device)]
        if self.physics:
            br_dyn.append(self.dc_delta[cases])
        br_attr = torch.cat([self.static_br.expand(B, -1, -1), torch.stack(br_dyn, -1)], -1)
        off = (rows * nbus)[:, None]
        br_src = (self.f[allb][None, :] + off).reshape(-1)
        br_dst = (self.t[allb][None, :] + off).reshape(-1)
        br_attr = br_attr.reshape(B * nbr, -1)

        if normalize:
            x = (x - self.node_mu) / self.node_sd
            edge_attr = (edge_attr - self.edge_mu) / self.edge_sd
            br_attr = (br_attr - self.edge_mu) / self.edge_sd
        return {"x": x, "edge_index": edge_index, "edge_attr": edge_attr, "edge_weight": edge_weight,
                "edge_br": brs,
                "batch": torch.arange(B, device=self.device).repeat_interleave(nbus),
                "br_src": br_src, "br_dst": br_dst, "br_attr": br_attr,
                "y": self.y[cases].reshape(-1), "mask": self.scored[cases].reshape(-1),
                "hot": self.hot[cases].reshape(-1), "B": B}


def _mlp(i, h, o, layers=2):
    mods = []
    d = i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class GridGNN(nn.Module):
    def __init__(self, cfg: GNNConfig, node_dim: int, edge_dim: int):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.node_enc = _mlp(node_dim, h, h)
        self.edge_enc = _mlp(edge_dim, h, h)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(cfg.layers):
            self.convs.append(self._conv(cfg, h))
            self.norms.append(nn.LayerNorm(h))
        if cfg.virtual_node:
            self.vn_mlp = nn.ModuleList([_mlp(h, h, h) for _ in range(cfg.layers)])
            self.vn_norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(cfg.layers)])
        self.out_norm = nn.LayerNorm(h)
        self.head = _mlp(3 * h + h, h, 1, layers=3)
        self.drop = nn.Dropout(cfg.dropout)

    @staticmethod
    def _conv(cfg, h):
        c = cfg.conv
        if c == "gcn":
            return GCNConv(h, h, add_self_loops=True, normalize=True)
        if c == "sage":
            return SAGEConv(h, h, aggr=cfg.aggr)
        if c == "gat":
            return GATConv(h, h // cfg.heads, heads=cfg.heads, edge_dim=h, add_self_loops=False)
        if c == "gatv2":
            return GATv2Conv(h, h // cfg.heads, heads=cfg.heads, edge_dim=h, add_self_loops=False)
        if c == "gine":
            return GINEConv(_mlp(h, h, h), edge_dim=h, train_eps=True, aggr=cfg.aggr)
        if c == "transformer":
            return TransformerConv(h, h // cfg.heads, heads=cfg.heads, edge_dim=h)
        raise ValueError(c)

    def forward(self, b: dict) -> torch.Tensor:
        """Pre-norm residual layers; returns the standardised loading change of every branch."""
        cfg = self.cfg
        x = self.node_enc(b["x"])
        e = self.edge_enc(b["edge_attr"])
        vn = torch.zeros(b["B"], x.shape[1], device=x.device) if cfg.virtual_node else None
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if vn is not None:
                x = x + vn[b["batch"]]
            h = norm(x)
            if cfg.conv == "gcn":
                m = conv(h, b["edge_index"], b["edge_weight"])
            elif cfg.conv == "sage":
                m = conv(h, b["edge_index"])
            else:
                m = conv(h, b["edge_index"], e)
            x = x + self.drop(torch.nn.functional.silu(m))
            if vn is not None:
                pooled = scatter(x, b["batch"], dim=0, dim_size=b["B"], reduce="mean")
                vn = self.vn_norm[i](vn + self.vn_mlp[i](pooled))
        x = self.out_norm(x)
        hs, hd = x[b["br_src"]], x[b["br_dst"]]
        be = self.edge_enc(b["br_attr"])
        return self.head(torch.cat([hs, hd, hs - hd, be], -1)).squeeze(-1)


BRANCH_RELS = [("bus", "line", "bus"), ("bus", "trafo", "bus"), ("bus", "impedance", "bus")]
DEVICE_RELS = [("gen", "feeds", "bus"), ("bus", "feeds_rev", "gen"), ("load", "draws", "bus"),
               ("bus", "draws_rev", "load")]


class GridHeteroGNN(nn.Module):
    """Buses, generators and loads as node types; lines, transformers and impedance branches as separate
    edge types. Branch relations use the configured layer type (each with its own weights); generator and
    load relations use GraphSAGE. Same branch head as the homogeneous model."""

    def __init__(self, cfg: GNNConfig, dims: dict, edge_dim: int):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.enc = nn.ModuleDict({k: _mlp(d, h, h) for k, d in dims.items()})
        self.edge_enc = _mlp(edge_dim, h, h)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(cfg.layers):
            rels = {et: GridGNN._conv(cfg, h) for et in BRANCH_RELS}
            rels.update({et: SAGEConv((h, h), h) for et in DEVICE_RELS})
            self.convs.append(HeteroConv(rels, aggr="sum"))
            self.norms.append(nn.ModuleDict({k: nn.LayerNorm(h) for k in dims}))
        if cfg.virtual_node:
            self.vn_mlp = nn.ModuleList([_mlp(h, h, h) for _ in range(cfg.layers)])
            self.vn_norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(cfg.layers)])
        self.out_norm = nn.LayerNorm(h)
        self.head = _mlp(3 * h + h, h, 1, layers=3)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, b: dict) -> torch.Tensor:
        cfg = self.cfg
        x = {k: self.enc[k](v) for k, v in b["x_dict"].items()}
        kw = {}
        if cfg.conv == "gcn":
            kw["edge_weight_dict"] = b["edge_weight_dict"]
        elif cfg.conv != "sage":
            kw["edge_attr_dict"] = {et: self.edge_enc(v) for et, v in b["edge_attr_dict"].items()}
        vn = torch.zeros(b["B"], cfg.hidden, device=x["bus"].device) if cfg.virtual_node else None
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if vn is not None:
                x["bus"] = x["bus"] + vn[b["batch"]]
            m = conv({k: norm[k](v) for k, v in x.items()}, b["edge_index_dict"], **kw)
            x = {k: x[k] + self.drop(torch.nn.functional.silu(m[k])) if k in m else x[k] for k in x}
            if vn is not None:
                pooled = scatter(x["bus"], b["batch"], dim=0, dim_size=b["B"], reduce="mean")
                vn = self.vn_norm[i](vn + self.vn_mlp[i](pooled))
        x = {"bus": self.out_norm(x["bus"])}
        hs, hd = x["bus"][b["br_src"]], x["bus"][b["br_dst"]]
        be = self.edge_enc(b["br_attr"])
        return self.head(torch.cat([hs, hd, hs - hd, be], -1)).squeeze(-1)


def build_model(cfg: GNNConfig, gt: GridTensors) -> nn.Module:
    if cfg.graph == "hetero":
        return GridHeteroGNN(cfg, gt.hetero_dims, gt.edge_dim)
    return GridGNN(cfg, gt.node_dim, gt.edge_dim)


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
