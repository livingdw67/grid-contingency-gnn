"""Topology features for the tabular baseline, computed with NetworkX once per outage set.

They depend only on which branches are out (not on loads), so they are cached by outage tuple:
177 single outages plus the test pairs.
"""
from __future__ import annotations

from itertools import islice

import networkx as nx
import numpy as np

N_DETOURS = 3
TOPO_COLS = ["hops_to_out", "x_to_out", "shares_bus", "on_detour", "detour_share", "x_out_over_detour",
             "d_betweenness"]


def _bus_graph(br_from, br_to, br_x, keep: np.ndarray) -> nx.Graph:
    """Simple bus graph; parallel branches combine (reactances in parallel)."""
    g = nx.Graph()
    g.add_nodes_from(range(int(max(br_from.max(), br_to.max())) + 1))
    for b in np.flatnonzero(keep):
        u, v, x = int(br_from[b]), int(br_to[b]), abs(float(br_x[b])) + 1e-6
        if g.has_edge(u, v):
            g[u][v]["x"] = 1.0 / (1.0 / g[u][v]["x"] + 1.0 / x)
        else:
            g.add_edge(u, v, x=x)
    return g


def _edge_betweenness(g: nx.Graph) -> dict:
    eb = nx.edge_betweenness_centrality(g, weight="x", normalized=True)
    return {frozenset(e): v for e, v in eb.items()}


class TopoFeatures:
    """Per-outage-set arrays [n_branch, len(TOPO_COLS)] (signed detour share needs the case's flows)."""

    def __init__(self, br_from, br_to, br_x):
        self.f, self.t, self.x = np.asarray(br_from), np.asarray(br_to), np.asarray(br_x)
        self.nb = len(self.f)
        all_on = np.ones(self.nb, bool)
        self.g0 = _bus_graph(self.f, self.t, self.x, all_on)
        self.hops = dict(nx.all_pairs_shortest_path_length(self.g0))
        self.xd = dict(nx.all_pairs_dijkstra_path_length(self.g0, weight="x"))
        self.eb0 = _edge_betweenness(self.g0)
        self.cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}

    def get(self, outs: tuple[int, ...]):
        """(static features [nb, 7], detour weights [nb, len(outs)] with sign = path direction vs branch)."""
        if outs not in self.cache:
            self.cache[outs] = self._compute(outs)
        return self.cache[outs]

    def _compute(self, outs):
        f, t, nb = self.f, self.t, self.nb
        keep = np.ones(nb, bool)
        keep[list(outs)] = False
        g1 = _bus_graph(f, t, self.x, keep)
        eb1 = _edge_betweenness(g1)

        feats = np.zeros((nb, len(TOPO_COLS)), np.float32)
        hops = np.full(nb, 99.0)
        xdist = np.full(nb, 99.0)
        shares = np.zeros(nb)
        for k in outs:
            ends = (int(f[k]), int(t[k]))
            for b in range(nb):
                for u in (int(f[b]), int(t[b])):
                    for v in ends:
                        hops[b] = min(hops[b], self.hops[u][v])
                        xdist[b] = min(xdist[b], self.xd[u][v])
                if f[b] in ends or t[b] in ends:
                    shares[b] = 1
        feats[:, 0], feats[:, 1], feats[:, 2] = hops, xdist, shares

        # detours: three shortest reactance-weighted paths between each outaged branch's ends
        weights = np.zeros((nb, len(outs)), np.float32)
        on_detour = np.zeros(nb)
        x_ratio = np.zeros(nb)
        pair_to_br: dict[frozenset, list[int]] = {}
        for b in np.flatnonzero(keep):
            pair_to_br.setdefault(frozenset((int(f[b]), int(t[b]))), []).append(b)
        for j, k in enumerate(outs):
            u, v = int(f[k]), int(t[k])
            try:
                paths = list(islice(nx.shortest_simple_paths(g1, u, v, weight="x"), N_DETOURS))
            except nx.NetworkXNoPath:
                continue
            px = np.array([sum(g1[a][b]["x"] for a, b in zip(p, p[1:])) for p in paths])
            share = (1 / px) / (1 / px).sum()
            for p, w, xp in zip(paths, share, px):
                for a, b in zip(p, p[1:]):
                    brs = pair_to_br[frozenset((a, b))]
                    sus = np.array([1 / (abs(self.x[q]) + 1e-6) for q in brs])
                    for q, s in zip(brs, sus / sus.sum()):   # parallel branches split by susceptance
                        sign = 1.0 if (f[q], t[q]) == (a, b) else -1.0
                        weights[q, j] += sign * w * s
                        on_detour[q] += 1
                        x_ratio[q] = max(x_ratio[q], abs(self.x[k]) / xp)
        feats[:, 3] = on_detour
        feats[:, 4] = np.abs(weights).sum(1)
        feats[:, 5] = x_ratio
        for b in range(nb):
            e = frozenset((int(f[b]), int(t[b])))
            feats[b, 6] = eb1.get(e, 0.0) - self.eb0.get(e, 0.0)
        return feats, weights
