"""Generate the contingency dataset (see DESIGN.md).

    python -m gridgnn.generate --scenarios 300 --workers 20

For each load scenario: sample loads, run AC optimal power flow for the dispatch, then for every
contingency assigned to that scenario run AC power flow (truth) and DC power flow (baseline) with the
outaged branches out of service. Writes one compressed .npz with static, per-scenario and per-case arrays.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gridgnn.grid import IMPEDANCE, build_grid, load_net, set_branch_service

# case sets
TRAIN, VAL, VAL_SEEN, TEST_A, TEST_B, TEST_C = range(6)
SET_NAMES = ["train", "val", "val_seen", "test_A_seen_outages", "test_B_unseen_outages", "test_C_double_outages"]
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
LOAD_SCALE = (0.85, 1.15)
LOAD_SIGMA = 0.08
N2_PER_TEST_SCENARIO = 40

_BASE = None   # set in each worker by _init


def split3(n: int, rng: np.random.Generator) -> np.ndarray:
    """0/1/2 labels for train/val/test in SPLIT_FRACTIONS, in random order."""
    n_tr = int(round(SPLIT_FRACTIONS[0] * n))
    n_va = int(round(SPLIT_FRACTIONS[1] * n))
    lab = np.r_[np.zeros(n_tr, int), np.ones(n_va, int), np.full(n - n_tr - n_va, 2)]
    return rng.permutation(lab)


def plan_cases(grid, n_scen: int, seed: int):
    """Which contingencies each scenario gets, following the splits in DESIGN.md."""
    rng = np.random.default_rng(seed)
    cand = np.array([b for b in range(grid.n_branch)
                     if grid.br_kind[b] != IMPEDANCE and grid.is_connected((b,))])
    out_split = split3(len(cand), rng)
    scen_split = split3(n_scen, rng)
    out_tr, out_va, out_te = (cand[out_split == k] for k in range(3))

    plan = {s: [] for s in range(n_scen)}
    for s in range(n_scen):
        if scen_split[s] == 0:
            plan[s] += [(TRAIN, b, -1) for b in out_tr]
        elif scen_split[s] == 1:
            plan[s] += [(VAL, b, -1) for b in out_va] + [(VAL_SEEN, b, -1) for b in out_tr]
        else:
            plan[s] += [(TEST_A, b, -1) for b in out_tr] + [(TEST_B, b, -1) for b in out_te]
            pairs = set()
            while len(pairs) < N2_PER_TEST_SCENARIO:
                a, b = sorted(rng.choice(cand, 2, replace=False).tolist())
                if (a, b) not in pairs and grid.is_connected((a, b)):
                    pairs.add((a, b))
            plan[s] += [(TEST_C, a, b) for a, b in sorted(pairs)]
    return cand, out_split, scen_split, plan


def _init(case_path: str):
    global _BASE
    warnings.filterwarnings("ignore")
    net = load_net(case_path)
    _BASE = {"net": net, "grid": build_grid(net),
             "load_p": net.load.p_mw.values.copy(), "load_q": net.load.q_mvar.values.copy()}


def _branch_results(net, n_line, n_trafo, kind: str):
    """Loading (%) and P at the from/hv end for every branch, in branch-id order."""
    load = np.r_[net.res_line.loading_percent.values, net.res_trafo.loading_percent.values,
                 np.full(len(net.impedance), np.nan)]
    p = np.r_[net.res_line.p_from_mw.values, net.res_trafo.p_hv_mw.values, net.res_impedance.p_from_mw.values]
    if kind == "ac":
        q = np.r_[net.res_line.q_from_mvar.values, net.res_trafo.q_hv_mvar.values,
                  net.res_impedance.q_from_mvar.values]
        return load, p, q
    return load, p


def run_scenario(job):
    """One load scenario: OPF dispatch, pre-contingency state, then every assigned contingency."""
    import pandapower as pp

    s, seed, cases = job
    net = copy.deepcopy(_BASE["net"])
    grid = _BASE["grid"]
    n_line, n_trafo = len(net.line), len(net.trafo)
    rng = np.random.default_rng([seed, s])

    ok, tries = False, 0
    while not ok and tries < 5:
        tries += 1
        mult = rng.uniform(*LOAD_SCALE) * rng.lognormal(0.0, LOAD_SIGMA, len(net.load))
        net.load.p_mw = _BASE["load_p"] * mult
        net.load.q_mvar = _BASE["load_q"] * mult
        try:
            pp.runopp(net, init="flat", verbose=False)
            ok = bool(net.OPF_converged)
        except Exception:
            ok = False
    if not ok:
        return s, None

    # hold the dispatch fixed; the slack bus absorbs what changes after an outage
    net.gen.p_mw = net.res_gen.p_mw.values
    net.gen.vm_pu = net.res_gen.vm_pu.values
    net.ext_grid.vm_pu = net.res_bus.vm_pu.values[grid.slack_bus]
    pp.runpp(net)
    pre_load, pre_p, pre_q = _branch_results(net, n_line, n_trafo, "ac")
    out = {
        "load_p": net.load.p_mw.values.astype(np.float32), "load_q": net.load.q_mvar.values.astype(np.float32),
        "gen_p": net.gen.p_mw.values.astype(np.float32), "gen_vm": net.gen.vm_pu.values.astype(np.float32),
        "slack_p": np.float32(net.res_ext_grid.p_mw.sum()),
        "pre_vm": net.res_bus.vm_pu.values.astype(np.float32), "pre_va": net.res_bus.va_degree.values.astype(np.float32),
        "pre_loading": pre_load.astype(np.float32), "pre_p": pre_p.astype(np.float32), "pre_q": pre_q.astype(np.float32),
        "tries": tries,
    }
    pp.rundcpp(net)   # DC on the same dispatch (after the AC state is recorded): the DC-change baseline
    out["dc_pre_loading"] = _branch_results(net, n_line, n_trafo, "dc")[0].astype(np.float32)

    nb, nbus = grid.n_branch, grid.n_bus
    k = len(cases)
    post_load = np.full((k, nb), np.nan, np.float32)
    post_p = np.full((k, nb), np.nan, np.float32)
    post_vm = np.full((k, nbus), np.nan, np.float32)
    post_va = np.full((k, nbus), np.nan, np.float32)
    dc_load = np.full((k, nb), np.nan, np.float32)
    conv = np.zeros(k, bool)
    for i, (_, b1, b2) in enumerate(cases):
        outs = [b for b in (b1, b2) if b >= 0]
        for b in outs:
            set_branch_service(net, b, False, n_line, n_trafo)
        try:
            pp.runpp(net, init="dc")
            conv[i] = True
            lo, p, _ = _branch_results(net, n_line, n_trafo, "ac")
            lo[outs] = np.nan
            p[outs] = np.nan
            post_load[i], post_p[i] = lo, p
            post_vm[i], post_va[i] = net.res_bus.vm_pu.values, net.res_bus.va_degree.values
        except Exception:
            pass
        try:
            pp.rundcpp(net)
            lo, _ = _branch_results(net, n_line, n_trafo, "dc")
            lo[outs] = np.nan
            dc_load[i] = lo
        except Exception:
            pass
        for b in outs:
            set_branch_service(net, b, True, n_line, n_trafo)
    out.update(post_loading=post_load, post_p=post_p, post_vm=post_vm, post_va=post_va,
               dc_loading=dc_load, converged=conv)
    return s, out


def _overload_share(loading: np.ndarray) -> float | None:
    """Percent of scored branch-cases above 100% loading (nan = outaged or impedance, not scored)."""
    v = loading[~np.isnan(loading)]
    return round(float((v > 100).mean() * 100), 3) if v.size else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default="data/gen")
    ap.add_argument("--case", default=None, help="MATPOWER case file (default: data/raw/pglib_opf_case118_ieee.m)")
    args = ap.parse_args()

    from gridgnn.grid import CASE_FILE
    case_path = str(args.case or CASE_FILE)
    warnings.filterwarnings("ignore")
    net = load_net(case_path)
    grid = build_grid(net)
    cand, out_split, scen_split, plan = plan_cases(grid, args.scenarios, args.seed)
    n_cases = sum(len(v) for v in plan.values())
    print(f"{len(cand)} outage candidates (train/val/test {np.bincount(out_split).tolist()}), "
          f"{args.scenarios} scenarios ({np.bincount(scen_split).tolist()}), {n_cases} contingency cases")

    t0 = time.time()
    results = {}
    jobs = [(s, args.seed, plan[s]) for s in range(args.scenarios)]
    with Pool(args.workers, initializer=_init, initargs=(case_path,)) as pool:
        for s, res in pool.imap_unordered(run_scenario, jobs):
            results[s] = res
            if len(results) % 25 == 0:
                print(f"  {len(results)}/{args.scenarios} scenarios, {time.time() - t0:.0f}s", flush=True)

    ok_scen = [s for s in range(args.scenarios) if results[s] is not None]
    failed = [s for s in range(args.scenarios) if results[s] is None]
    per_scen = {k: np.stack([results[s][k] for s in ok_scen])
                for k in ("load_p", "load_q", "gen_p", "gen_vm", "slack_p", "pre_vm", "pre_va",
                          "pre_loading", "pre_p", "pre_q", "dc_pre_loading", "tries")}
    scen_pos = {s: i for i, s in enumerate(ok_scen)}
    case_rows = [(scen_pos[s], st, b1, b2) for s in ok_scen for (st, b1, b2) in plan[s]]
    per_case = {k: np.concatenate([results[s][k] for s in ok_scen])
                for k in ("post_loading", "post_p", "post_vm", "post_va", "dc_loading", "converged")}
    cr = np.array(case_rows, dtype=np.int64)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"case118_s{args.scenarios}_seed{args.seed}.npz"
    np.savez_compressed(
        fname,
        # static
        bus_kv=grid.bus_kv, bus_type=grid.bus_type, br_from=grid.br_from, br_to=grid.br_to,
        br_kind=grid.br_kind, br_r=grid.br_r, br_x=grid.br_x, br_b=grid.br_b, br_rating=grid.br_rating,
        gen_bus=grid.gen_bus, load_bus=grid.load_bus, slack_bus=grid.slack_bus,
        outage_candidates=cand, outage_split=out_split,
        scenario_id=np.array(ok_scen), scenario_split=scen_split[ok_scen],
        # per scenario
        **per_scen,
        # per case
        case_scenario=cr[:, 0], case_set=cr[:, 1], case_out1=cr[:, 2], case_out2=cr[:, 3],
        **per_case,
    )
    conv = per_case["converged"]
    sets = cr[:, 1]
    summary = {
        "file": str(fname), "seconds": round(time.time() - t0),
        "scenarios_ok": len(ok_scen), "scenarios_opf_failed": failed,
        "cases": int(len(cr)), "cases_not_converged": int((~conv).sum()),
        "cases_by_set": {SET_NAMES[k]: int((sets == k).sum()) for k in range(6)},
        "not_converged_by_set": {SET_NAMES[k]: int(((sets == k) & ~conv).sum()) for k in range(6)},
        "overloaded_branch_share_pct": {SET_NAMES[k]: _overload_share(per_case["post_loading"][(sets == k) & conv])
                                        for k in range(6)},
        "seed": args.seed, "load_scale": LOAD_SCALE, "load_sigma": LOAD_SIGMA,
    }
    (out_dir / (fname.stem + "_summary.json")).write_bytes(json.dumps(summary, indent=2).encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
