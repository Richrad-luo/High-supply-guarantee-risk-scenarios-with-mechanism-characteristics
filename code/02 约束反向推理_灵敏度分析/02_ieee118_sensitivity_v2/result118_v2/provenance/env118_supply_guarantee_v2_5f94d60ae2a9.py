"""Reproducible IEEE118 supply-adequacy environment, MW and one-hour MWh.

Original Data118/UC/ED are read-only references. LP relaxes precisely the
same commitment variables/constraints used by MILP, not a fixed-online ED.
No storage, AC voltage, fuel budget, or stochastic uncertainty is assumed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = Path(__file__).resolve().parent
TOL = 1e-3
LEX_TOL = 1e-6


@lru_cache(maxsize=1)
def environment():
    spec = importlib.util.spec_from_file_location("original_data118", ROOT.parent / "uc_ed/Data118.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    pu = np.asarray(d.pu, float)
    # Fixed-seed permutation avoids replacing an entire contiguous bus region.
    # Stop as soon as retained capacity falls below 8000 MW; never exceed
    # 6000 MW replacement. No network/line parameters are calibrated.
    removed = []
    for i in np.random.default_rng(2026).permutation(d.unit_num):
        if pu.sum() - pu[removed].sum() <= 8000:
            break
        if pu[removed].sum() + pu[i] <= 6000:
            removed.append(int(i))
    removed = np.array(sorted(removed))
    retained = np.array([i for i in range(d.unit_num) if i not in removed])
    shares = pu[removed] / pu[removed].sum()
    load_shares = np.asarray(d.load_portion, float)
    load_shares /= load_shares.sum()
    hours = np.arange(24)
    wind = 2400 * (0.33 + 0.06 * np.cos(2 * np.pi * (hours - 3) / 24))
    solar = 1600 * 0.85 * np.maximum(np.sin(np.pi * (hours - 6) / 12), 0)
    solar[(hours <= 6) | (hours >= 18)] = 0
    return dict(data=d, retained=retained, removed=removed, shares=shares,
                gen_bus=np.asarray(d.unit_pos)[retained] - 1,
                renewable_bus=np.asarray(d.unit_pos)[removed] - 1,
                load_bus=np.asarray(d.load_pos) - 1,
                load_shares=load_shares, pu=pu[retained],
                pd=np.asarray(d.pd, float)[retained],
                ramp=np.asarray(d.ramp_limit, float)[retained],
                gamma=np.array(d.gamma, float), line_limit=np.array(d.line_limit, float),
                wind_capacity=2400.0, solar_capacity=1600.0,
                support_capacity=1500.0, tie_bus=69 - 1,
                baseline_load=np.asarray(d.load_total, float),
                baseline_wind=wind, baseline_solar=solar)


@lru_cache(maxsize=1)
def solver_environment():
    info = {"preferred": "scipy-highs", "gurobi_available": False,
            "gurobi_license": False}
    try:
        import gurobipy as gp
        info["gurobi_available"] = True
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as model:
                x = model.addVar(lb=0)
                model.setObjective(x)
                model.optimize()
                info["gurobi_license"] = model.Status == gp.GRB.OPTIMAL
                if info["gurobi_license"]:
                    info["preferred"] = "gurobi"
    except Exception as exc:
        info["gurobi_reason"] = f"{type(exc).__name__}: {exc}"
    import scipy
    info["scipy_version"] = scipy.__version__
    return info


class Rows:
    def __init__(self, n):
        self.n = n
        self.ri, self.ci, self.values = [], [], []
        self.lower, self.upper = [], []

    def add(self, indices, values, lower=-np.inf, upper=np.inf):
        indices, values = np.asarray(indices).ravel(), np.asarray(values, float).ravel()
        nonzero = values != 0
        self.ri.extend([len(self.lower)] * int(nonzero.sum()))
        self.ci.extend(indices[nonzero].tolist())
        self.values.extend(values[nonzero].tolist())
        self.lower.append(lower)
        self.upper.append(upper)

    def matrix(self):
        a = sparse.coo_matrix((self.values, (self.ri, self.ci)),
                              shape=(len(self.lower), self.n)).tocsr()
        return a, np.asarray(self.lower), np.asarray(self.upper)


def _build(load, wind, solar, load_portion, network, ramp_enabled):
    e = environment()
    d, keep = e["data"], e["retained"]
    n, nr, nd, nt = len(keep), len(e["removed"]), len(e["load_bus"]), 24
    blocks, offset = {}, 0
    for name, size in [("p", n), ("z", n), ("startup", n), ("fuel", n),
                       ("wind_curt", nr), ("solar_curt", nr),
                       ("support", 1), ("shed", nd)]:
        blocks[name] = np.arange(offset, offset + size * nt).reshape(size, nt)
        offset += size * nt
    lb, ub = np.zeros(offset), np.full(offset, np.inf)
    ub[blocks["z"]] = 1
    ub[blocks["p"]] = e["pu"][:, None]
    ub[blocks["support"]] = e["support_capacity"]
    w_node, s_node = e["shares"][:, None] * wind, e["shares"][:, None] * solar
    load_node = load_portion[:, None] * load
    ub[blocks["wind_curt"]], ub[blocks["solar_curt"]] = w_node, s_node
    ub[blocks["shed"]] = load_node
    rows = Rows(offset)
    p, z, startup, fuel = [blocks[k] for k in ("p", "z", "startup", "fuel")]
    for i, original in enumerate(keep):
        pu, pd, ramp = e["pu"][i], e["pd"][i], e["ramp"][i]
        for t in range(nt):
            rows.add([p[i, t], z[i, t]], [1, -pu], upper=0)
            rows.add([p[i, t], z[i, t]], [1, -pd], lower=0)
            for a, b in zip(d.fuel_cost_linearA[original], d.fuel_cost_linearB[original]):
                rows.add([p[i, t], z[i, t], fuel[i, t]], [a, b, -1], upper=0)
            cost = d.startup_cost[original]
            if t == 0:
                rows.add([z[i, t], startup[i, t]], [cost, -1],
                         upper=cost * d.z_init[original])
            else:
                rows.add([z[i, t], z[i, t - 1], startup[i, t]], [cost, -cost, -1], upper=0)
                if ramp_enabled:
                    su = sd = max(pd, ramp)
                    rows.add([p[i,t], p[i,t-1], z[i,t], z[i,t-1]],
                             [1, -1, pu-su, su-ramp], upper=pu)
                    rows.add([p[i,t-1], p[i,t], z[i,t], z[i,t-1]],
                             [1, -1, sd-ramp, pu-sd], upper=pu)
            # Original UC forward minimum up/down windows, truncated at day end.
            for duration, up in [(d.min_up_time[original], True),
                                  (d.min_down_time[original], False)]:
                if duration <= 1:
                    continue
                length = min(duration, nt - t)
                indices = list(z[i, t:t + length]) + [z[i, t]]
                values = [1.0] * length + [-length]
                rhs = 0.0
                if t:
                    indices.append(z[i, t - 1]); values.append(length)
                else:
                    rhs = -length * d.z_init[original]
                if up:
                    rows.add(indices, values, lower=rhs)
                else:
                    # sum(1-z_future) >= length*(z_prev-z_now)
                    rows.add(indices, values, upper=rhs + length)
    for t in range(nt):
        balance_idx = np.concatenate([p[:, t], blocks["support"][:, t], blocks["shed"][:, t],
                                      blocks["wind_curt"][:, t], blocks["solar_curt"][:, t]])
        balance_val = np.concatenate([np.ones(n + 1 + nd), -np.ones(2 * nr)])
        rhs = float(load[t] - wind[t] - solar[t])
        rows.add(balance_idx, balance_val, lower=rhs, upper=rhs)
        reserve = 0.05 * load[t]
        rows.add(np.r_[z[:, t], p[:, t]], np.r_[e["pu"], -np.ones(n)], lower=reserve)
        rows.add(np.r_[p[:, t], z[:, t]], np.r_[np.ones(n), -e["pd"]], lower=reserve)
        if network:
            h = e["gamma"]
            fixed = h[:, e["renewable_bus"]] @ (w_node[:, t] + s_node[:, t])
            fixed -= h[:, e["load_bus"]] @ load_node[:, t]
            for line in range(d.line_num):
                vals = np.concatenate([h[line, e["gen_bus"]], [h[line, e["tie_bus"]]],
                                       h[line, e["load_bus"]], -h[line, e["renewable_bus"]],
                                       -h[line, e["renewable_bus"]]])
                rows.add(balance_idx, vals, lower=-e["line_limit"][line] - fixed[line],
                         upper=e["line_limit"][line] - fixed[line])
    objectives = []
    for names in [("shed",), ("support",), ("wind_curt", "solar_curt"), ("fuel", "startup")]:
        c = np.zeros(offset)
        for name in names:
            c[blocks[name]] = 1
        objectives.append(c)
    integrality = np.zeros(offset, dtype=int)
    integrality[z] = 1
    return blocks, rows.matrix(), lb, ub, integrality, objectives, load_node, w_node, s_node


def _solve_scip_fallback(c, a, lower, upper, lb, ub, time_limit, warm_start,
                         feasibility_tolerance, integer=None, cost_stage=False):
    """Independent solver for a failed LP cost face or an unproven MILP."""
    try:
        import pyscipopt
        from pyscipopt import Model, quicksum
    except ImportError:
        return None
    model = Model("lexicographic_cost")
    model.hideOutput()
    model.setRealParam("limits/time", time_limit)
    model.setRealParam("numerics/feastol", feasibility_tolerance)
    if integer is not None:
        model.setRealParam("limits/gap", 1e-3 if cost_stage else 1e-8)
    variables = [model.addVar(lb=float(l), ub=float(u) if np.isfinite(u) else None,
                              obj=float(ci), vtype="B" if integer is not None and integer[j] else "C")
                 for j, (l, u, ci) in enumerate(zip(lb, ub, c))]
    for k in range(a.shape[0]):
        row = a.getrow(k)
        expr = quicksum(float(v) * variables[j] for j, v in zip(row.indices, row.data))
        if lower[k] == upper[k]:
            model.addCons(expr == float(upper[k]))
        else:
            if np.isfinite(lower[k]): model.addCons(expr >= float(lower[k]))
            if np.isfinite(upper[k]): model.addCons(expr <= float(upper[k]))
    if warm_start is not None:
        solution = model.createSol()
        for variable, value in zip(variables, warm_start):
            model.setSolVal(solution, variable, float(value))
        model.addSol(solution)
    try:
        model.optimize()
    except Exception:
        # SoPlex can also report numerical failure on a degenerate face.
        return None
    status = str(model.getStatus())
    return dict(x=np.array([model.getVal(v) for v in variables]) if model.getNSols() else None,
                optimal=status == "optimal" or (integer is not None and status == "gaplimit"), status=status,
                backend=f"SCIP/SoPlex via PySCIPOpt {pyscipopt.__version__}",
                mip_gap=(float(model.getGap()) if integer is not None and model.getNSols()
                         and np.isfinite(model.getGap()) else 0.0),
                objective_bound=float(model.getDualbound()) if np.isfinite(model.getDualbound()) else None)




def _solve_once(c, a, lower, upper, lb, ub, integer, mode, backend, time_limit, cost_stage,
                warm_start=None):
    if mode == "milp" and os.environ.get("IEEE118_SCIP_FIRST") == "1":
        fallback = _solve_scip_fallback(c, a, lower, upper, lb, ub,
                                         float(os.environ.get("IEEE118_SCIP_SECONDS", "600")),
                                         warm_start, 1e-6, integer, cost_stage)
        if fallback is not None:
            return fallback
    if backend == "gurobi":
        import gurobipy as gp
        try:
            with gp.Env(empty=True) as env:
                env.setParam("OutputFlag", 0); env.start()
                with gp.Model(env=env) as m:
                    types = np.where(integer, gp.GRB.BINARY, gp.GRB.CONTINUOUS) if mode == "milp" else gp.GRB.CONTINUOUS
                    x = m.addMVar(len(c), lb=lb, ub=ub, vtype=types)
                    if warm_start is not None:
                        x.Start = warm_start
                    eq = lower == upper
                    if eq.any(): m.addMConstr(a[eq], x, "=", upper[eq])
                    sel = ~eq & np.isfinite(upper)
                    if sel.any(): m.addMConstr(a[sel], x, "<", upper[sel])
                    sel = ~eq & np.isfinite(lower)
                    if sel.any(): m.addMConstr(a[sel], x, ">", lower[sel])
                    m.setObjective(c @ x)
                    m.Params.TimeLimit = time_limit
                    m.Params.MIPGap = 1e-3 if cost_stage else 1e-8
                    m.optimize()
                    return dict(x=x.X if m.SolCount else None, optimal=m.Status == gp.GRB.OPTIMAL,
                                status=f"Gurobi status {m.Status}", backend=backend,
                                mip_gap=float(m.MIPGap) if mode == "milp" and m.SolCount else 0.0)
        except gp.GurobiError:
            # Includes restricted-license size limit on the actual model.
            backend = "scipy-highs"
    if mode == "lp":
        eq = lower == upper
        hi, lo = ~eq & np.isfinite(upper), ~eq & np.isfinite(lower)
        aub = sparse.vstack([a[hi], -a[lo]], format="csr")
        bub = np.r_[upper[hi], -lower[lo]]
        result = linprog(c, A_ub=aub, b_ub=bub, A_eq=a[eq], b_eq=upper[eq],
                         bounds=np.column_stack([lb, ub]), method="highs",
                         options={"time_limit": time_limit, "dual_feasibility_tolerance": 1e-6 if cost_stage else 1e-8,
                                  "primal_feasibility_tolerance": 1e-6 if cost_stage else 1e-8})
        if not result.success and cost_stage:
            for tolerance in (1e-9, 1e-7):
                fallback = _solve_scip_fallback(c, a, lower, upper, lb, ub, time_limit,
                                                  warm_start, tolerance)
                if fallback is not None and fallback["optimal"]:
                    fallback["fallback_reason"] = result.message
                    fallback["feasibility_tolerance"] = tolerance
                    return fallback
    else:
        result = milp(c, integrality=integer, bounds=Bounds(lb, ub),
                      constraints=LinearConstraint(a, lower, upper),
                      options={"time_limit": time_limit, "mip_rel_gap": 1e-3 if cost_stage else 1e-8})
        if not result.success:
            fallback = _solve_scip_fallback(c, a, lower, upper, lb, ub, time_limit,
                                             result.x if result.x is not None else warm_start,
                                             1e-6, integer, cost_stage)
            if fallback is not None and fallback["optimal"]:
                fallback["fallback_reason"] = result.message
                return fallback
    return dict(x=result.x, optimal=result.success, status=result.message,
                backend="scipy-highs", mip_gap=(float(getattr(result, "mip_gap", 0) or 0)
                         if np.isfinite(getattr(result, "mip_gap", 0) or 0) else None),
                objective_bound=(float(result.mip_dual_bound) if getattr(result, "mip_dual_bound", None) is not None
                                 and np.isfinite(result.mip_dual_bound) else None))


def _integer_valid_cuts(blocks, ramp_enabled, nvar):
    """Redundant for binary UC, stronger root relaxation for branch-and-bound.

    They do not change any integer-feasible dispatch or the requested LP
    model. Forward summed on/off windows imply each pointwise implication
    for binary z. On/off output bounds tighten the original large-M ramps.
    """
    e = environment()
    p, z = blocks["p"], blocks["z"]
    cuts = Rows(nvar)
    for i, original in enumerate(e["retained"]):
        for t in range(24):
            for duration, up in [(e["data"].min_up_time[original], True),
                                  (e["data"].min_down_time[original], False)]:
                if duration <= 1: continue
                for future in range(t, min(24, t + duration)):
                    idx = [z[i, future], z[i, t]]
                    values = [1, -1]
                    previous = e["data"].z_init[original] if t == 0 else 0
                    if t:
                        idx.append(z[i, t - 1]); values.append(1)
                    if up: cuts.add(idx, values, lower=-previous)
                    else: cuts.add(idx, values, upper=1 - previous)
            if t and ramp_enabled:
                pu, ramp = e["pu"][i], e["ramp"][i]
                cuts.add([p[i, t], p[i, t - 1], z[i, t - 1]], [1, -1, pu - ramp], upper=pu)
                cuts.add([p[i, t - 1], p[i, t], z[i, t]], [1, -1, pu - ramp], upper=pu)
    return cuts.matrix()


def solve_118_supply_guarantee(load_24h, wind_24h, solar_24h, load_portion=None,
                               mode="lp", *, network=True, ramp_enabled=True,
                               time_limit=60.0, return_dispatch=False, objective_levels=4,
                               enforce_network=None, enforce_ramp=None, dispatch_loading_target=None):
    """Lexicographic shed -> support -> curtailment -> operating-cost solve.

    load_portion accepts 91 load-bus shares or 118 bus shares (zero at
    non-load buses). Counterfactual network/ramp flags default to enabled.
    feasible means constraints admit the returned dispatch, not no shedding.
    optimal/risk_optimal distinguish proof from a time-limited incumbent.
    """
    if enforce_network is not None: network = enforce_network
    if enforce_ramp is not None: ramp_enabled = enforce_ramp
    if objective_levels not in (3, 4): raise ValueError("objective_levels must be 3 or 4")
    start = time.perf_counter()
    e = environment()
    if mode not in ("lp", "milp"):
        raise ValueError("mode must be lp or milp")
    load, wind, solar = [np.asarray(v, float) for v in (load_24h, wind_24h, solar_24h)]
    if any(v.shape != (24,) or not np.all(np.isfinite(v)) or np.any(v < 0)
           for v in (load, wind, solar)):
        raise ValueError("all profiles must be finite nonnegative 24-hour vectors")
    if wind.max() > e["wind_capacity"] + TOL or solar.max() > e["solar_capacity"] + TOL:
        raise ValueError("renewable availability exceeds installed capacity")
    portion = e["load_shares"].copy() if load_portion is None else np.asarray(load_portion, float)
    if portion.shape == (118,):
        mask = np.ones(118, bool); mask[e["load_bus"]] = False
        if np.any(portion[mask] != 0):
            raise ValueError("118-vector must allocate only to original load buses")
        portion = portion[e["load_bus"]]
    if portion.shape != (91,) or np.any(portion < 0) or not np.isclose(portion.sum(), 1):
        raise ValueError("load_portion must contain 91 nonnegative shares summing to one")
    blocks, (a, lower, upper), lb, ub, integer, objectives, loads, wnode, snode = _build(
        load, wind, solar, portion, network, ramp_enabled)
    if dispatch_loading_target is not None:
        if not network or not 0 < dispatch_loading_target <= 1:
            raise ValueError("dispatch_loading_target requires network and (0,1]")
        line_rows = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper) & (lower != upper))
        assert len(line_rows) == 24 * len(e["line_limit"])
        margin = (1-dispatch_loading_target) * np.tile(e["line_limit"],24)
        lower[line_rows] += margin
        upper[line_rows] -= margin
    if mode == "milp":
        cuts, cut_lower, cut_upper = _integer_valid_cuts(blocks, ramp_enabled, len(lb))
        a = sparse.vstack([a, cuts], format="csr")
        lower, upper = np.r_[lower, cut_lower], np.r_[upper, cut_upper]
    backend = solver_environment()["preferred"]
    stages, x, risk_optimal = [], None, True
    for level, c in enumerate(objectives[:objective_levels]):
        stage_start = time.perf_counter()
        result = None
        warm_start = x
        if mode == "milp":
            # An integer feasible solution matching the continuous relaxation
            # is a global certificate for this lexicographic objective.
            relaxation = _solve_once(c, a, lower, upper, lb, ub, integer, "lp", backend,
                                     time_limit, level == 3)
            fixed_lb, fixed_ub = lb.copy(), ub.copy()
            fixed_lb[integer == 1] = fixed_ub[integer == 1] = 1
            candidate = _solve_once(c, a, lower, upper, fixed_lb, fixed_ub, integer, "lp", backend,
                                    time_limit, level == 3)
            if candidate["optimal"]:
                warm_start = candidate["x"]
                if (relaxation["optimal"] and
                        abs(c @ candidate["x"] - c @ relaxation["x"]) <= 1e-7):
                    result = candidate
                    result["status"] = "Optimal: integer feasible solution matches LP lower bound"
                    result["certificate"] = "LP lower bound and all-online integer feasible upper bound coincide"
        if result is None:
            result = _solve_once(c, a, lower, upper, lb, ub, integer, mode, backend,
                                 time_limit, level == 3, warm_start=warm_start)
        stages.append({k: v for k, v in result.items() if k != "x"})
        stages[-1]["elapsed_seconds"] = time.perf_counter() - stage_start
        if result["x"] is None:
            if level < 3:
                x = None
            break
        x = result["x"]
        stages[-1]["value"] = float(c @ x)
        if not result["optimal"]:
            if level < 3: risk_optimal = False
            break
        if level < 3:
            a = sparse.vstack([a, sparse.csr_matrix(c.reshape(1, -1))], format="csr")
            lower = np.r_[lower, -np.inf]
            upper = np.r_[upper, float(c @ x) + LEX_TOL]
    out = dict(mode=mode, feasible=x is not None, optimal=len(stages) == objective_levels and all(s["optimal"] for s in stages),
               risk_optimal=x is not None and risk_optimal and len(stages) >= 3 and all(s["optimal"] for s in stages[:3]),
               status=stages[-1]["status"], backend=stages[-1]["backend"], stages=stages,
               network_enabled=network, ramp_enabled=ramp_enabled,
               dispatch_loading_target=dispatch_loading_target,
               elapsed_seconds=time.perf_counter() - start)
    if x is None:
        out.update(f1_support=None, f1_support_peak=None, eens=None, eens_peak=None,
                   curtailment=None, max_line_loading_ratio=None, binding_constraints={})
        out["risk_total"] = None
        return out
    val = {name: x[index] for name, index in blocks.items()}
    injections = np.zeros((118, 24))
    np.add.at(injections, e["gen_bus"], val["p"])
    np.add.at(injections, e["renewable_bus"], wnode + snode - val["wind_curt"] - val["solar_curt"])
    np.add.at(injections, e["load_bus"], -loads + val["shed"])
    injections[e["tie_bus"]] += val["support"][0]
    flows = e["gamma"] @ injections
    ratios = np.abs(flows) / e["line_limit"][:, None]
    line_max = ratios.max(axis=1)
    top = np.argsort(-line_max, kind="stable")[:5]
    p, z = val["p"], val["z"]
    up, down = tight_ramp_allowance(e["pu"][:,None], e["pd"][:,None],
                                     e["ramp"][:,None], z[:,:-1], z[:,1:])
    ramp_slack = np.minimum(up - np.diff(p,axis=1), down + np.diff(p,axis=1))
    binds = np.argwhere(ramp_slack < 1e-4) if ramp_enabled else np.empty((0, 2), int)
    up_margin = (e["pu"][:, None] * z - p).sum(axis=0) - 0.05 * load
    down_margin = (p - e["pd"][:, None] * z).sum(axis=0) - 0.05 * load
    ax = a @ x
    constraint_violation = max(float(np.max(np.maximum(lower - ax, 0))),
                               float(np.max(np.maximum(ax - upper, 0))),
                               float(np.max(np.maximum(lb - x, 0))),
                               float(np.max(np.maximum(x - ub, 0))))
    out.update(f1_support=float(val["support"].sum()), f1_support_peak=float(val["support"].max()),
               eens=float(val["shed"].sum()), eens_peak=float(val["shed"].sum(axis=0).max()),
               curtailment=float(val["wind_curt"].sum() + val["solar_curt"].sum()),
               max_line_loading_ratio=float(ratios.max()),
               operation_cost=float(objectives[3] @ x), constraint_violation=constraint_violation,
               max_balance_residual=float(np.abs(injections.sum(axis=0)).max()),
               min_up_reserve_margin=float(up_margin.min()), min_down_reserve_margin=float(down_margin.min()),
               commitment_integrality_error=float(np.abs(z - np.round(z)).max()),
               binding_constraints={"lines": (np.flatnonzero(line_max >= 1 - 1e-6) + 1).tolist(),
                                    "top5_lines": [{"line": int(i + 1), "max_ratio": float(line_max[i]),
                                                    "hour": int(ratios[i].argmax())} for i in top],
                                    "ramp": [{"original_unit": int(e["retained"][i] + 1),
                                              "hour": int(t + 1)} for i, t in binds],
                                    "up_reserve_hours": np.flatnonzero(up_margin < 1e-4).tolist(),
                                    "down_reserve_hours": np.flatnonzero(down_margin < 1e-4).tolist()})
    out["risk_total"] = out["f1_support"] + 10.0*out["eens"]
    out["objective_levels"] = objective_levels
    out["feasible"] = constraint_violation <= 1e-4
    if return_dispatch:
        out["dispatch"] = {k: v.tolist() for k, v in val.items()}
        out["line_flows"] = flows.tolist()
    return out


def tight_ramp_allowance(pmax, pmin, ramp, previous, current):
    su = sd = np.maximum(pmin, ramp)
    up = ramp*previous + su*(current-previous) + pmax*(1-current)
    down = ramp*current + sd*(previous-current) + pmax*(1-previous)
    return up, down


def static_report():
    e = environment()
    nl = e["baseline_load"] - e["baseline_wind"] - e["baseline_solar"]
    return dict(original_thermal_capacity=float(sum(e["data"].pu)),
                retained_thermal_capacity=float(e["pu"].sum()),
                removed_thermal_capacity=float(np.sum(np.asarray(e["data"].pu)[e["removed"]])),
                removed_capacity_fraction=float(np.sum(np.asarray(e["data"].pu)[e["removed"]]) / sum(e["data"].pu)),
                retained_unit_count=len(e["retained"]), removed_unit_indices_1based=(e["removed"] + 1).tolist(),
                replacement_buses_1based=(e["renewable_bus"] + 1).tolist(),
                aggregate_online_ramp_mw_per_hour=float(e["ramp"].sum()),
                wind_capacity=e["wind_capacity"], solar_capacity=e["solar_capacity"],
                support_capacity=e["support_capacity"], tie_bus_1based=e["tie_bus"] + 1,
                baseline_net_load_peak=float(nl.max()), baseline_load_peak=float(e["baseline_load"].max()),
                gross_thermal_margin_over_peak_netload=float(e["pu"].sum() / nl.max() - 1),
                required_up_down_reserve_fraction=0.05,
                network_shape=list(e["gamma"].shape),
                original_file_sha256={name: hashlib.sha256((ROOT.parent / "uc_ed" / name).read_bytes()).hexdigest()
                                      for name in ["Data118.py", "UC.py", "ED.py"]},
                solver=solver_environment())


if __name__ == "__main__":
    e = environment()
    report = static_report()
    report["baseline"] = {mode: solve_118_supply_guarantee(e["baseline_load"], e["baseline_wind"],
                                                           e["baseline_solar"], mode=mode)
                          for mode in ["lp", "milp"]}
    (ROOT / "baseline118.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
