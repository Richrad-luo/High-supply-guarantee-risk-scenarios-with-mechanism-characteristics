"""Independently verify one saved 1C point with SCIP rather than HiGHS MIP.

Usage: python verify_milp_scip.py L1.15_D4
       python verify_milp_scip.py severity_0.750 1B --cost-only
Requires PySCIPOpt. This does not replace or overwrite scan CSVs.
"""
import csv
import json
import sys
import types

import env118_supply_guarantee as env

if not hasattr(env, "_solve_scip_fallback"):
    # A frozen solver-only revision lets existing independent scans finish.
    snapshot = env.ROOT / "results118/provenance/env118_with_scip_fallback.py"
    replacement = types.ModuleType("env118_scip_verification")
    replacement.__file__ = env.__file__
    exec(compile(snapshot.read_text(encoding="utf-8"), env.__file__, "exec"), replacement.__dict__)
    env = replacement

original_solve = env._solve_once
cost_only = False


def scip_solve(c, a, lower, upper, lb, ub, integer, mode, backend, time_limit,
               cost_stage, warm_start=None):
    if mode == "lp" or (cost_only and not cost_stage):
        return original_solve(c, a, lower, upper, lb, ub, integer, mode, backend,
                              time_limit, cost_stage, warm_start)
    result = env._solve_scip_fallback(c, a, lower, upper, lb, ub, time_limit,
                                      warm_start, 1e-6, integer, cost_stage)
    if result is None:
        raise RuntimeError("SCIP unavailable or numerical solve failed")
    return result


if __name__ == "__main__":
    output = env.ROOT / "results118"
    case_id = sys.argv[1]
    group = sys.argv[2] if len(sys.argv) > 2 else "1C"
    cost_only = "--cost-only" in sys.argv
    rows = csv.DictReader((output / f"{group}.csv").open(encoding="utf-8-sig"))
    row = next(r for r in rows if r["case_id"] == case_id and r["mode"] == "lp")
    spec = json.loads((output / row["cache_file"]).read_text(encoding="utf-8"))["input"]
    env._solve_once = scip_solve
    result = env.solve_118_supply_guarantee(spec["load"], spec["wind"], spec["solar"],
                                           load_portion=spec["portion"], network=spec["network"],
                                           ramp_enabled=spec["ramp"], mode="milp",
                                           time_limit=600, return_dispatch=True)
    suffix = "_cost_only" if cost_only else ""
    path = output / "provenance" / f"scip_{group}_{case_id}{suffix}_diagnostic.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result["optimal"], result["risk_optimal"], result.get("constraint_violation"))
