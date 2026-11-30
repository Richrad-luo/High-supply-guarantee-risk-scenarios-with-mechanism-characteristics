"""Completion gate: full grids, proof/status, physical bounds, figures, hashes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from env118_supply_guarantee import ROOT, environment


def audit(output=ROOT / "results118"):
    output = Path(output)
    expected = {"baseline": 2, "1A": 165, "1A_no_network": 165,
                "1B": 18, "1B_no_ramp": 18, "1C": 30, "1C_no_network": 15,
                "1D": 17, "1D_no_network": 17, "1D_refine": 14, "1D_check": 8,
                "1A_refine": 42, "1A_check": 24, "spatial_selection": 1}
    issues, records, counts = [], [], {}
    for name, count in expected.items():
        path = output / f"{name}.csv"
        if not path.exists():
            issues.append(f"missing {path.name}"); continue
        rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
        counts[name] = len(rows)
        if len(rows) != count: issues.append(f"{name}: {len(rows)} != {count}")
        keys = [(r["case_id"], r["mode"]) for r in rows]
        if len(set(keys)) != len(keys): issues.append(f"duplicate case IDs: {name}")
        for row in rows:
            record = json.loads((output / row["cache_file"]).read_text(encoding="utf-8"))
            records.append(record)
            r, inp = record["result"], record["input"]
            tag = f"{name}/{row['case_id']}/{row['mode']}"
            if not r["feasible"]: issues.append(f"no verified feasible dispatch: {tag}")
            if not r["risk_optimal"]: issues.append(f"unproven risk optimum: {tag}")
            if not r["optimal"]: issues.append(f"unproven lower-priority optimum: {tag}")
            if not r["feasible"]: continue
            if r["constraint_violation"] > 1e-4: issues.append(f"constraint residual: {tag}")
            if r["max_balance_residual"] > 1e-4: issues.append(f"balance residual: {tag}")
            if min(r["min_up_reserve_margin"], r["min_down_reserve_margin"]) < -1e-4:
                issues.append(f"reserve violation: {tag}")
            if inp["network"] and r["max_line_loading_ratio"] > 1 + 1e-6:
                issues.append(f"line violation: {tag}")
            if row["mode"] == "milp" and r["commitment_integrality_error"] > 1e-4:
                issues.append(f"fractional commitment: {tag}")
            if not -1e-4 <= r["f1_support"] <= 24 * 1500 + 1e-4:
                issues.append(f"support capacity: {tag}")
            if not -1e-4 <= r["eens"] <= sum(inp["load"]) + 1e-4:
                issues.append(f"load shedding bound: {tag}")
            if name in ["1B", "1B_no_ramp"]:
                base = environment()["baseline_load"]
                if not np.isclose(sum(inp["load"]), sum(base)) or not np.isclose(max(inp["load"]), max(base)):
                    issues.append(f"ramp experiment did not control load peak/energy: {tag}")
            if name in ["1D", "1D_no_network", "1D_refine", "1D_check"]:
                for field, source in [("load", "baseline_load"), ("wind", "baseline_wind"), ("solar", "baseline_solar")]:
                    if not np.allclose(inp[field], environment()[source], atol=1e-10, rtol=0):
                        issues.append(f"spatial totals changed: {tag}/{field}")
    # Independently reconstruct baseline injection, rather than trusting the
    # residuals returned by the model itself.
    for record in [r for r in records if r["input"]["experiment"] == "baseline"]:
        e, r = environment(), record["result"]
        if r["f1_support"] > 1e-3 or r["eens"] > 1e-3: issues.append("unsafe baseline")
        v = {k: np.asarray(x) for k, x in r["dispatch"].items()}
        inj = np.zeros((118, 24))
        for i, bus in enumerate(e["gen_bus"]): inj[bus] += v["p"][i]
        for i, bus in enumerate(e["load_bus"]):
            inj[bus] += -e["load_shares"][i] * e["baseline_load"] + v["shed"][i]
        for i, bus in enumerate(e["renewable_bus"]):
            inj[bus] += e["shares"][i] * (e["baseline_wind"] + e["baseline_solar"]) - v["wind_curt"][i] - v["solar_curt"][i]
        inj[e["tie_bus"]] += v["support"][0]
        if np.max(np.abs(inj.sum(axis=0))) > 1e-4: issues.append("independent baseline balance")
        if np.max(np.abs(e["gamma"] @ inj) / e["line_limit"][:, None]) > 1 + 1e-6:
            issues.append("independent baseline network check")
    baseline_file = output / "baseline118.json"
    if baseline_file.exists():
        baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
        for name, expected_hash in baseline["static"]["original_file_sha256"].items():
            if hashlib.sha256((ROOT / "uc_ed" / name).read_bytes()).hexdigest() != expected_hash:
                issues.append(f"original file modified: {name}")
    for letter in "ABCD":
        path = output / f"figure_1{letter}.png"
        if not path.exists(): issues.append(f"missing figure {letter}")
        else:
            with Image.open(path) as im:
                if min(im.size) < 1200: issues.append(f"figure resolution too low: {letter}")
                if min(im.info.get("dpi", (0, 0))) < 299: issues.append(f"figure dpi too low: {letter}")
    for name in ["all_results.json", "lp_milp_comparison.json", "IEEE118节点保供风险触发机理阈值汇总表.md"]:
        if not (output / name).exists(): issues.append(f"missing deliverable: {name}")
    result = dict(passed=not issues, counts=counts, total_records=len(records), issues=issues)
    (output / "completion_audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    raise SystemExit(0 if audit()["passed"] else 1)
