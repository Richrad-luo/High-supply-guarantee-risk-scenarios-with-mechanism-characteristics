"""Generate extreme conditions from a trained model and re-solve the LP labeler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from physics_gd_train import JointGenerator, JointScaler, SYSTEM_PV_CAPACITY, SYSTEM_WIND_CAPACITY
from synthetic_pipeline import (allocate_load, allocate_to_nodes, calculate_F1_star,
                                load_baseline_case, _load_lp_parameters)


def validate(checkpoint: str | Path, dataset: str | Path, output_dir: str | Path,
             count: int = 100, device: str = "cpu", seed: int = 2026) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(dataset, allow_pickle=False) as data:
        system_profiles = data["system_profiles"]
    scaler = JointScaler.from_dataset(type("Dataset", (), {"system_profiles": system_profiles})())
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    generator = JointGenerator(noise_dim=int(payload.get("noise_dim", 64)),
                               condition_dim=int(payload.get("condition_dim", 2))).to(device)
    generator.load_state_dict(payload["model"])
    generator.eval()
    torch.manual_seed(seed)
    condition = torch.ones(count, 2, device=device)
    with torch.no_grad():
        z = torch.randn(count, generator.noise_dim, device=device)
        generated = scaler.inverse(generator(z, condition)).cpu().numpy()
    # [N,3,24] -> system [N,24,3]
    generated_system = np.transpose(generated, (0, 2, 1))

    base = load_baseline_case()
    base_case = base["case"]
    lp_case = _load_lp_parameters()
    load_node = allocate_load(generated_system[:, :, 0], base_case.load_pos,
                              base["load_node"])
    wind_node = allocate_to_nodes(generated_system[:, :, 1], base_case.wind_pos,
                                  base_case.wind_total)
    solar_node = allocate_to_nodes(generated_system[:, :, 2], base_case.pv_pos,
                                   base_case.pv_total)
    labels = []
    for day in range(count):
        labels.append(calculate_F1_star(
            load_node[day], wind_node[day][lp_case.wind_bus], solar_node[day][lp_case.pv_bus],
            gen_bus=lp_case.gen_bus, gen_pmin=lp_case.gen_pmin, gen_pmax=lp_case.gen_pmax,
            gen_ramp=lp_case.gen_ramp, renewable_wind_bus=lp_case.wind_bus,
            renewable_solar_bus=lp_case.pv_bus, storage_bus=lp_case.storage_bus,
            storage_power=lp_case.storage_power, storage_energy=lp_case.storage_energy,
            storage_eta=lp_case.storage_eta, storage_e0=lp_case.storage_e0,
            tie_bus=lp_case.tie_bus, H=lp_case.ptdf, line_limit=lp_case.branch_limit))

    feasible = np.array([row["feasible"] for row in labels], dtype=bool)
    support = np.array([row["f1_support"] if row["f1_support"] is not None else np.nan
                        for row in labels], dtype=float)
    status = np.array([row["status"] for row in labels], dtype=str)
    risk = feasible & np.isfinite(support) & (support > 1e-4)
    negative = generated < 0.0
    wind_over = generated[:, 1] > SYSTEM_WIND_CAPACITY
    solar_over = generated[:, 2] > SYSTEM_PV_CAPACITY
    boundary_ok = (~negative &
                   ~wind_over[:, None, :] &
                   ~solar_over[:, None, :])
    np.savez_compressed(output_dir / "generated_extreme_scenarios.npz",
                        generated=generated_system, f1_support=support,
                        feasible=feasible, risk_label=risk, solver_status=status)
    report = {
        "count": int(count), "feasible_count": int(feasible.sum()),
        "infeasible_count": int((~feasible).sum()), "risk_count": int(risk.sum()),
        "risk_rate": float(risk.mean()),
        "f1_support_median_feasible": float(np.nanmedian(support[feasible])) if feasible.any() else None,
        "f1_support_max_feasible": float(np.nanmax(support[feasible])) if feasible.any() else None,
        "f1_support_median_risk": float(np.nanmedian(support[risk])) if risk.any() else None,
        "f1_support_max_risk": float(np.nanmax(support[risk])) if risk.any() else None,
        "negative_output_values": int(negative.sum()),
        "wind_capacity_violations": int(wind_over.sum()),
        "solar_capacity_violations": int(solar_over.sum()),
        "physical_boundary_compliance": float(boundary_ok.all(axis=(1, 2)).mean()),
        "wind_capacity": SYSTEM_WIND_CAPACITY, "solar_capacity": SYSTEM_PV_CAPACITY,
        "condition": [1.0, 1.0], "seed": seed,
    }
    (output_dir / "backsub_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("formal_run/generator.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("synthetic_power_dataset_v2_clean.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("formal_run/backsub"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    validate(args.checkpoint, args.dataset, args.output_dir, args.count, args.device, args.seed)


if __name__ == "__main__":
    main()
