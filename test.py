"""Build a transparent 24-period scenario baseline from the provided case."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


# Demonstration perturbations for checking the pipeline, not operational thresholds.
SCENARIO_FACTORS = (
    ("baseline", 1.00, 1.00, 1.00),
    ("load_up_demo", 1.05, 1.00, 1.00),
    ("wind_down_demo", 1.00, 0.95, 1.00),
    ("pv_down_demo", 1.00, 1.00, 0.95),
    ("combined_stress_demo", 1.05, 0.95, 0.95),
)


def load_case(data_file=None):
    """Load the case function without copying or editing the provided source file."""
    if data_file is None:
        repo_root = Path(__file__).resolve().parents[2]
        data_file = repo_root / "research" / "datacase91_24.py"
    data_file = Path(data_file).resolve()
    if not data_file.is_file():
        raise FileNotFoundError(f"Case data file not found: {data_file}")

    spec = importlib.util.spec_from_file_location("datacase91_24", data_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load case data module: {data_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.datacase91()


def _case_arrays(case):
    load = np.asarray(case.PD, dtype=float)
    wind = np.asarray(case.wind, dtype=float)
    pv = np.asarray(case.pv, dtype=float)
    if load.ndim != 2 or wind.ndim != 2 or pv.ndim != 2:
        raise ValueError("PD, wind, and pv must be two-dimensional unit-by-time arrays")
    if load.shape[1] != wind.shape[1] or load.shape[1] != pv.shape[1]:
        raise ValueError("PD, wind, and pv must share the same time dimension")
    if not all(np.isfinite(values).all() for values in (load, wind, pv)):
        raise ValueError("PD, wind, and pv must contain only finite values")
    return load, wind, pv


def build_scenarios(case):
    """Return the reference case and four transparent, shape-preserving variants."""
    load, wind, pv = _case_arrays(case)
    scenarios = []
    for name, load_factor, wind_factor, pv_factor in SCENARIO_FACTORS:
        scenarios.append(
            {
                "name": name,
                "load": load.copy() * load_factor,
                "wind": wind.copy() * wind_factor,
                "pv": pv.copy() * pv_factor,
                "multipliers": (load_factor, wind_factor, pv_factor),
                "origin": "case_reference" if name == "baseline" else "controlled_perturbation",
                "risk_label": None,
            }
        )
    return scenarios


def summarize_scenario(scenario):
    """Calculate system-level load, renewable, and net-load features."""
    load = np.asarray(scenario["load"], dtype=float).sum(axis=0)
    wind = np.asarray(scenario["wind"], dtype=float).sum(axis=0)
    pv = np.asarray(scenario["pv"], dtype=float).sum(axis=0)
    net_load = load - wind - pv
    ramps = np.diff(net_load)

    return {
        "name": scenario["name"],
        "load_peak": float(np.max(load)),
        "load_peak_hour": int(np.argmax(load) + 1),
        "wind_mean": float(np.mean(wind)),
        "pv_mean": float(np.mean(pv)),
        "renewable_share_mean": float(np.mean(wind + pv) / np.mean(load)),
        "net_load_peak": float(np.max(net_load)),
        "net_load_peak_hour": int(np.argmax(net_load) + 1),
        "net_load_peak_valley": float(np.max(net_load) - np.min(net_load)),
        "max_up_ramp": float(max(0.0, np.max(ramps))) if ramps.size else 0.0,
        "max_down_ramp": float(max(0.0, -np.min(ramps))) if ramps.size else 0.0,
        "max_abs_ramp": float(np.max(np.abs(ramps))) if ramps.size else 0.0,
        "origin": scenario.get("origin", "unspecified"),
        "risk_label": "not_evaluated",
    }


def save_baseline(scenarios, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features = [summarize_scenario(scenario) for scenario in scenarios]

    np.savez_compressed(
        output_dir / "scenario_samples.npz",
        scenario_names=np.asarray([s["name"] for s in scenarios]),
        multipliers=np.asarray([s["multipliers"] for s in scenarios], dtype=float),
        load=np.stack([s["load"] for s in scenarios]),
        wind=np.stack([s["wind"] for s in scenarios]),
        pv=np.stack([s["pv"] for s in scenarios]),
    )

    with (output_dir / "scenario_features.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(features[0]))
        writer.writeheader()
        writer.writerows(features)

    profile_fields = ("scenario", "hour", "load", "wind", "pv", "net_load")
    with (output_dir / "scenario_profiles.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=profile_fields)
        writer.writeheader()
        for scenario in scenarios:
            load = scenario["load"].sum(axis=0)
            wind = scenario["wind"].sum(axis=0)
            pv = scenario["pv"].sum(axis=0)
            for hour in range(load.size):
                writer.writerow(
                    {
                        "scenario": scenario["name"],
                        "hour": hour + 1,
                        "load": float(load[hour]),
                        "wind": float(wind[hour]),
                        "pv": float(pv[hour]),
                        "net_load": float(load[hour] - wind[hour] - pv[hour]),
                    }
                )

    manifest = {
        "source_case": "research/datacase91_24.py",
        "scenario_count": len(scenarios),
        "time_periods": int(scenarios[0]["load"].shape[1]),
        "sample_type": "case_reference_and_controlled_perturbations",
        "perturbations_are_operational_thresholds": False,
        "physical_validation_status": "not_validated",
        "risk_label_status": "not_evaluated_no_91_bus_optimizer_connected",
        "model_note": "A separate 31-bus UC/ED implementation exists, but it uses Gurobi and is not directly compatible with this 91-bus case.",
        "unit_note": "Values retain the case-file units; confirm units and provenance before operational interpretation.",
        "data_mapping_note": "The case defines PV as a daylight profile and WT as an all-day profile, but applies PV to wind_total and WT to pv_total. This script preserves the case arrays unchanged; confirm the mapping with the data owner.",
        "scenario_factors": [
            {"name": name, "load": load, "wind": wind, "pv": pv}
            for name, load, wind, pv in SCENARIO_FACTORS
        ],
    }
    with (output_dir / "scenario_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    return features


def main():
    case = load_case()
    scenarios = build_scenarios(case)
    output_dir = Path(__file__).resolve().parent / "outputs"
    features = save_baseline(scenarios, output_dir)

    print(f"Loaded {case.busnum}-bus case with {case.T} periods.")
    print(f"Built {len(scenarios)} controlled baseline scenarios.")
    print(f"Saved scenario arrays, profiles, and features to: {output_dir}")
    print("Risk labels: not evaluated; no 91-bus optimization model is connected yet.")
    print("Physical validity: not confirmed; verify the source wind/PV profile mapping.")
    print(f"Baseline net-load peak: {features[0]['net_load_peak']:.3f} case units.")


if __name__ == "__main__":
    main()
