"""Remove infeasible days from the accepted V2 synthetic dataset.

The source NPZ remains unchanged.  The output keeps all feasible days in
their original order and adds ``original_day_index`` for traceability.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def clean_v2_dataset(source: str | Path, output: str | Path) -> Path:
    source = Path(source)
    output = Path(output)
    with np.load(source, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}

    if "feasible" not in arrays:
        raise KeyError("source dataset must contain feasible")
    feasible = np.asarray(arrays["feasible"], dtype=bool)
    keep = np.flatnonzero(feasible)
    if keep.size == 0:
        raise ValueError("source dataset contains no feasible days")

    sample_keys = {"system_profiles", "node_profiles", "f1_support",
                   "curtailment_total", "feasible", "risk_label",
                   "solver_status", "day_of_year", "event_mode"}
    cleaned = {}
    for name, value in arrays.items():
        if name in sample_keys and np.ndim(value) > 0 and len(value) == len(feasible):
            cleaned[name] = value[keep]
        else:
            cleaned[name] = value
    cleaned["original_day_index"] = keep.astype(np.int32)
    cleaned["cleaned_from"] = np.asarray(str(source), dtype=np.str_)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **cleaned)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="synthetic_power_dataset_v2.npz")
    parser.add_argument("output", nargs="?", default="synthetic_power_dataset_v2_clean.npz")
    args = parser.parse_args()
    path = clean_v2_dataset(args.source, args.output)
    with np.load(path, allow_pickle=False) as data:
        print({"path": str(path), "days": int(len(data["feasible"])),
               "risk_days": int(np.asarray(data["risk_label"]).sum()),
               "infeasible_days": int((~np.asarray(data["feasible"])).sum()),
               "train_days": min(800, len(data["feasible"])),
               "test_days": max(0, len(data["feasible"]) - 800)})


if __name__ == "__main__":
    main()
