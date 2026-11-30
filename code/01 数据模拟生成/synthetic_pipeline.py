"""Synthetic source-load scenarios and a continuous F1* labeler.

This is a research prototype for the Physics G+D data path:
1. generate 24-hour system-level load/wind/solar days from the supplied case;
2. allocate renewable/load totals to the 91 buses with fixed static weights;
3. label each day with a continuous LP surrogate for F1*.

The LP is deliberately not SCUC. It omits binary commitment and uses a
supplied PTDF H when available. With H=None it is a copper-plate diagnostic.
All values retain the case-file unit and must not be described as calibrated
MW/MWh until the data owner confirms the base.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linprog

try:
    import torch
    from torch.utils.data import Dataset
except ModuleNotFoundError:
    torch = None
    Dataset = object


_HERE = Path(__file__).resolve()
_PROJECT_ROOT = next((p for p in _HERE.parents if (p / "research" / "datacase91_24.py").is_file()), None)
if _PROJECT_ROOT is None:
    raise FileNotFoundError("cannot locate project research/datacase91_24.py")
ROOT = _PROJECT_ROOT
RESEARCH = ROOT / "research"


@dataclass
class SyntheticDays:
    """System totals and node-resolved arrays for generated days."""

    load_total: np.ndarray       # (days, 24)
    wind_total: np.ndarray       # (days, 24)
    solar_total: np.ndarray      # (days, 24)
    load_node: np.ndarray        # (days, 91, 24)
    wind_node: np.ndarray        # (days, 91, 24)
    solar_node: np.ndarray       # (days, 91, 24)
    day_of_year: np.ndarray      # (days,)
    event_mode: np.ndarray       # (days,), 0 normal, 1 cold-dark-wind, 2 evening peak


def _ar1_noise(rng: np.random.Generator, days: int, hours: int,
               phi: float, sigma: float) -> np.ndarray:
    """Return correlated zero-mean noise, including correlation across days."""
    out = np.zeros((days, hours), dtype=float)
    innovations = rng.normal(0.0, sigma, size=out.shape)
    for d in range(days):
        for t in range(hours):
            previous = out[d, t - 1] if t else (out[d - 1, -1] if d else 0.0)
            out[d, t] = phi * previous + innovations[d, t]
    return out


def generate_synthetic_days(base_load: np.ndarray, base_wind: np.ndarray,
                            base_solar: np.ndarray, days: int = 1000,
                            seed: int = 2026, load_scale: float = 1.0,
                            wind_scale: float = 1.0,
                            solar_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate continuous daily system totals from one 24-hour baseline.

    The baseline is normalized before applying seasonal and AR(1) factors.
    Load is log-multiplicative and renewable profiles are clipped to their
    installed-capacity-normalized range. Solar night hours remain zero.
    """
    rng = np.random.default_rng(seed)
    base_load = np.asarray(base_load, dtype=float).reshape(24)
    base_wind = np.asarray(base_wind, dtype=float).reshape(24)
    base_solar = np.asarray(base_solar, dtype=float).reshape(24)
    if min(load_scale, wind_scale, solar_scale) <= 0:
        raise ValueError("profile scales must be positive")
    if np.any(base_load <= 0) or np.any(base_wind < 0) or np.any(base_solar < 0):
        raise ValueError("baseline profiles must be nonnegative and load must be positive")

    doy = np.arange(days) % 365
    seasonal = np.sin(2 * np.pi * (doy - 80) / 365.0)
    load_shape = base_load / base_load.mean()
    wind_shape = base_wind / max(base_wind.mean(), 1e-12)
    solar_shape = base_solar / max(base_solar.max(), 1e-12)

    load_noise = _ar1_noise(rng, days, 24, phi=0.88, sigma=0.055)
    wind_noise = _ar1_noise(rng, days, 24, phi=0.72, sigma=0.18)
    solar_noise = _ar1_noise(rng, days, 24, phi=0.82, sigma=0.10)

    # Seasonal amplitudes are candidate synthetic assumptions, not weather data.
    load_level = 1.0 + 0.10 * seasonal[:, None]
    wind_level = 1.0 + 0.18 * seasonal[:, None]
    solar_level = 1.0 - 0.12 * seasonal[:, None]
    load = load_scale * base_load.mean() * load_shape[None, :] * load_level * np.exp(load_noise)
    wind = wind_scale * base_wind.mean() * wind_shape[None, :] * wind_level * np.exp(wind_noise)
    solar = solar_scale * base_solar.max() * solar_shape[None, :] * solar_level * np.exp(solar_noise)
    solar[:, base_solar <= 1e-12] = 0.0
    return np.maximum(load, 0.0), np.maximum(wind, 0.0), np.maximum(solar, 0.0), doy


def allocate_to_nodes(total: np.ndarray, bus_ids: np.ndarray,
                      capacities: np.ndarray, bus_count: int = 91) -> np.ndarray:
    """Allocate system totals using fixed static capacity weights."""
    total = np.asarray(total, dtype=float)
    bus_ids = np.asarray(bus_ids, dtype=int) - 1
    capacities = np.asarray(capacities, dtype=float)
    if len(bus_ids) != len(capacities) or np.any(capacities < 0):
        raise ValueError("bus_ids and capacities must have matching nonnegative values")
    weights = capacities / max(capacities.sum(), 1e-12)
    out = np.zeros((len(total), bus_count, total.shape[1]), dtype=float)
    out[:, bus_ids, :] = total[:, None, :] * weights[None, :, None]
    return out


def allocate_load(total: np.ndarray, load_bus_ids: np.ndarray,
                  base_load_node: np.ndarray, bus_count: int = 91) -> np.ndarray:
    """Allocate total load using the baseline node shares."""
    base = np.asarray(base_load_node, dtype=float)
    ids = np.asarray(load_bus_ids, dtype=int) - 1
    shares = base.sum(axis=1) / max(base.sum(), 1e-12)
    out = np.zeros((len(total), bus_count, total.shape[1]), dtype=float)
    out[:, ids, :] = total[:, None, :] * shares[ids][None, :, None]
    return out


def _var_index(kind: str, item: int, hour: int, n_item: int, hours: int) -> int:
    offsets = {"gen": 0, "charge": n_item * hours,
               "discharge": 2 * n_item * hours, "energy": 3 * n_item * hours,
               "support": 4 * n_item * hours, "curtail": 4 * n_item * hours}
    if kind == "support":
        raise RuntimeError("support offset depends on storage count")
    return offsets[kind] + item * hours + hour


def calculate_F1_star(load_24h: np.ndarray, wind_24h: np.ndarray,
                      solar_24h: np.ndarray, *, gen_bus: np.ndarray,
                      gen_pmin: np.ndarray, gen_pmax: np.ndarray,
                      gen_ramp: np.ndarray, renewable_wind_bus: np.ndarray,
                      renewable_solar_bus: np.ndarray, storage_bus: np.ndarray,
                      storage_power: np.ndarray, storage_energy: np.ndarray,
                      storage_eta: np.ndarray, storage_e0: np.ndarray,
                      tie_bus: np.ndarray, H: Optional[np.ndarray] = None,
                      line_limit: Optional[np.ndarray] = None,
                      support_limit: float = 1e9,
                      curtail_weight: float = 1.0) -> dict:
    """Solve a continuous 24-hour surrogate for F1* with scipy.linprog.

    Objective: min sum(external support) + curtail_weight*sum(renewable
    curtailment). P0 is zero. Positive support is injected at tie buses.
    ``wind_24h`` and ``solar_24h`` are node x hour available powers.
    """
    load = np.asarray(load_24h, float); wind = np.asarray(wind_24h, float)
    solar = np.asarray(solar_24h, float)
    ng, ns, hours = len(gen_bus), len(storage_bus), load.shape[1]
    nk = len(tie_bus); nw, nsolar = len(renewable_wind_bus), len(renewable_solar_bus)
    if load.shape[0] != 91 or wind.shape != (nw, hours) or solar.shape != (nsolar, hours):
        raise ValueError("expected load=(91,24), wind/solar=(n_renewable,24)")
    # Layout: generation, charge, discharge, energy, support, wind curtail, solar curtail.
    g0 = 0; ch0 = g0 + ng * hours; dis0 = ch0 + ns * hours
    e0 = dis0 + ns * hours; sup0 = e0 + ns * hours
    wc0 = sup0 + nk * hours; sc0 = wc0 + nw * hours
    nvar = sc0 + nsolar * hours
    idx = lambda base, i, t: base + i * hours + t
    c = np.zeros(nvar)
    c[sup0:wc0] = 1.0
    c[wc0:sc0] = curtail_weight
    c[sc0:] = curtail_weight
    bounds = []
    bounds += [(float(gen_pmin[i]), float(gen_pmax[i])) for i in range(ng) for _ in range(hours)]
    bounds += [(0.0, float(storage_power[i])) for i in range(ns) for _ in range(hours)]
    bounds += [(0.0, float(storage_power[i])) for i in range(ns) for _ in range(hours)]
    for i in range(ns):
        bounds += [(float(storage_energy[i] * 0.2), float(storage_energy[i])) for _ in range(hours)]
    bounds += [(0.0, support_limit) for _ in range(nk * hours)]
    bounds += [(0.0, float(wind[i, t])) for i in range(nw) for t in range(hours)]
    bounds += [(0.0, float(solar[i, t])) for i in range(nsolar) for t in range(hours)]

    Aeq, beq = [], []
    for t in range(hours):
        row = np.zeros(nvar)
        for i in range(ng): row[idx(g0, i, t)] = 1.0
        for i in range(ns): row[idx(ch0, i, t)] -= 1.0; row[idx(dis0, i, t)] += 1.0
        for k in range(nk): row[idx(sup0, k, t)] += 1.0
        for i in range(nw): row[idx(wc0, i, t)] -= 1.0
        for i in range(nsolar): row[idx(sc0, i, t)] -= 1.0
        Aeq.append(row); beq.append(float(load[:, t].sum() - wind[:, t].sum() - solar[:, t].sum()))
    for i in range(ns):
        eta = float(storage_eta[i])
        for t in range(hours):
            row = np.zeros(nvar); row[idx(e0, i, t)] = 1.0
            row[idx(ch0, i, t)] -= eta; row[idx(dis0, i, t)] += 1.0 / eta
            if t: row[idx(e0, i, t - 1)] -= 1.0; rhs = 0.0
            else: rhs = float(storage_e0[i])
            Aeq.append(row); beq.append(rhs)
        row = np.zeros(nvar); row[idx(e0, i, hours - 1)] = 1.0
        Aeq.append(row); beq.append(float(storage_e0[i]))

    Aub, bub = [], []
    for i in range(ng):
        for t in range(1, hours):
            row = np.zeros(nvar); row[idx(g0, i, t)] = 1; row[idx(g0, i, t - 1)] = -1
            Aub += [row, -row]; bub += [float(gen_ramp[i]), float(gen_ramp[i])]

    if H is not None:
        H = np.asarray(H, float)
        if H.shape != (len(line_limit), 91): raise ValueError("H must be (n_lines,91)")
        line_limit = np.asarray(line_limit, float)
        for t in range(hours):
            base = -H @ load[:, t]
            base += H[:, renewable_wind_bus] @ wind[:, t]
            base += H[:, renewable_solar_bus] @ solar[:, t]
            for ell in range(H.shape[0]):
                row = np.zeros(nvar)
                for i, bus in enumerate(gen_bus): row[idx(g0, i, t)] = H[ell, bus]
                for i, bus in enumerate(storage_bus):
                    row[idx(ch0, i, t)] = -H[ell, bus]; row[idx(dis0, i, t)] = H[ell, bus]
                for k, bus in enumerate(tie_bus): row[idx(sup0, k, t)] = H[ell, bus]
                for i, bus in enumerate(renewable_wind_bus): row[idx(wc0, i, t)] = -H[ell, bus]
                for i, bus in enumerate(renewable_solar_bus): row[idx(sc0, i, t)] = -H[ell, bus]
                Aub += [row, -row]; bub += [line_limit[ell] - base[ell], line_limit[ell] + base[ell]]
    result = linprog(c, A_ub=np.asarray(Aub) if Aub else None, b_ub=np.asarray(bub) if bub else None,
                     A_eq=np.asarray(Aeq), b_eq=np.asarray(beq), bounds=bounds, method="highs")
    if not result.success:
        return {"f1_star": None, "f1_support": None, "curtailment_total": None,
                "status": result.message, "feasible": False, "risk_label": "infeasible"}

    # Semantic separation: support is the supply-risk label; curtailment is a
    # surplus-energy action and must never be added to f1_support.
    support_slice = result.x[sup0:wc0]
    wind_curtail_slice = result.x[wc0:sc0]
    solar_curtail_slice = result.x[sc0:nvar]
    f1_support = float(support_slice.sum())
    curtailment_total = float(wind_curtail_slice.sum() + solar_curtail_slice.sum())
    tolerance = 1e-4
    return {"f1_star": f1_support, "f1_support": f1_support,
            "curtailment_total": curtailment_total,
            "status": result.message, "feasible": True,
            "risk_label": "supply_risk" if f1_support > tolerance else "no_supply_risk",
            "support_variable_count": int(support_slice.size),
            "wind_curtailment": float(wind_curtail_slice.sum()),
            "solar_curtailment": float(solar_curtail_slice.sum())}


def load_baseline_case() -> dict:
    """Load datacase profiles and Excel static arrays for the prototype."""
    data_file = RESEARCH / "datacase91_24.py"
    spec = importlib.util.spec_from_file_location("datacase91_24", data_file)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    case = module.datacase91()
    load_node = np.zeros((91, 24)); load_node[np.asarray(case.load_pos) - 1] = case.PD
    # The source file keeps these profiles local, so repeat them explicitly.
    solar_profile = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.029, 0.171,
                              0.274, 0.332, 0.392, 0.438, 0.425, 0.415,
                              0.378, 0.325, 0.236, 0.138, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    wind_profile = np.array([0.709, 0.68412, 0.63032, 0.58172, 0.5696, 0.55108,
                             0.4768, 0.4378, 0.46208, 0.46524, 0.46716, 0.45956,
                             0.45672, 0.43684, 0.42728, 0.44592, 0.4108, 0.362196,
                             0.39818, 0.48112, 0.50656, 0.5468, 0.6406, 0.70092]) / 4.0
    # Corrected semantic mapping for this synthetic prototype: WT -> wind, PV -> solar.
    wind_node = np.zeros((91, 24)); wind_node[case.wind_pos - 1] = case.wind_total[:, None] * wind_profile
    solar_node = np.zeros((91, 24)); solar_node[case.pv_pos - 1] = case.pv_total[:, None] * solar_profile
    return {"case": case, "load_node": load_node, "wind_node": wind_node,
            "solar_node": solar_node, "wind_profile": wind_profile,
            "solar_profile": solar_profile}


def synthesize_from_case(days: int = 1000, seed: int = 2026,
                         load_scale: float = 1.0, wind_scale: float = 1.0,
                         solar_scale: float = 1.0, event_probability: float = 0.0,
                         event_seed: int | None = None) -> SyntheticDays:
    """Generate and allocate synthetic days from the supplied 91-bus case."""
    base = load_baseline_case()
    load_total, wind_total, solar_total, doy = generate_synthetic_days(
        base["load_node"].sum(0), base["wind_node"].sum(0),
        base["solar_node"].sum(0), days=days, seed=seed,
        load_scale=load_scale, wind_scale=wind_scale, solar_scale=solar_scale)
    case = base["case"]
    load_node = allocate_load(load_total, case.load_pos, base["load_node"])
    wind_node = allocate_to_nodes(wind_total, case.wind_pos, case.wind_total)
    solar_node = allocate_to_nodes(solar_total, case.pv_pos, case.pv_total)
    event_mode = np.zeros(days, dtype=np.int8)
    if event_probability:
        if not 0.0 <= event_probability <= 1.0:
            raise ValueError("event_probability must be between 0 and 1")
        event_rng = np.random.default_rng(seed if event_seed is None else event_seed)
        event_count = int(round(days * event_probability))
        selected = event_rng.choice(days, size=event_count, replace=False)
        modes = np.resize(np.array([1, 2], dtype=np.int8), event_count)
        event_rng.shuffle(modes)
        event_mode[selected] = modes
        for day, mode in zip(selected, modes):
            if mode == 1:  # cold, dark, low-wind: all-day joint stress
                load_total[day] *= 1.28
                wind_total[day] *= 0.10
                solar_total[day] *= 0.08
            else:  # evening peak: joint stress only from 17:00 through 21:00
                window = slice(17, 22)
                load_total[day, window] *= 1.35
                wind_total[day, window] *= 0.05
                solar_total[day, window] = 0.0
        load_node = allocate_load(load_total, case.load_pos, base["load_node"])
        wind_node = allocate_to_nodes(wind_total, case.wind_pos, case.wind_total)
        solar_node = allocate_to_nodes(solar_total, case.pv_pos, case.pv_total)
    return SyntheticDays(load_total, wind_total, solar_total, load_node,
                         wind_node, solar_node, doy, event_mode)


def _load_lp_parameters():
    """Load the existing continuous 91-bus diagnostic parameter bundle."""
    diagnostic_path = next((p / "supply_security_diagnostic.py" for p in Path(__file__).resolve().parents
                            if (p / "supply_security_diagnostic.py").is_file()), None)
    if diagnostic_path is None:
        raise FileNotFoundError("cannot locate code/supply_security_diagnostic.py")
    spec = importlib.util.spec_from_file_location("supply_security_diagnostic", diagnostic_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.load_datacase()


def generate_and_save_dataset(out_dir: str, days: int = 1000, seed: int = 2026,
                              load_scale: float = 1.0, wind_scale: float = 1.0,
                              solar_scale: float = 1.0, event_probability: float = 0.0,
                              event_seed: int | None = None,
                              filename: str = "synthetic_power_dataset.npz") -> Path:
    """Generate synthetic days, label them, and save one NPZ training artifact."""
    if days < 2:
        raise ValueError("days must be at least 2 for the fixed 800/200 split")
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic = synthesize_from_case(days=days, seed=seed,
                                     load_scale=load_scale, wind_scale=wind_scale,
                                     solar_scale=solar_scale,
                                     event_probability=event_probability,
                                     event_seed=event_seed)
    case = _load_lp_parameters()
    labels = []
    for day in range(days):
        result = calculate_F1_star(
            synthetic.load_node[day],
            synthetic.wind_node[day][case.wind_bus],
            synthetic.solar_node[day][case.pv_bus],
            gen_bus=case.gen_bus, gen_pmin=case.gen_pmin, gen_pmax=case.gen_pmax,
            gen_ramp=case.gen_ramp, renewable_wind_bus=case.wind_bus,
            renewable_solar_bus=case.pv_bus, storage_bus=case.storage_bus,
            storage_power=case.storage_power, storage_energy=case.storage_energy,
            storage_eta=case.storage_eta, storage_e0=case.storage_e0,
            tie_bus=case.tie_bus, H=case.ptdf, line_limit=case.branch_limit)
        labels.append(result)
    system_profiles = np.stack([synthetic.load_total, synthetic.wind_total,
                                synthetic.solar_total], axis=-1).astype(np.float32)
    node_profiles = np.stack([synthetic.load_node, synthetic.wind_node,
                              synthetic.solar_node], axis=-1).astype(np.float32)
    f1_support = np.array([x["f1_support"] if x["f1_support"] is not None else np.nan for x in labels], dtype=np.float32)
    curtailment_total = np.array([x["curtailment_total"] if x["curtailment_total"] is not None else np.nan for x in labels], dtype=np.float32)
    feasible = np.array([x["feasible"] for x in labels], dtype=np.bool_)
    risk_label = np.array([x["risk_label"] == "supply_risk" for x in labels], dtype=np.bool_)
    status = np.array([x["status"] for x in labels], dtype=str)
    path = output_dir / filename
    np.savez_compressed(path, system_profiles=system_profiles, node_profiles=node_profiles,
                        f1_support=f1_support, curtailment_total=curtailment_total,
                        feasible=feasible, risk_label=risk_label, solver_status=status,
                        day_of_year=synthetic.day_of_year.astype(np.int16),
                        event_mode=synthetic.event_mode, seed=np.int64(seed),
                        load_scale=np.float32(load_scale), wind_scale=np.float32(wind_scale),
                        solar_scale=np.float32(solar_scale),
                        event_probability=np.float32(event_probability),
                        event_seed=np.int64(seed if event_seed is None else event_seed))
    return path


class SyntheticPowerDataset(Dataset):
    """PyTorch interface for a cleaned synthetic dataset.

    The split is applied after infeasible days have been removed by the
    cleaning script.  Therefore a 993-day V2 file gives 800 train and 193
    test samples, with no infeasible sample crossing into either split.
    """

    def __init__(self, path: str | Path, split: str = "train", train_days: int = 800):
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")
        if train_days < 1:
            raise ValueError("train_days must be positive")
        with np.load(Path(path), allow_pickle=False) as data:
            self.system_profiles = data["system_profiles"]
            self.node_profiles = data["node_profiles"]
            self.f1_support = data["f1_support"]
            self.curtailment_total = data["curtailment_total"]
            self.feasible = data["feasible"]
            self.risk_label = data["risk_label"]
            self.solver_status = data["solver_status"]
            self.day_of_year = data["day_of_year"]
            self.event_mode = data["event_mode"] if "event_mode" in data.files else np.zeros(len(self.system_profiles), dtype=np.int8)
            self.original_day_index = (data["original_day_index"] if "original_day_index" in data.files
                                       else np.arange(len(self.system_profiles), dtype=np.int32))
        if len(self.system_profiles) <= train_days:
            raise ValueError(f"dataset has {len(self.system_profiles)} days; need more than train_days={train_days}")
        if np.any(~self.feasible):
            raise ValueError("dataset contains infeasible days; run clean_v2_dataset.py first")
        if np.any(~np.isfinite(self.f1_support)):
            raise ValueError("dataset contains non-finite f1_support values")
        split_point = train_days
        self.indices = np.arange(0, split_point) if split == "train" else np.arange(split_point, len(self.system_profiles))
        self.split = split
        self.train_days = train_days

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if torch is None:
            raise ImportError("PyTorch is required to read SyntheticPowerDataset samples")
        day = int(self.indices[index])
        return {
            "system_profile": torch.from_numpy(self.system_profiles[day]),
            "node_profile": torch.from_numpy(self.node_profiles[day]),
            "f1_support": torch.tensor(self.f1_support[day], dtype=torch.float32),
            "curtailment_total": torch.tensor(self.curtailment_total[day], dtype=torch.float32),
            "risk_label": torch.tensor(bool(self.risk_label[day]), dtype=torch.bool),
            "feasible": torch.tensor(bool(self.feasible[day]), dtype=torch.bool),
            "day_of_year": torch.tensor(self.day_of_year[day], dtype=torch.int64),
            "event_mode": torch.tensor(int(self.event_mode[day]), dtype=torch.int64),
            "original_day_index": torch.tensor(int(self.original_day_index[day]), dtype=torch.int64),
        }

    def get_few_shot_positions(self, num_shots: int = 32) -> np.ndarray:
        """Return train-dataset positions for the highest-F1 feasible risk days."""
        if num_shots < 1:
            raise ValueError("num_shots must be positive")
        candidates = self.indices[self.risk_label[self.indices] & self.feasible[self.indices]]
        if len(candidates) < num_shots:
            raise ValueError(f"only {len(candidates)} feasible risk days available, requested {num_shots}")
        ordered = candidates[np.argsort(self.f1_support[candidates])[::-1][:num_shots]]
        return np.array([int(np.flatnonzero(self.indices == day)[0]) for day in ordered], dtype=np.int64)

    def get_few_shot_risk_subset(self, num_shots: int = 32) -> dict[str, torch.Tensor]:
        """Return the Top-N highest-F1 feasible risk days from the train split."""
        if torch is None:
            raise ImportError("PyTorch is required to build the few-shot risk subset")
        batch = [self[int(pos)] for pos in self.get_few_shot_positions(num_shots)]
        return {key: torch.stack([item[key] for item in batch]) for key in batch[0]}


def build_dataloaders(path: str | Path, batch_size: int = 32,
                      num_workers: int = 0, few_shot: int = 32) -> dict[str, object]:
    """Build train/test/Top-32 loaders for the Physics G+D training loop."""
    if torch is None:
        raise ImportError("PyTorch is required to build DataLoaders")
    train_dataset = SyntheticPowerDataset(path, split="train", train_days=800)
    test_dataset = SyntheticPowerDataset(path, split="test", train_days=800)
    few_shot_dataset = torch.utils.data.Subset(train_dataset,
                                                train_dataset.get_few_shot_positions(few_shot))
    return {
        "train": torch.utils.data.DataLoader(train_dataset, batch_size=batch_size,
                                              shuffle=True, num_workers=num_workers),
        "test": torch.utils.data.DataLoader(test_dataset, batch_size=batch_size,
                                             shuffle=False, num_workers=num_workers),
        "few_shot": torch.utils.data.DataLoader(few_shot_dataset, batch_size=few_shot,
                                                 shuffle=False, num_workers=num_workers),
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
    }


def physics_gd_batch(batch: dict[str, "torch.Tensor"], device=None) -> dict[str, "torch.Tensor"]:
    """Adapt a DataLoader batch to the joint-source-load GAN contract.

    ``system_profile`` is stored as ``[B, 24, 3]`` in the NPZ (load, wind,
    solar).  Conv1d generators/critics consume ``[B, 3, 24]``.  The function
    keeps the continuous F1* target and feasibility metadata alongside the
    model input; no optimization solver is called here.
    """
    if torch is None:
        raise ImportError("PyTorch is required for Physics G+D batches")
    model_input = batch["system_profile"].float().transpose(1, 2).contiguous()
    output = {
        "model_input": model_input,
        "f1_support": batch["f1_support"].float(),
        "risk_label": batch["risk_label"].bool(),
        "feasible": batch["feasible"].bool(),
        "event_mode": batch["event_mode"].long(),
        "original_day_index": batch["original_day_index"].long(),
    }
    if device is not None:
        output = {key: value.to(device) for key, value in output.items()}
    return output


if __name__ == "__main__":
    synthetic = synthesize_from_case(days=4)
    print({"load_total": synthetic.load_total.shape,
           "wind_node": synthetic.wind_node.shape,
           "solar_node": synthetic.solar_node.shape,
           "day_of_year": synthetic.day_of_year.tolist(),
           "load_mean": float(synthetic.load_total.mean())})
