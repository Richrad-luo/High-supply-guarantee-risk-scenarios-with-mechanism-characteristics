"""First diagnostic optimizer for the 91-bus supply-security scenario pipeline.

This module deliberately implements a continuous ED/network diagnostic rather
than a final SCUC.  The source case supplies the 24-hour scenario and temporary
storage assumptions; Excel overrides can be passed explicitly through the
``excel_overrides`` argument when their row and unit mapping is confirmed.
"""

from __future__ import annotations

import importlib.util
import json
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.optimize import linprog


_XML_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _xlsx_tables(path: Path):
    """Read the value and cached formula result of each worksheet with stdlib only."""
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in item.findall(".//m:t", _XML_NS)) for item in root.findall("m:si", _XML_NS)]
        tables = {}
        for sheet in workbook.findall("m:sheets/m:sheet", _XML_NS):
            target = targets[sheet.attrib["{" + _XML_NS["r"] + "}id"]].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            root = ET.fromstring(archive.read(target))
            rows = []
            for row in root.findall(".//m:sheetData/m:row", _XML_NS):
                values = {}
                for cell in row.findall("m:c", _XML_NS):
                    value = cell.find("m:v", _XML_NS)
                    raw = value.text if value is not None else None
                    if cell.attrib.get("t") == "s" and raw is not None:
                        raw = shared[int(raw)]
                    if raw is not None:
                        try:
                            raw = float(raw)
                        except ValueError:
                            pass
                    values[cell.attrib["r"][:-len(str(row.attrib["r"]))]] = raw
                rows.append(values)
            tables[sheet.attrib["name"]] = rows
        return tables


def _numeric(value):
    if value is None or value == "":
        return np.nan
    return float(value)


def build_ptdf(bus_count, from_bus, to_bus, reactance, slack_bus=0):
    """Build a DC PTDF whose positive branch direction is from_bus -> to_bus."""
    from_bus, to_bus, reactance = map(lambda x: np.asarray(x, dtype=int if x is not reactance else float), (from_bus, to_bus, reactance))
    reactance = np.asarray(reactance, dtype=float)
    if np.any(np.abs(reactance) < 1e-12):
        raise ValueError("branch reactance must be non-zero")
    bbus = np.zeros((bus_count, bus_count))
    for i, (frm, to, x) in enumerate(zip(from_bus, to_bus, reactance)):
        susceptance = 1.0 / x
        bbus[frm, frm] += susceptance
        bbus[to, to] += susceptance
        bbus[frm, to] -= susceptance
        bbus[to, frm] -= susceptance
    buses = [bus for bus in range(bus_count) if bus != slack_bus]
    ptdf = np.zeros((len(from_bus), bus_count))
    inverse = np.linalg.inv(bbus[np.ix_(buses, buses)])
    for bus in buses:
        injection = np.zeros(len(buses))
        injection[buses.index(bus)] = 1.0
        theta = np.zeros(bus_count)
        theta[buses] = inverse @ injection
        ptdf[:, bus] = (theta[from_bus] - theta[to_bus]) / reactance
    return ptdf


def load_excel_static(path: Path):
    """Read static Excel fields; time series and missing business mappings stay external."""
    tables = _xlsx_tables(Path(path))
    names = list(tables.values())
    lines, thermal, wind_rows, pv_rows, storage, other = names[1:7]
    line_rows = lines[1:]
    from_bus = np.array([int(_numeric(row.get("B"))) - 1 for row in line_rows])
    to_bus = np.array([int(_numeric(row.get("C"))) - 1 for row in line_rows])
    line_limit = np.array([_numeric(row.get("D")) for row in line_rows])
    reactance = np.array([_numeric(row.get("G")) for row in line_rows])
    gen_rows = [row for row in thermal[1:] if row.get("D") is not None]
    gen_bus = np.array([int(_numeric(row.get("C"))) - 1 for row in gen_rows])
    capacity = np.array([_numeric(row.get("D")) for row in gen_rows])
    gen_pmin = capacity * np.array([_numeric(row.get("E")) for row in gen_rows])
    gen_pmax = capacity * np.array([_numeric(row.get("F")) for row in gen_rows])
    gen_ramp = np.array([_numeric(row.get("G")) for row in gen_rows])

    def aggregate(rows):
        result = {}
        for row in rows[1:]:
            if row.get("B") is None or row.get("C") is None:
                continue
            bus = int(_numeric(row["B"])) - 1
            result[bus] = result.get(bus, 0.0) + _numeric(row["C"])
        return np.array(sorted(result)), np.array([result[b] for b in sorted(result)])

    wind_bus, wind_capacity = aggregate(wind_rows)
    pv_bus, pv_capacity = aggregate(pv_rows)
    storage_rows = [row for row in storage[1:] if row.get("B") is not None]
    storage_bus = np.array([int(_numeric(row["B"])) - 1 for row in storage_rows])
    storage_power = np.array([_numeric(row["C"]) for row in storage_rows])
    storage_energy = np.array([_numeric(row["D"]) for row in storage_rows])
    storage_eta = np.array([_numeric(row["G"]) for row in storage_rows])
    return {
        "from_bus": from_bus, "to_bus": to_bus, "line_limit": line_limit, "reactance": reactance,
        "gen_bus": gen_bus, "gen_pmin": gen_pmin, "gen_pmax": gen_pmax, "gen_ramp": gen_ramp,
        "wind_bus": wind_bus, "wind_capacity": wind_capacity, "pv_bus": pv_bus, "pv_capacity": pv_capacity,
        "storage_bus": storage_bus, "storage_power": storage_power, "storage_energy": storage_energy,
        "storage_eta": storage_eta,
    }


@dataclass
class DiagnosticCase:
    bus_count: int
    periods: int
    load: np.ndarray
    gen_bus: np.ndarray
    gen_pmin: np.ndarray
    gen_pmax: np.ndarray
    gen_ramp: np.ndarray
    wind: np.ndarray
    wind_bus: np.ndarray
    pv: np.ndarray
    pv_bus: np.ndarray
    storage_bus: np.ndarray
    storage_power: np.ndarray
    storage_energy: np.ndarray
    storage_eta: np.ndarray
    storage_e0: np.ndarray
    storage_dod: np.ndarray
    tie_bus: np.ndarray
    tie_base: np.ndarray
    ptdf: np.ndarray
    branch_limit: np.ndarray
    tie_delta_limit: float = 1.0e6


def corrected_renewables(
    wind_capacity: np.ndarray,
    pv_capacity: np.ndarray,
    wind_profile: np.ndarray,
    pv_profile: np.ndarray,
):
    """Return wind=capacity*WT and pv=capacity*PV, preserving unit x time shape."""
    wind_capacity = np.asarray(wind_capacity, dtype=float)
    pv_capacity = np.asarray(pv_capacity, dtype=float)
    wind_profile = np.asarray(wind_profile, dtype=float)
    pv_profile = np.asarray(pv_profile, dtype=float)
    return wind_capacity[:, None] * wind_profile[None, :], pv_capacity[:, None] * pv_profile[None, :]


def _require_shape(name, value, shape):
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _validate_case(case: DiagnosticCase):
    t, b = case.periods, case.bus_count
    _require_shape("load", case.load, (b, t))
    _require_shape("wind", case.wind, (len(case.wind_bus), t))
    _require_shape("pv", case.pv, (len(case.pv_bus), t))
    if case.ptdf.shape[1] != b:
        raise ValueError("ptdf must have one column per bus")
    if case.ptdf.shape[0] != len(case.branch_limit):
        raise ValueError("ptdf rows and branch_limit length must match")
    if case.tie_base.shape != (len(case.tie_bus), t):
        raise ValueError("tie_base must have shape (number of ties, periods)")
    for name in ("gen_bus", "gen_pmin", "gen_pmax", "gen_ramp"):
        if len(getattr(case, name)) != len(case.gen_bus):
            raise ValueError(f"{name} must have one value per generator")
    if len(case.storage_bus) != len(case.storage_power):
        raise ValueError("storage arrays must have matching lengths")
    if np.any(case.gen_pmin > case.gen_pmax):
        raise ValueError("generator minimum exceeds maximum")


def _idx(offset, count, item, period, periods):
    return offset + item * periods + period


def _build_lp(case: DiagnosticCase, allow_tie_adjustment: bool):
    _validate_case(case)
    t = case.periods
    ng, ns, nk = len(case.gen_bus), len(case.storage_bus), len(case.tie_bus)
    nb = case.ptdf.shape[0]
    n = ng * t + ns * t * 3 + (nk * t * 2 if allow_tie_adjustment else 0)
    g0, ch0, dis0, e0 = 0, ng * t, ng * t + ns * t, ng * t + 2 * ns * t
    d0 = ng * t + 3 * ns * t
    a0 = d0 + nk * t
    c = np.zeros(n)
    if allow_tie_adjustment:
        c[d0:a0] = 1.0

    bounds = []
    for i in range(ng):
        bounds.extend((float(case.gen_pmin[i]), float(case.gen_pmax[i])) for _ in range(t))
    for i in range(ns):
        bounds.extend((0.0, float(case.storage_power[i])) for _ in range(t))
    for i in range(ns):
        bounds.extend((0.0, float(case.storage_power[i])) for _ in range(t))
    for i in range(ns):
        emin = (1.0 - float(case.storage_dod[i])) * float(case.storage_energy[i])
        bounds.extend((emin, float(case.storage_energy[i])) for _ in range(t))
    if allow_tie_adjustment:
        bounds.extend((-case.tie_delta_limit, case.tie_delta_limit) for _ in range(nk * t))
        bounds.extend((0.0, None) for _ in range(nk * t))

    a_eq, b_eq = [], []
    for hour in range(t):
        row = np.zeros(n)
        for i in range(ng):
            row[_idx(g0, ng, i, hour, t)] = 1.0
        for i in range(ns):
            row[_idx(ch0, ns, i, hour, t)] -= 1.0
            row[_idx(dis0, ns, i, hour, t)] += 1.0
        if allow_tie_adjustment:
            for k in range(nk):
                row[_idx(d0, nk, k, hour, t)] += 1.0
        a_eq.append(row)
        net_demand = np.sum(case.load[:, hour]) - np.sum(case.wind[:, hour]) - np.sum(case.pv[:, hour])
        b_eq.append(float(net_demand - np.sum(case.tie_base[:, hour])))

    for i in range(ns):
        eta = float(case.storage_eta[i])
        for hour in range(t):
            row = np.zeros(n)
            row[_idx(e0, ns, i, hour, t)] = 1.0
            row[_idx(ch0, ns, i, hour, t)] = -eta
            row[_idx(dis0, ns, i, hour, t)] = 1.0 / eta
            if hour == 0:
                b_eq.append(float(case.storage_e0[i]))
            else:
                row[_idx(e0, ns, i, hour - 1, t)] -= 1.0
                b_eq.append(0.0)
            a_eq.append(row)
        row = np.zeros(n)
        row[_idx(e0, ns, i, t - 1, t)] = 1.0
        a_eq.append(row)
        b_eq.append(float(case.storage_e0[i]))

    a_ub, b_ub = [], []
    for i in range(ng):
        for hour in range(1, t):
            ramp = float(case.gen_ramp[i])
            row = np.zeros(n)
            row[_idx(g0, ng, i, hour, t)] = 1.0
            row[_idx(g0, ng, i, hour - 1, t)] = -1.0
            a_ub.append(row); b_ub.append(ramp)
            a_ub.append(-row); b_ub.append(ramp)
    if allow_tie_adjustment:
        for k in range(nk):
            for hour in range(t):
                row = np.zeros(n)
                row[_idx(d0, nk, k, hour, t)] = 1.0
                row[_idx(a0, nk, k, hour, t)] = -1.0
                a_ub.append(row); b_ub.append(0.0)
                a_ub.append(-row); b_ub.append(0.0)

    # Branch limits use the available bus PTDF.  If no branches are supplied,
    # the model remains a copper-plate diagnostic with explicit balance only.
    for hour in range(t):
        for branch in range(nb):
            row = np.zeros(n)
            for i, bus in enumerate(case.gen_bus):
                row[_idx(g0, ng, i, hour, t)] = case.ptdf[branch, bus]
            for i, bus in enumerate(case.storage_bus):
                row[_idx(ch0, ns, i, hour, t)] = -case.ptdf[branch, bus]
                row[_idx(dis0, ns, i, hour, t)] = case.ptdf[branch, bus]
            if allow_tie_adjustment:
                for k, bus in enumerate(case.tie_bus):
                    row[_idx(d0, nk, k, hour, t)] = case.ptdf[branch, bus]
            rhs = -float(np.dot(case.ptdf[branch], case.load[:, hour]))
            rhs += float(np.dot(case.ptdf[branch, case.wind_bus], case.wind[:, hour])) if len(case.wind_bus) else 0.0
            rhs += float(np.dot(case.ptdf[branch, case.pv_bus], case.pv[:, hour])) if len(case.pv_bus) else 0.0
            rhs += float(np.dot(case.ptdf[branch, case.tie_bus], case.tie_base[:, hour])) if nk else 0.0
            limit = float(case.branch_limit[branch])
            a_ub.append(row); b_ub.append(limit - rhs)
            a_ub.append(-row); b_ub.append(limit + rhs)

    a_ub = np.asarray(a_ub, dtype=float).reshape((-1, n))
    a_eq = np.asarray(a_eq, dtype=float).reshape((-1, n))
    return c, a_ub, np.asarray(b_ub), a_eq, np.asarray(b_eq), bounds, (g0, ch0, dis0, e0, d0, a0)


def solve_two_stage(case: DiagnosticCase, allow_tie_adjustment: bool = True) -> Dict[str, object]:
    """Solve fixed-plan feasibility or minimum absolute tie adjustment."""
    c, a_ub, b_ub, a_eq, b_eq, bounds, offsets = _build_lp(case, allow_tie_adjustment)
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        return {
            "solver_status": result.message,
            "fixed_plan_feasible": not allow_tie_adjustment and False,
            "adjusted_plan_feasible": allow_tie_adjustment and False,
            "f1": None,
            "risk_label": "infeasible_after_adjustment" if allow_tie_adjustment else "fixed_plan_infeasible",
        }
    f1 = float(result.fun) if allow_tie_adjustment else 0.0
    return {
        "solver_status": result.message,
        "fixed_plan_feasible": True if not allow_tie_adjustment else None,
        "adjusted_plan_feasible": True if allow_tie_adjustment else None,
        "f1": f1,
        "risk_label": "support_needed" if allow_tie_adjustment and f1 > 1e-7 else "no_support_needed",
        "solution": result.x,
        "offsets": offsets,
    }


def load_datacase(data_file: Optional[Path] = None, workbook: Optional[Path] = None) -> DiagnosticCase:
    """Load the provided 91-bus case with the corrected renewable mapping."""
    if data_file is None:
        data_file = Path(__file__).resolve().parents[3] / "research" / "datacase91_24.py"
    spec = importlib.util.spec_from_file_location("datacase91_24", data_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load case: {data_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = module.datacase91()
    if workbook is None:
        workbook = Path(__file__).resolve().parents[3] / "research" / "山东电网网架参数及电源数据.xlsx"
    excel = load_excel_static(workbook)
    # Source file exposes the profiles as local arrays only through the already
    # built arrays; reconstruct from its named profile and capacity fields.
    pv_profile = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.029, 0.171, 0.274, 0.332, 0.392, 0.438, 0.425, 0.415, 0.378, 0.325, 0.236, 0.138, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    wind_profile = np.array([0.709, 0.68412, 0.63032, 0.58172, 0.5696, 0.55108, 0.4768, 0.4378, 0.46208, 0.46524, 0.46716, 0.45956, 0.45672, 0.43684, 0.42728, 0.44592, 0.4108, 0.362196, 0.39818, 0.48112, 0.50656, 0.5468, 0.6406, 0.70092]) / 4.0
    wind, pv = corrected_renewables(excel["wind_capacity"], excel["pv_capacity"], wind_profile, pv_profile)
    load = np.zeros((source.busnum, source.T), dtype=float)
    load[np.asarray(source.load_pos) - 1, :] = np.asarray(source.PD)
    ptdf = build_ptdf(source.busnum, excel["from_bus"], excel["to_bus"], excel["reactance"])
    return DiagnosticCase(
        bus_count=source.busnum, periods=source.T, load=load,
        gen_bus=excel["gen_bus"], gen_pmin=excel["gen_pmin"],
        gen_pmax=excel["gen_pmax"], gen_ramp=excel["gen_ramp"],
        wind=wind, wind_bus=excel["wind_bus"], pv=pv, pv_bus=excel["pv_bus"],
        storage_bus=excel["storage_bus"], storage_power=excel["storage_power"],
        storage_energy=excel["storage_energy"], storage_eta=excel["storage_eta"],
        storage_e0=0.5 * excel["storage_energy"], storage_dod=np.full(len(excel["storage_bus"]), 0.8),
        tie_bus=np.asarray(source.tr_pos) - 1, tie_base=np.zeros((source.N_tr, source.T)),
        ptdf=ptdf, branch_limit=excel["line_limit"],
    )


def save_result(result, output_file: Path):
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in {"solution", "offsets"}}
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer, np.bool_)):
            return value.item()
        return value

    serializable = clean(result)
    output_file.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    case = load_datacase()
    fixed = solve_two_stage(case, allow_tie_adjustment=False)
    adjusted = solve_two_stage(case, allow_tie_adjustment=True)
    output = Path(__file__).resolve().parents[1] / "outputs" / "diagnostic_result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_result({"fixed": fixed, "adjusted": adjusted}, output)
    print(json.dumps({"fixed": fixed, "adjusted": adjusted}, ensure_ascii=False, indent=2, default=str))
