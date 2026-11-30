"""Compute independent remaining duration points without overwriting live CSVs."""
import sys
import types
from pathlib import Path

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base))
source_dir = base / "results118/pending_model"
module = types.ModuleType("env118_supply_guarantee")
module.__file__ = str(base / "env118_supply_guarantee.py")
exec(compile((source_dir / "env118_supply_guarantee.py").read_text(encoding="utf-8"),
             module.__file__, "exec"), module.__dict__)
sys.modules["env118_supply_guarantee"] = module
import sensitivity_scan_118 as scan_module

# This immutable snapshot is exactly the code executing these solves.
# Its ROOT remains the original data directory; only the scan hash points here.
scan_module.ROOT = source_dir
alpha = float(sys.argv[1])
scan = scan_module.Scan(base / f"results118/partial_C_{alpha}")
e = scan.e
durations = [6, 8, 12] if alpha == 1.15 else [2, 4, 6, 8, 12]
for duration in durations:
    start = 18 - duration // 2
    wind, solar = e["baseline_wind"].copy(), e["baseline_solar"].copy()
    wind[start:start + duration] *= .1
    solar[start:start + duration] *= .1
    for mode in ["lp", "milp"]:
        scan.case("1C", f"L{alpha}_D{duration}", alpha * e["baseline_load"], wind, solar,
                  mode, alpha_load=alpha, duration=duration, window_start=start,
                  window_end=start + duration - 1)
    scan.case("1C_no_network", f"L{alpha}_D{duration}", alpha * e["baseline_load"], wind, solar,
              network=False, alpha_load=alpha, duration=duration, window_start=start,
              window_end=start + duration - 1)
