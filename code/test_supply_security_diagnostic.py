import unittest

import numpy as np

from pathlib import Path

from supply_security_diagnostic import (
    DiagnosticCase,
    build_ptdf,
    corrected_renewables,
    load_excel_static,
    solve_two_stage,
)


class SupplySecurityDiagnosticTests(unittest.TestCase):
    def test_corrected_mapping_uses_wt_for_wind_and_pv_for_pv(self):
        capacities = np.array([10.0])
        wind, pv = corrected_renewables(
            wind_capacity=capacities,
            pv_capacity=capacities,
            wind_profile=np.array([0.8, 0.6]),
            pv_profile=np.array([0.0, 0.5]),
        )
        np.testing.assert_allclose(wind, [[8.0, 6.0]])
        np.testing.assert_allclose(pv, [[0.0, 5.0]])

    def test_flexible_tie_line_returns_minimum_adjustment_after_fixed_failure(self):
        case = DiagnosticCase(
            bus_count=2,
            periods=1,
            load=np.array([[10.0], [0.0]]),
            gen_bus=np.array([0]),
            gen_pmin=np.array([0.0]),
            gen_pmax=np.array([5.0]),
            gen_ramp=np.array([100.0]),
            wind=np.zeros((0, 1)),
            wind_bus=np.array([], dtype=int),
            pv=np.zeros((0, 1)),
            pv_bus=np.array([], dtype=int),
            storage_bus=np.array([], dtype=int),
            storage_power=np.array([]),
            storage_energy=np.array([]),
            storage_eta=np.array([]),
            storage_e0=np.array([]),
            storage_dod=np.array([]),
            tie_bus=np.array([0]),
            tie_base=np.array([[0.0]]),
            ptdf=np.zeros((0, 2)),
            branch_limit=np.zeros(0),
        )

        fixed = solve_two_stage(case, allow_tie_adjustment=False)
        flexible = solve_two_stage(case, allow_tie_adjustment=True)

        self.assertFalse(fixed["fixed_plan_feasible"])
        self.assertTrue(flexible["adjusted_plan_feasible"])
        self.assertAlmostEqual(flexible["f1"], 5.0, places=6)
        self.assertEqual(flexible["risk_label"], "support_needed")

    def test_storage_initial_energy_is_fixed_and_terminal_energy_is_restored(self):
        case = DiagnosticCase(
            bus_count=1, periods=1, load=np.array([[1.0]]),
            gen_bus=np.array([], dtype=int), gen_pmin=np.array([]), gen_pmax=np.array([]), gen_ramp=np.array([]),
            wind=np.zeros((0, 1)), wind_bus=np.array([], dtype=int),
            pv=np.zeros((0, 1)), pv_bus=np.array([], dtype=int),
            storage_bus=np.array([0]), storage_power=np.array([2.0]),
            storage_energy=np.array([10.0]), storage_eta=np.array([1.0]),
            storage_e0=np.array([2.0]), storage_dod=np.array([0.8]),
            tie_bus=np.array([], dtype=int), tie_base=np.zeros((0, 1)),
            ptdf=np.zeros((0, 1)), branch_limit=np.zeros(0),
        )
        result = solve_two_stage(case, allow_tie_adjustment=False)
        self.assertFalse(result["fixed_plan_feasible"])

    def test_ptdf_and_excel_static_inputs_are_readable_without_openpyxl(self):
        ptdf = build_ptdf(
            bus_count=2,
            from_bus=np.array([0]),
            to_bus=np.array([1]),
            reactance=np.array([0.1]),
            slack_bus=0,
        )
        # A +1 injection at bus 2 with the slack at bus 1 flows from bus 2 to 1,
        # hence the signed flow on the declared 1 -> 2 branch is -1.
        np.testing.assert_allclose(ptdf, [[0.0, -1.0]])

        workbook = Path(__file__).resolve().parents[3] / "research" / "山东电网网架参数及电源数据.xlsx"
        data = load_excel_static(workbook)
        self.assertEqual(len(data["gen_bus"]), 236)
        self.assertEqual(len(data["line_limit"]), 140)
        self.assertEqual(len(data["storage_bus"]), 39)


if __name__ == "__main__":
    unittest.main()
