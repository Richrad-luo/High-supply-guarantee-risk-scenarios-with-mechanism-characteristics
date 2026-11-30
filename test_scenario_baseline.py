import unittest
from types import SimpleNamespace

import numpy as np

from test import build_scenarios, summarize_scenario


def make_case():
    return SimpleNamespace(
        PD=np.array([[10.0, 12.0, 11.0], [5.0, 6.0, 5.5]]),
        wind=np.array([[2.0, 1.0, 2.0]]),
        pv=np.array([[0.0, 1.0, 0.0]]),
        T=3,
    )


class ScenarioBaselineTests(unittest.TestCase):
    def test_build_scenarios_preserves_shapes_and_controlled_directions(self):
        case = make_case()

        scenarios = build_scenarios(case)
        by_name = {scenario["name"]: scenario for scenario in scenarios}

        self.assertEqual(len(scenarios), 5)
        self.assertEqual(by_name["baseline"]["load"].shape, case.PD.shape)
        self.assertEqual(by_name["baseline"]["wind"].shape, case.wind.shape)
        self.assertEqual(by_name["baseline"]["pv"].shape, case.pv.shape)
        np.testing.assert_array_equal(by_name["baseline"]["load"], case.PD)
        self.assertGreater(by_name["load_up_demo"]["load"].sum(), case.PD.sum())
        self.assertLess(by_name["wind_down_demo"]["wind"].sum(), case.wind.sum())
        self.assertLess(by_name["pv_down_demo"]["pv"].sum(), case.pv.sum())

    def test_summary_uses_aggregate_net_load_and_hour_index(self):
        scenario = {
            "name": "baseline",
            "load": np.array([[10.0, 12.0, 11.0], [5.0, 6.0, 5.5]]),
            "wind": np.array([[2.0, 1.0, 2.0]]),
            "pv": np.array([[0.0, 1.0, 0.0]]),
        }

        summary = summarize_scenario(scenario)

        self.assertEqual(summary["net_load_peak"], 16.0)
        self.assertEqual(summary["net_load_peak_hour"], 2)
        self.assertEqual(summary["net_load_peak_valley"], 3.0)
        self.assertEqual(summary["max_up_ramp"], 3.0)
        self.assertEqual(summary["max_down_ramp"], 1.5)


if __name__ == "__main__":
    unittest.main()
