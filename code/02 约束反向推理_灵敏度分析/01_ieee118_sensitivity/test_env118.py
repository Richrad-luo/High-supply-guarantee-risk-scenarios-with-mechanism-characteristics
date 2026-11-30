"""Independent balance, reserve, priority and UC-window checks."""
import hashlib
import unittest

import numpy as np

from env118_supply_guarantee import ROOT, environment, solve_118_supply_guarantee


class EnvironmentTests(unittest.TestCase):
    def test_original_files_and_replacement(self):
        expected = {"Data118.py": "11be8562b1d175b7916cbc65bfec9b29ea2b3934eac7cc50d758563caa843caf",
                    "UC.py": "3d41214619e82ae568889396ec9d433e059a86befbd82c8bf5a8df5493c16dbf",
                    "ED.py": "6c8223990b76f955b3cea3c7edea338a301771beede57b7e03c788c118e4c610"}
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((ROOT / "uc_ed" / name).read_bytes()).hexdigest(), digest)
        e = environment()
        np.testing.assert_array_equal(e["gamma"], e["data"].gamma)
        np.testing.assert_array_equal(e["line_limit"], e["data"].line_limit)
        self.assertTrue(7000 <= e["pu"].sum() <= 8000)
        self.assertTrue(.35 <= 1 - e["pu"].sum() / sum(e["data"].pu) <= .45)
        self.assertEqual(e["gamma"].shape, (179, 118))
        self.assertTrue(np.all(e["baseline_solar"][np.r_[0:7, 18:24]] == 0))

    def test_shed_then_support_priority_with_analytic_answer(self):
        e = environment()
        # Reserve is 5% of the original 20000 MW demand, even when shedding.
        # At the shedding optimum all thermal capacity and the 1500 MW tie
        # must be used, leaving 1000 MW headroom for up reserve.
        r = solve_118_supply_guarantee(np.full(24, 20000.), np.zeros(24), np.zeros(24),
                                       network=False, return_dispatch=True)
        self.assertTrue(r["risk_optimal"])
        self.assertTrue(r["feasible"])
        self.assertAlmostEqual(r["f1_support"], 24 * 1500, delta=1e-3)
        expected_eens = 24 * (20000 - (e["pu"].sum() - 1000) - 1500)
        self.assertAlmostEqual(r["eens"], expected_eens, delta=1e-3)
        self.assertLess(r["constraint_violation"], 1e-5)
        self.assertLess(r["max_balance_residual"], 1e-5)

    def test_curtailment_is_not_supply_risk(self):
        e = environment()
        r = solve_118_supply_guarantee(np.zeros(24), e["baseline_wind"], e["baseline_solar"],
                                       network=False)
        self.assertTrue(r["risk_optimal"])
        self.assertLess(r["f1_support"], 1e-3)
        self.assertLess(r["eens"], 1e-3)
        self.assertAlmostEqual(r["curtailment"], float(e["baseline_wind"].sum() +
                                                     e["baseline_solar"].sum()), delta=1e-3)

    def test_milp_commitment_and_independent_constraints(self):
        e = environment()
        load = e["baseline_load"]
        r = solve_118_supply_guarantee(load, np.zeros(24), np.zeros(24),
                                       mode="milp", network=False, return_dispatch=True)
        self.assertTrue(r["risk_optimal"])
        self.assertTrue(r["feasible"])
        z, p = [np.asarray(r["dispatch"][key]) for key in ["z", "p"]]
        self.assertLess(np.abs(z - np.round(z)).max(), 1e-5)
        self.assertTrue(np.all(p <= e["pu"][:, None] * z + 1e-4))
        self.assertTrue(np.all(p >= e["pd"][:, None] * z - 1e-4))
        allowance = e["ramp"][:, None] + e["pu"][:, None] * (2 - z[:, 1:] - z[:, :-1])
        self.assertTrue(np.all(np.abs(np.diff(p, axis=1)) <= allowance + 1e-4))
        for i, original in enumerate(e["retained"]):
            prev = e["data"].z_init[original]
            for t in range(24):
                if z[i, t] > prev + .5:
                    end = min(24, t + e["data"].min_up_time[original])
                    self.assertTrue(np.all(z[i, t:end] > .5))
                elif z[i, t] < prev - .5:
                    end = min(24, t + e["data"].min_down_time[original])
                    self.assertTrue(np.all(z[i, t:end] < .5))
                prev = z[i, t]


if __name__ == "__main__":
    unittest.main(verbosity=2)
