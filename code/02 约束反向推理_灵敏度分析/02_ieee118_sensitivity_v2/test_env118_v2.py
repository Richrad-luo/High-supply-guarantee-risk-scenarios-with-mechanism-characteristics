import unittest
import numpy as np

from env118_supply_guarantee_v2 import environment, solve_118_supply_guarantee, tight_ramp_allowance, _build


class TightRampTests(unittest.TestCase):
    def test_sparse_model_contains_exact_transition_rows(self):
        e=environment()
        b,(a,lower,upper),*_= _build(.85*e['baseline_load'],e['baseline_wind'],
            e['baseline_solar'],e['load_shares'],True,True)
        i=int(np.flatnonzero(e['pu']==500)[0])
        pmax,pmin,ramp=e['pu'][i],e['pd'][i],e['ramp'][i]
        su=max(pmin,ramp)
        for indices,coefficients in [
            ([b['p'][i,1],b['p'][i,0],b['z'][i,1],b['z'][i,0]],[1,-1,pmax-su,su-ramp]),
            ([b['p'][i,0],b['p'][i,1],b['z'][i,1],b['z'][i,0]],[1,-1,su-ramp,pmax-su])]:
            expected=np.zeros(a.shape[1]);expected[indices]=coefficients
            rows=np.flatnonzero((a[:,indices[0]].toarray().ravel()==1)&(upper==pmax))
            self.assertTrue(any(np.array_equal(a.getrow(k).toarray().ravel(),expected) for k in rows))

    def test_four_commitment_transitions(self):
        pmax=np.array([[500.]])
        pmin=np.array([[150.]])
        ramp=np.array([[100.]])
        # off->on: SU=150; on->off: SD=150; on->on: R=100; off->off: 0
        prev=np.array([[0.,1.,1.,0.]])
        curr=np.array([[1.,0.,1.,0.]])
        up,down=tight_ramp_allowance(pmax,pmin,ramp,prev,curr)
        np.testing.assert_allclose(up,[[150.,450.,100.,500.]])
        np.testing.assert_allclose(down,[[450.,150.,100.,500.]])

    def test_dispatch_satisfies_tight_ramps(self):
        e=environment()
        r=solve_118_supply_guarantee(.85*e['baseline_load'],e['baseline_wind'],
            e['baseline_solar'],mode='milp',objective_levels=3,time_limit=30,return_dispatch=True)
        self.assertTrue(r['risk_optimal'])
        p=np.asarray(r['dispatch']['p']);z=np.asarray(r['dispatch']['z'])
        up,down=tight_ramp_allowance(e['pu'][:,None],e['pd'][:,None],e['ramp'][:,None],z[:,:-1],z[:,1:])
        self.assertTrue(np.all(np.diff(p,axis=1)<=up+1e-4))
        self.assertTrue(np.all(-np.diff(p,axis=1)<=down+1e-4))

    def test_headroom_baseline_and_unmodified_risk_physics(self):
        e=environment();load=.85*e['baseline_load']
        for mode in ['lp','milp']:
            r=solve_118_supply_guarantee(load,e['baseline_wind'],e['baseline_solar'],mode=mode,
                dispatch_loading_target=.88,time_limit=30)
            self.assertTrue(r['optimal'])
            self.assertLessEqual(r['max_line_loading_ratio'],.88+1e-4)
            self.assertGreaterEqual(r['max_line_loading_ratio'],.80-1e-4)
            self.assertLessEqual(r['f1_support'],1e-3)
            self.assertLessEqual(r['eens'],1e-3)
            self.assertAlmostEqual(r['risk_total'],r['f1_support']+10*r['eens'],places=8)

    def test_baseline_small_disturbances_are_safe(self):
        e=environment();load=.85*e['baseline_load']
        for al in [.95,1.05]:
            for ar in [.9,1.1]:
                for mode in ['lp','milp']:
                    r=solve_118_supply_guarantee(load*al,e['baseline_wind']*ar,
                        e['baseline_solar']*ar,mode=mode,objective_levels=3,time_limit=30)
                    self.assertTrue(r['risk_optimal'])
                    self.assertLessEqual(r['f1_support'],1e-3)
                    self.assertLessEqual(r['eens'],1e-3)


if __name__=='__main__':
    unittest.main(verbosity=2)
