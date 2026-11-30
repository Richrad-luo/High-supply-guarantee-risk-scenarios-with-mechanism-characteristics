import json
from pathlib import Path
import numpy as np
from env118_supply_guarantee_v2 import environment, solve_118_supply_guarantee, TOL

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'result118_v2'; E=environment()

def path(s):
    load=np.full(24,5000.*(1-s));load[17:]=5500.
    return load,np.zeros(24),np.zeros(24)

def solve(s,mode='lp',ramp=True):
    load,w,so=path(s)
    return solve_118_supply_guarantee(load,w,so,mode=mode,network=True,ramp_enabled=ramp,
                                      objective_levels=3,time_limit=600,return_dispatch=False)

def bisect(metric):
    lo,hi=0.,1.; a=solve(lo); b=solve(hi)
    if a[metric]>TOL:return [None,lo],a,b
    for _ in range(10):
        mid=(lo+hi)/2; x=solve(mid)
        if x[metric]>TOL:hi=mid;b=x
        else:lo=mid;a=x
    return [lo,hi],a,b

f1_int, f1_lo, f1_hi=bisect('f1_support')
ens_int, ens_lo, ens_hi=bisect('eens')
result={'network':True,'peak_net_load':5500.,'thresholds':{
 'f1_support':{'parameter_interval':f1_int,'lower':f1_lo,'upper':f1_hi},
 'eens':{'parameter_interval':ens_int,'lower':ens_lo,'upper':ens_hi}},'curves':[],'checks':[]}
for s in np.linspace(0,1,5):
 for mode in ['lp','milp']:
  for ramp in [True,False]:
   x=solve(float(s),mode,ramp); result['curves'].append({'s':float(s),'mode':mode,'ramp':ramp,'result':x})
for s in sorted(set(x for x in f1_int+ens_int if x is not None)):
 for mode in ['milp']:
  for ramp in [True,False]: result['checks'].append({'s':s,'mode':mode,'ramp':ramp,'result':solve(s,mode,ramp)})
(OUT/'ramp_network_v2.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
print('f1',f1_int,'eens',ens_int,'checks',len(result['checks']))
