"""Run after capacity checks; checkpoint each certified case."""
import json
import numpy as np
from sensitivity_scan_118_v2 import (
    BASE, E, OUT, boundary, case, certified, duration, ramp_path, read, save, spatial)

spatial()
d=read('spatial_v2.json')
target=np.zeros(91);target[np.flatnonzero(E['load_bus']==33)[0]]=1
points=sorted({x for metric in ['f1_support','eens']
               for x in d['thresholds'][metric]['parameter_interval'] if x is not None})
d['integer_checks']=[]
for beta in points:
    row=case('1D',beta,BASE,mode='milp',
             portion=(1-beta)*E['load_shares']+beta*target)
    d['integer_checks'].append(row)
    save('spatial_v2.json',d)

duration()
c=read('duration_v2.json')
rows={(*r['inputs']['parameter'],r['inputs']['mode']):r for r in c}
for al,hours in [(1.,12),(1.15,2),(1.15,4),(1.15,6),(1.3,0),(1.3,12)]:
    w,s=E['baseline_wind'].copy(),E['baseline_solar'].copy()
    start=max(0,min(24-hours,18-hours//2))
    w[start:start+hours]*=.1;s[start:start+hours]*=.1
    row=case('1C',[al,hours],BASE*al,w,s,mode='milp')
    rows[al,hours,'milp']=row
    save('duration_v2.json',[rows[k] for k in sorted(rows)])

def ev(value):
    return case('1B',value,*ramp_path(value,False),mode='milp',network=False)
thresholds={}
for metric in ['f1_support','eens']:
    b=boundary(ev,metric,0.,1.,.002)
    checks=[]
    for value in b['parameter_interval']:
        if value is not None:
            checks.append(case('1B',value,*ramp_path(value,False),mode='milp',
                               network=False,ramp=False))
    thresholds[metric]=dict(boundary=b,no_ramp_checks=checks)
    save('pure_ramp_milp_thresholds_v2.json',thresholds)
