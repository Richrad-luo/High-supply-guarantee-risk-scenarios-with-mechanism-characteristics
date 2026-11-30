"""Alternative solver on the identical third lexicographic face.

Preserve all physical rows and locks. Record each completed solver call
and keep its feasible vector for a reproducible warm-start diagnostic.
"""
import json
import os
import sys
import hashlib
import time
from pathlib import Path
import numpy as np
import env118_supply_guarantee_v2 as env

path=Path('result118_v2/cases')/sys.argv[1]
row=json.loads(path.read_text(encoding='utf-8'))
i=row['inputs']
e=env.environment()
portion=e['load_shares'] if i['portion'] is None else np.asarray(i['portion'])
objectives=env._build(np.array(i['load']),np.array(i['wind']),np.array(i['solar']),
                       portion,i['network'],i['ramp'])[5]
original=env._solve_once
calls=[]
folder=Path('result118_v2/provenance');folder.mkdir(exist_ok=True)
def solve(c,a,lower,upper,lb,ub,integer,mode,backend,time_limit,cost_stage,warm_start=None):
    level=next(j for j,cc in enumerate(objectives) if np.array_equal(c,cc))
    prior=os.environ.get('IEEE118_SCIP_FIRST')
    if level==2:os.environ['IEEE118_SCIP_FIRST']='0'
    start=time.perf_counter()
    try:
        r=original(c,a,lower,upper,lb,ub,integer,mode,backend,600,cost_stage,warm_start)
    finally:
        if prior is None:os.environ.pop('IEEE118_SCIP_FIRST',None)
        else:os.environ['IEEE118_SCIP_FIRST']=prior
    calls.append(dict(level=level,mode=mode,elapsed=time.perf_counter()-start,
                      **{k:v for k,v in r.items() if k!='x'}))
    tag=f'{path.stem}_mixed_{len(calls)}'
    if r['x'] is not None:np.savez_compressed(folder/(tag+'.npz'),x=r['x'])
    (folder/(path.stem+'_mixed_calls.json')).write_text(json.dumps(calls,indent=2),encoding='utf-8')
    print(level,mode,r['status'],round(time.perf_counter()-start,2),flush=True)
    return r
env._solve_once=solve
result=env.solve_118_supply_guarantee(i['load'],i['wind'],i['solar'],portion,mode=i['mode'],
    network=i['network'],ramp_enabled=i['ramp'],dispatch_loading_target=i['policy'],
    objective_levels=4 if i['full'] else 3,time_limit=600,return_dispatch=True)
proof=dict(inputs=i,result=result,solver_override='SCIP first objectives; HiGHS third objective',
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
output=folder/(path.stem+'_mixed_proof.json')
output.write_text(json.dumps(proof,indent=2),encoding='utf-8')
print('FINAL',result['risk_optimal'],result['feasible'],result['f1_support'],result['eens'],flush=True)
