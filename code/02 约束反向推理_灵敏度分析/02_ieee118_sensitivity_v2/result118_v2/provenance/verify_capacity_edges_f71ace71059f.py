import json
from pathlib import Path
from sensitivity_scan_118_v2 import E, BASE, OUT, case

data=json.loads((OUT/'capacity_v2.json').read_text(encoding='utf-8'))
p=OUT/'capacity_milp_edges_v2.json'
existing=json.loads(p.read_text(encoding='utf-8')) if p.exists() else []
completed={r['label']:r for r in existing if r['milp_case']['result']['risk_optimal']
           and r['milp_case']['result']['feasible']}
for entry in data['thresholds']:
    ar=entry['alpha_renewable'];network=entry['network']
    for metric in ['f1_support','eens']:
        bound=entry[metric]
        for side,value in zip(['safe_upper','risk_lower'],bound['parameter_interval']):
            if value is None: continue
            key=f'1A_R{ar:g}_{"network" if network else "no_network"}_{metric}_{side}'
            if key in completed: continue
            row=case(key,[ar,value],BASE*value,E['baseline_wind']*ar,
                     E['baseline_solar']*ar,mode='milp',network=network,
                     policy=None,full=False)
            edge={'label':key,'lp_bound_side':side,'parameter':value,
                  'lp_threshold_status':bound['status'],'milp_case':row}
            completed[key]=edge
            p.write_text(json.dumps(list(completed.values()),indent=2,allow_nan=False),encoding='utf-8')
