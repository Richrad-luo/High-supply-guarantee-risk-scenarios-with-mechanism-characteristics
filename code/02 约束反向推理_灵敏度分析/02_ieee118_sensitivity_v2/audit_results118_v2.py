"""Independent coverage and label audit; no optimization and no inferred passes."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from env118_supply_guarantee_v2 import environment

OUT=Path(__file__).resolve().parent/'result118_v2'
TOL=.001


def audit():
    errors=[]
    def check(condition, message):
        if not condition: errors.append(message)
    def read(name):
        p=OUT/name
        if not p.exists():
            errors.append('missing '+name)
            return None
        return json.loads(p.read_text(encoding='utf-8'))
    def proved(row):
        r=row['result']
        return (r.get('risk_optimal') and r.get('feasible')
                and len(r.get('stages',[]))>=3
                and all(s.get('optimal') for s in r['stages'][:3]))
    def zero(row):
        return proved(row) and row['result']['f1_support']<=TOL and row['result']['eens']<=TOL
    def bracket(b,metric,label):
        check(b['status']=='bracketed',label+' is not bracketed')
        if b['status']!='bracketed': return
        left,right=b['lower_case'],b['upper_case']
        check(proved(left) and proved(right),label+' unproved endpoints')
        check(left['result'][metric]<=TOL<right['result'][metric],label+' invalid crossing')
        check(b['parameter_interval'][0]<b['parameter_interval'][1],label+' reversed interval')

    names=['baseline_v2.json','capacity_v2.json','ramp_v2.json','duration_v2.json',
           'spatial_v2.json','capacity_milp_edges_v2.json','pure_ramp_milp_thresholds_v2.json',
           'thresholds_118_v2.json','all_results_v2.json','lp_milp_comparison_v2.json']
    data={n:read(n) for n in names}
    if any(v is None for v in data.values()):
        result=dict(passed=False,issues=errors)
        (OUT/'independent_audit_v2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        return result
    b,a,r,c,d,edges,pure,config,records,pairs=[data[n] for n in names]
    check(len(b['cases'])==18,'baseline/robustness expected 18 cases')
    base=[x for x in b['cases'] if x['inputs']['group']=='baseline']
    check({x['inputs']['mode'] for x in base}=={'lp','milp'},'baseline modes')
    for x in base:
        q=x['result']
        check(zero(x) and q['optimal'],'baseline not optimal zero risk')
        check(.80-1e-6<=q['max_line_loading_ratio']<=.88+1e-6,'baseline line headroom')
        check(x['inputs']['policy']==.88,'baseline dispatch policy')
    robust=[x for x in b['cases'] if x['inputs']['group']=='robustness']
    expected={(al,aw,ap,mode) for al in [.95,1.05] for aw in [.9,1.1]
              for ap in [.9,1.1] for mode in ['lp','milp']}
    check({(*x['inputs']['parameter'],x['inputs']['mode']) for x in robust}==expected,
          'robustness corner coverage')
    check(all(zero(x) for x in robust),'robustness not zero risk')
    check({(x['alpha_renewable'],x['network']) for x in a['thresholds']}==
          {(ar,n) for ar in [0.,.5,1.] for n in [True,False]},'capacity coverage')
    for entry in a['thresholds']:
        for metric in ['f1_support','eens']:
            bracket(entry[metric],metric,'capacity '+str((entry['network'],entry['alpha_renewable'],metric)))
            for side,value in zip(['safe_upper','risk_lower'],entry[metric]['parameter_interval']):
                label=f'1A_R{entry["alpha_renewable"]:g}_'+('network' if entry['network'] else 'no_network')+f'_{metric}_{side}'
                selected=[x for x in edges if x['label']==label]
                check(len(selected)==1,'capacity missing/duplicate '+label)
                if selected:
                    row=selected[0]['milp_case'];i=row['inputs']
                    check(proved(row),'capacity unproved '+label)
                    check(i['mode']=='milp' and i['network']==entry['network'],'capacity flags '+label)
                    check(np.allclose(i['load'],np.asarray(entry[metric]['lower_case']['inputs']['load'])
                                     *value/entry[metric]['parameter_interval'][0]),'capacity wrong load '+label)
    check({x['network'] for x in r}=={False,True},'ramp network coverage')
    for group in r:
        for metric in ['f1_support','eens']:
            bb=group['thresholds'][metric];bracket(bb,metric,'ramp '+str(group['network'])+metric)
            for value in bb['parameter_interval']:
                for enabled in [True,False]:
                    selected=[x for x in group['checks'] if x['inputs']['mode']=='milp'
                              and x['inputs']['parameter']==value and x['inputs']['ramp']==enabled]
                    check(bool(selected) and all(proved(x) for x in selected),'missing ramp MILP endpoint')
                    if not enabled:check(bool(selected) and all(zero(x) for x in selected),'ramp no_ramp not safe')
    check(set(pure)=={'f1_support','eens'},'pure ramp MILP threshold coverage')
    for metric,entry in pure.items():
        bracket(entry['boundary'],metric,'pure ramp MILP '+metric)
        check(all(x['inputs']['mode']=='milp' and x['inputs']['network'] is False
                  for x in [entry['boundary']['lower_case'],entry['boundary']['upper_case']]),
              'pure ramp boundary not MILP network-free')
        check(len(entry['no_ramp_checks'])==2 and all(zero(x) for x in entry['no_ramp_checks']),
              'pure ramp no_ramp checks')
    for al in [1.,1.15,1.3]:
        rows=[x for x in c if x['inputs']['mode']=='lp' and x['inputs']['parameter'][0]==al]
        check({x['inputs']['parameter'][1] for x in rows}=={0,2,4,6,8,12},'duration LP coverage '+str(al))
    needed={(1.,12),(1.15,2),(1.15,4),(1.15,6),(1.3,0),(1.3,12)}
    check(needed<={tuple(x['inputs']['parameter']) for x in c if x['inputs']['mode']=='milp' and proved(x)},
          'duration representative MILP coverage')
    for metric in ['f1_support','eens']:
        bracket(d['thresholds'][metric],metric,'spatial '+metric)
        for value in d['thresholds'][metric]['parameter_interval']:
            selected=[x for x in d['integer_checks'] if x['inputs']['parameter']==value and x['inputs']['mode']=='milp']
            check(bool(selected) and all(proved(x) for x in selected),'spatial MILP endpoint')
            for row in selected:
                i=row['inputs'];e=environment();target=np.zeros(91)
                target[np.flatnonzero(e['load_bus']==33)[0]]=1
                check(np.allclose(i['portion'],(1-value)*e['load_shares']+value*target),
                      'spatial node shares mismatch')
    check(len(d['top5_binding_lines'])==5,'spatial top5')
    check(all(zero(x) for x in d['grid'] if not x['inputs']['network']),'spatial no-network counterfactual')
    for row in records:
        q=row['result']
        check(proved(row),'unproved canonical record')
        check(q['constraint_violation']<=1e-4,'constraint residual')
        if row['inputs']['mode']=='milp':check(q['commitment_integrality_error']<=1e-4,'integer residual')
        check(abs(q['risk_total']-q['f1_support']-10*q['eens'])<1e-6,'joint risk mismatch')
        if row['inputs']['group']!='baseline':check(row['inputs']['policy'] is None,'baseline headroom leaked into risk label')
    check(len(pairs)>=24,'insufficient LP-MILP comparisons')
    e=environment()
    check(e['pu'].sum()==7749 and e['wind_capacity']==2400 and e['solar_capacity']==1600,'capacity invariants')
    check(e['gamma'].shape==(179,118) and e['tie_bus']==68 and e['support_capacity']==1500,'network/tie invariants')
    expected_hashes=dict(Data118='11be8562b1d175b7916cbc65bfec9b29ea2b3934eac7cc50d758563caa843caf',
        UC='3d41214619e82ae568889396ec9d433e059a86befbd82c8bf5a8df5493c16dbf',
        ED='6c8223990b76f955b3cea3c7edea338a301771beede57b7e03c788c118e4c610')
    for name,h in expected_hashes.items():
        file=OUT.parent.parent/'uc_ed'/(name+'.py')
        check(hashlib.sha256(file.read_bytes()).hexdigest()==h,'changed original '+name)
    for letter in 'ABCD':
        f=OUT/f'figure_1{letter}_v2.png'
        check(f.exists(),'missing '+f.name)
        if f.exists():
            im=Image.open(f);check(all(abs(v-300)<.1 for v in im.info.get('dpi',(0,0))),'DPI '+f.name)
    check(config.get('ready_for_stage2') is True,'config not ready')
    tests=read('tests_final_exit.json')
    check(tests is not None and tests.get('exit_code')==0,'final unittest run has not passed')
    log=OUT/'tests_final.log'
    check(log.exists() and 'Ran 5 tests' in log.read_text(encoding='utf-8',errors='replace')
          and 'OK' in log.read_text(encoding='utf-8',errors='replace'),'five-test log missing success')
    report=OUT/'IEEE118节点保供风险触发机理阈值汇总表_v2.md'
    check(report.exists(),'missing threshold table')
    result=dict(passed=not errors,issues=errors,records=len(records),capacity_milp_edges=len(edges),
                unit_tests_passed=tests is not None and tests.get('exit_code')==0,
                LP_MILP_pairs=len(pairs),max_constraint_violation=max(x['result']['constraint_violation'] for x in records))
    (OUT/'independent_audit_v2.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    return result


if __name__=='__main__':
    result=audit()
    print(json.dumps(result,indent=2,ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 1)
