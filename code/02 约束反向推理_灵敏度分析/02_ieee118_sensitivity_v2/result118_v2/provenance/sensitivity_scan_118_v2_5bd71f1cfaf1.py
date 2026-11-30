"""Cached LP bisection with integer counterfactual checks; MW / hourly MWh.

Baseline operating headroom is a separate policy. All scans use unchanged
physical line limits. Risk scans solve exactly the first three lexicographic
levels; baseline also solves operating cost. No solver incumbent is a proof.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
from env118_supply_guarantee_v2 import environment, solve_118_supply_guarantee, static_report, TOL

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'result118_v2'
ALPHA_BASE = .85
MODEL_SHA = hashlib.sha256((ROOT/'env118_supply_guarantee_v2.py').read_bytes()).hexdigest()
E = environment()
BASE = ALPHA_BASE*E['baseline_load']


def save(name, value):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def case(group, parameter, load, wind=None, solar=None, mode='lp', network=True,
         ramp=True, portion=None, policy=None, full=False):
    wind = E['baseline_wind'] if wind is None else np.asarray(wind)
    solar = E['baseline_solar'] if solar is None else np.asarray(solar)
    inputs = dict(group=group, parameter=parameter, load=np.asarray(load).tolist(),
                  wind=wind.tolist(), solar=solar.tolist(), mode=mode, network=network,
                  ramp=ramp, portion=None if portion is None else portion.tolist(),
                  policy=policy, full=full, model_sha256=MODEL_SHA)
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:20]
    folder=OUT/'cases'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/(key+'.json')
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old['result']['risk_optimal'] and old['result']['feasible'] and (not full or old['result']['optimal']):
            return old
        retry=path.with_suffix('.scip_retry.json')
        if retry.exists():
            retry_record=json.loads(retry.read_text(encoding='utf-8'))
            proof=retry_record.get('result',{})
            if retry_record.get('inputs')==inputs and certified(proof, full):
                backup_failure(path,old)
                old['result']=proof
                old['solver_override']=retry.name
                path.write_text(json.dumps(old,indent=2,allow_nan=False),encoding='utf-8')
                return old
        backup_failure(path,old)
    r=solve_118_supply_guarantee(load,wind,solar,portion,mode=mode,network=network,
          ramp_enabled=ramp, dispatch_loading_target=policy,objective_levels=4 if full else 3,
          time_limit=float(os.environ.get('IEEE118_SOLVE_SECONDS','300')),return_dispatch=full)
    row=dict(inputs=inputs,result=r,net_load_peak=float(np.max(np.asarray(load)-wind-solar)),
             max_up_ramp=float(np.max(np.diff(np.asarray(load)-wind-solar))))
    path.write_text(json.dumps(row,indent=2,allow_nan=False),encoding='utf-8')
    print(group,parameter,mode,network,ramp,'F1',r['f1_support'],'ENS',r['eens'],
          'proved',r['risk_optimal'],'seconds',round(r['elapsed_seconds'],2),flush=True)
    if not certified(r, full):
        raise RuntimeError(f'Uncertified {path}: {r["status"]}')
    return row


def certified(result, full=False):
    return bool(result.get('risk_optimal') and result.get('feasible')
                and (not full or result.get('optimal')))


def backup_failure(path, row):
    backup=OUT/'failed_attempts';backup.mkdir(exist_ok=True)
    key=path.stem
    name=key+'_'+str(len(list(backup.glob(key+'_*'))))+'.json'
    (backup/name).write_text(json.dumps(row,indent=2),encoding='utf-8')


def boundary(evaluate, metric, lo, hi, tolerance):
    left,right=evaluate(lo),evaluate(hi)
    if left['result'][metric]>TOL:
        return dict(status='already_triggered_at_lower_endpoint',parameter_interval=[None,lo],
                    lower_case=left,upper_case=left)
    if right['result'][metric]<=TOL:
        return dict(status='not_triggered_within_domain',parameter_interval=[hi,None],
                    lower_case=right,upper_case=right)
    while hi-lo>tolerance:
        mid=(lo+hi)/2; row=evaluate(mid)
        if row['result'][metric]>TOL: hi=mid;right=row
        else: lo=mid;left=row
    return dict(status='bracketed',parameter_interval=[lo,hi],lower_case=left,upper_case=right,
                net_load_peak_interval=[left['net_load_peak'],right['net_load_peak']],
                max_up_ramp_interval=[left['max_up_ramp'],right['max_up_ramp']])


def baseline():
    rows=[]
    for mode in ['lp','milp']:
        rows.append(case('baseline',1.,BASE,mode=mode,policy=.88,full=True))
        for al in [.95,1.05]:
            for aw in [.9,1.1]:
                for ap in [.9,1.1]:
                    rows.append(case('robustness',[al,aw,ap],BASE*al,E['baseline_wind']*aw,
                                     E['baseline_solar']*ap,mode=mode))
    save('baseline_v2.json',dict(static=static_report(),alpha_base=ALPHA_BASE,
                               policy='Baseline only: 88% operational headroom; scans: 100% physical limit',cases=rows))


def capacity():
    results=[];checks=[];grid=[]
    for network in [True,False]:
        for ar in [0.,.5,1.]:
            def ev(al,mode='lp'):
                return case('1A',[ar,al],BASE*al,E['baseline_wind']*ar,E['baseline_solar']*ar,
                            mode=mode,network=network)
            entry=dict(alpha_renewable=ar,network=network)
            for metric in ['f1_support','eens']:
                b=boundary(ev,metric,.8,2.,.001)
                entry[metric]=b
                for x in sorted(set(v for v in b['parameter_interval'] if v is not None)):
                    checks.append(ev(x,'lp'))
            results.append(entry)
            if network:
                grid.extend(ev(al) for al in np.linspace(.9,1.7,9))
            save('capacity_v2.json',dict(thresholds=results,integer_checks=checks,grid=grid))


def ramp_path(s,network):
    # Zero RES holds peak net load fixed, isolating temporal deliverability.
    # Pure network-free peak 7200 < 7749/1.05=7380 MW steady safe bound.
    # Network case peak 5500 < measured zero-RES network support threshold.
    peak,low=(5500.,5000.) if network else (7200.,6000.)
    load=np.full(24,low*(1-s));load[17:]=peak
    return load,np.zeros(24),np.zeros(24)


def ramps():
    groups=[]
    for network in [False,True]:
        def ev(s,mode='lp',ramp=True):
            return case('1B',s,*ramp_path(s,network),mode=mode,network=network,ramp=ramp)
        entry=dict(network=network,peak_net_load=5500 if network else 7200,thresholds={},curves=[],checks=[])
        for metric in ['f1_support','eens']:
            b=boundary(ev,metric,0.,1.,.002)
            entry['thresholds'][metric]=b
            for s in sorted(set(v for v in b['parameter_interval'] if v is not None)):
                for mode in ['lp']:
                    for enabled in [True,False]: entry['checks'].append(ev(s,mode,enabled))
        # LP covers the whole curve; integer checks are reserved for critical
        # endpoints and representative safe/risk points.
        for s in np.linspace(0,1,5):
            for enabled in [True,False]: entry['curves'].append(ev(float(s),'lp',enabled))
        checks=set(v for metric in ['f1_support','eens']
                   for v in entry['thresholds'][metric]['parameter_interval'] if v is not None)
        checks.update([0.,1.])
        for s in sorted(checks):
            for enabled in [True,False]: entry['checks'].append(ev(float(s),'milp',enabled))
        groups.append(entry);save('ramp_v2.json',groups)


def duration():
    rows={}
    existing=OUT/'duration_v2.json'
    if existing.exists():
        for row in read(existing.name):
            i=row['inputs']
            if certified(row['result']):
                rows[(*i['parameter'],i['mode'])]=row
    for al in [1.,1.15,1.30]:
        for hours in [0,2,4,6,8,12]:
            w,s=E['baseline_wind'].copy(),E['baseline_solar'].copy()
            start=max(0,min(24-hours,18-hours//2));w[start:start+hours]*=.1;s[start:start+hours]*=.1
            rows[al,hours,'lp']=case('1C',[al,hours],BASE*al,w,s)
            save('duration_v2.json',[rows[k] for k in sorted(rows)])


def spatial():
    target=np.zeros(91);target[np.flatnonzero(E['load_bus']==33)[0]]=1
    def ev(beta,mode='lp',network=True):
        return case('1D',beta,BASE,mode=mode,network=network,
                    portion=(1-beta)*E['load_shares']+beta*target)
    thresholds={};checks=[]
    for metric in ['f1_support','eens']:
        # Support need is not monotone when shedding has first priority.
        # Locate the first crossing, then bisect only that local interval.
        previous=0.
        for candidate in np.linspace(.025,.8,32):
            if ev(float(candidate))['result'][metric]>TOL:
                b=boundary(ev,metric,previous,float(candidate),.0005)
                break
            previous=float(candidate)
        else:
            b=boundary(ev,metric,0.,.8,.0005)
        thresholds[metric]=b
        for x in sorted(set(v for v in b['parameter_interval'] if v is not None)):
            checks.append(ev(x,'lp'))
    grid=[]
    for beta in np.linspace(0,.8,9):
        for network in [True,False]:grid.append(ev(float(beta),network=network))
    count=Counter(line for r in grid if r['inputs']['network'] for line in r['result']['binding_constraints']['lines'])
    save('spatial_v2.json',dict(thresholds=thresholds,integer_checks=checks,grid=grid,
                              top5_binding_lines=count.most_common(5)))


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    b,a,r,c,d=[read(n) for n in ['baseline_v2.json','capacity_v2.json','ramp_v2.json','duration_v2.json','spatial_v2.json']]
    records=[]
    for p in (OUT/'cases').glob('*.json'):
        if p.name.endswith('.scip_retry.json'): continue
        x=json.loads(p.read_text(encoding='utf-8'))
        if isinstance(x.get('inputs'),dict) and x['inputs'].get('model_sha256')==MODEL_SHA:
            records.append(x)
    def compact(v):
        return {k:val for k,val in v.items() if k not in ['lower_case','upper_case']}
    basecases=[x for x in b['cases'] if x['inputs']['group']=='baseline']
    baseline_ok=all(x['result']['optimal'] and .8-1e-6<=x['result']['max_line_loading_ratio']<=.88+1e-6
                    and x['result']['risk_total']<.011 for x in basecases)
    robust_ok=all(x['result']['f1_support']<=TOL and x['result']['eens']<=TOL for x in b['cases'])
    machine=dict(schema_version=2,model_sha256=MODEL_SHA,units=dict(power='MW',ramp='MW/h',energy='MWh'),
       risk_definition=dict(f1_support_tolerance=TOL,eens_tolerance=TOL,risk_total='f1_support + 10*eens',
                            priority=['eens','f1_support','curtailment','operating_cost'],scan_levels=3),
       baseline_config=dict(alpha_base=ALPHA_BASE,load_peak=float(BASE.max()),
           net_load_peak=float((BASE-E['baseline_wind']-E['baseline_solar']).max()),
           baseline_max_line_loading_ratio={x['inputs']['mode']:x['result']['max_line_loading_ratio'] for x in basecases},
           dispatch_headroom_policy=.88,physical_line_limits_unchanged=True,gate_passed=baseline_ok,robustness_gate_passed=robust_ok),
       capacity_thresholds=[dict(alpha_renewable=x['alpha_renewable'],network=x['network'],
                                **{k:compact(x[k]) for k in ['f1_support','eens']}) for x in a['thresholds']],
       ramp_thresholds=[dict(network=x['network'],peak_net_load=x['peak_net_load'],
                            **{k:compact(v) for k,v in x['thresholds'].items()}) for x in r],
       duration_thresholds=[],spatial_thresholds={k:compact(v) for k,v in d['thresholds'].items()},
       top5_bottleneck_lines=d['top5_binding_lines'],limitations=[
           'Synthetic teaching benchmark; deterministic ENS, not probability-weighted EENS.',
           'Ramp limits depend on profile, commitment, network and peak. Do not treat scalar as universal guarantee.',
           'Baseline 88% dispatch policy is not applied to risk-label scans.'])
    for al in [1.,1.15,1.3]:
        for mode in ['lp']:
            rr=[x for x in c if x['inputs']['mode']==mode and x['inputs']['parameter'][0]==al]
            dd=dict(alpha_load=al,mode=mode)
            for metric in ['f1_support','eens']:
                dd[metric]=dict(status='not_triggered_within_domain',hours_interval=[12,None])
                prev=0
                for row in rr:
                    h=row['inputs']['parameter'][1]
                    if row['result'][metric]>TOL:
                        dd[metric]=dict(status='already_triggered_without_window' if h==0 else 'bracketed',hours_interval=[None if h==0 else prev,h]);break
                    prev=h
            machine['duration_thresholds'].append(dd)
    pure=r[0]['thresholds']['f1_support']
    machine['physics_g_ramp_recommendation']=dict(value_mw_per_hour=pure.get('max_up_ramp_interval',[None])[0],
          applicability='Diagnostic path only: zero RES, peak7200MW, low plateau then hour17 step; soft feature, not hard universal bound',
          requires_milp_calibration=True)
    pairs=[]
    def physical_key(row):
        return json.dumps({k:row['inputs'][k] for k in
                           ['load','wind','solar','portion','network','ramp','policy','full']},sort_keys=True)
    lookup={physical_key(x):x for x in records if x['inputs']['mode']=='lp'}
    for x in records:
        if x['inputs']['mode']!='milp':continue
        y=lookup.get(physical_key(x))
        if y:pairs.append(dict(group=x['inputs']['group'],parameter=x['inputs']['parameter'],network=x['inputs']['network'],ramp=x['inputs']['ramp'],
                lp_f1=y['result']['f1_support'],milp_f1=x['result']['f1_support'],lp_eens=y['result']['eens'],milp_eens=x['result']['eens']))
    save('lp_milp_comparison_v2.json',pairs);save('all_results_v2.json',records)
    import csv
    with (OUT/'lp_milp_comparison_v2.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(pairs[0]));wr.writeheader();wr.writerows(pairs)
    # 1A actual sampled heat map plus exact bisection boundaries (no contour interpolation).
    fig,ax=plt.subplots(figsize=(9,5));grid=a['grid']
    xs=sorted(set(x['inputs']['parameter'][1] for x in grid));ys=[0.,.5,1.]
    z=np.array([[next(x['result']['risk_total'] for x in grid if x['inputs']['parameter']==[ar,al]) for al in xs] for ar in ys])
    im=ax.pcolormesh(xs,ys,np.log10(1+z),shading='nearest',cmap='magma');fig.colorbar(im,ax=ax,label='log10(1 + support + 10 ENS)')
    for metric,color in [('f1_support','cyan'),('eens','lime')]:
        points=[x for x in a['thresholds'] if x['network']]
        ax.plot([np.mean(x[metric]['parameter_interval']) for x in points],ys,'o-',color=color,label=metric+' LP bisection')
    ax.set(xlabel='Load multiplier relative to v2 baseline',ylabel='Renewable multiplier',ylim=(0,1),title='1A v2: network capacity boundaries');ax.legend();fig.tight_layout();fig.savefig(OUT/'figure_1A_v2.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for group,ax in zip(r,axes):
        plot_rows=group['curves']+group['checks']
        if not group['network'] and (OUT/'pure_ramp_milp_thresholds_v2.json').exists():
            for entry in read('pure_ramp_milp_thresholds_v2.json').values():
                plot_rows=plot_rows+[entry['boundary']['lower_case'],entry['boundary']['upper_case']]+entry['no_ramp_checks']
        for mode,style in [('lp','-'),('milp','--')]:
            for enabled,color in [(True,'tab:red'),(False,'tab:blue')]:
                selected={x['max_up_ramp']:x for x in plot_rows
                          if x['inputs']['mode']==mode and x['inputs']['ramp']==enabled}
                rr=[selected[k] for k in sorted(selected)]
                if not rr: continue
                for metric,marker in [('f1_support','o'),('eens','x')]:
                    ax.plot([x['max_up_ramp'] for x in rr],[max(0,x['result'][metric]) if x['result'][metric]>TOL else 0 for x in rr],style,marker=marker,color=color,label=f'{mode} {metric} '+('with_ramp' if enabled else 'no_ramp'))
        ax.set(title='Network ON' if group['network'] else 'Network OFF: pure ramp',xlabel='Maximum net-load rise (MW/h)',ylabel='Energy (MWh)');ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(OUT/'figure_1B_v2.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for metric,ax in zip(['f1_support','eens'],axes):
        for al,color in [(1.,'tab:blue'),(1.15,'tab:orange'),(1.3,'tab:green')]:
            for mode,style in [('lp','-'),('milp','--')]:
                rr=sorted([x for x in c if x['inputs']['parameter'][0]==al and x['inputs']['mode']==mode],
                          key=lambda x:x['inputs']['parameter'][1])
                if not rr: continue
                ax.plot([x['inputs']['parameter'][1] for x in rr],[0 if x['result'][metric]<=TOL else x['result'][metric] for x in rr],
                        linestyle=style if mode=='lp' else 'None',color=color,
                        marker='o' if mode=='lp' else 'x',markersize=7,
                        label=f'L{al} {mode}'+(' checks' if mode=='milp' else ''))
        ax.set(xlabel='Low-renewable window (h)',ylabel=metric+' (MWh)',title='1C v2');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'figure_1C_v2.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for network,style in [(True,'-'),(False,'--')]:
        rr=[x for x in d['grid'] if x['inputs']['network']==network]
        for metric in ['f1_support','eens']:
            ax.plot([x['inputs']['parameter'] for x in rr],[x['result'][metric] for x in rr],style,marker='o',label=f'{metric} network={network}')
    for metric,color in [('f1_support','red'),('eens','orange')]:
        bb=d['thresholds'][metric]
        if bb['status']=='bracketed':ax.axvspan(*bb['parameter_interval'],color=color,alpha=.3,label=metric+' threshold bracket')
    ax.set(xlabel='Load concentration beta toward bus34',ylabel='Energy (MWh)',title='1D v2: spatial congestion');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'figure_1D_v2.png',dpi=300);plt.close(fig)
    lines=['# IEEE118 节点保供风险触发机理阈值汇总表 v2','',
      '独立合成测试床。单位 MW、MW/h、MWh；判定容差 0.001 MWh。',
      '基准运行策略 88% 与正式风险物理限额 100% 分开；用户已于本轮确认。',
      '扫描只求前三层精确词典序目标，基准额外求成本层；不把超时可行解当最优。','',
      f'基准门槛：{baseline_ok}；8种负荷/风/光边界组合×LP/MILP零风险：{robust_ok}。',
      f'基准 α={ALPHA_BASE}，负荷峰值{BASE.max():.3f}；净负荷峰值{machine["baseline_config"]["net_load_peak"]:.3f}。',
      '最大负载率与弃电：'+str([(x['inputs']['mode'],x['result']['max_line_loading_ratio'],x['result']['curtailment']) for x in basecases]),'',
      '## 1A：容量 / 网络输送阈值','', '|风光倍率|网络|指标|负荷倍率区间|净负荷峰值区间 MW|','|---|---|---|---|---|']
    for x in a['thresholds']:
        for m in ['f1_support','eens']:lines.append(f'|{x["alpha_renewable"]}|{x["network"]}|{m}|{x[m]["parameter_interval"]}|{x[m].get("net_load_peak_interval")}|')
    lines+=['','## 1B：爬坡反事实','',
      '两条路径均为零风光、0–16时低平台、17–23时固定高平台。去网络峰值7200 MW低于静态7380 MW；有网络峰值5500 MW需结合1A零风光稳态边界核验。',
      '每个临界点与代表点均含LP/MILP、有/无爬坡。只有去爬坡后支援和ENS同时归零才能归为纯爬坡；本路径不是天气事件频率模型。',
      '联合标签 risk_total=支援+10×ENS，支援回落而ENS增加不判安全。']
    for group in r:
        lines.append(f'网络={group["network"]}：')
        for m,bb in group['thresholds'].items():lines.append(f'- {m}：{bb["status"]}，参数{bb["parameter_interval"]}，爬坡{bb.get("max_up_ramp_interval")} MW/h。')
    lines+=['','## 1C：持续窗口（LP全网格，MILP仅代表点）','',
       '|负荷倍率|支援首次触发小时区间|ENS首次触发小时区间|','|---|---|---|']
    for entry in machine['duration_thresholds']:
        lines.append(f'|{entry["alpha_load"]}|{entry["f1_support"]["hours_interval"]} ({entry["f1_support"]["status"]})|{entry["eens"]["hours_interval"]} ({entry["eens"]["status"]})|')
    lines+=['',
       '没有储能或燃料能量预算，窗口结果不解释为储能耗尽；0h已风险时不能称2h首次触发。','',
       '## 1D：空间阻塞','',
       '首次支援区间：'+str(machine['spatial_thresholds']['f1_support']['parameter_interval']),
       '首次ENS区间：'+str(machine['spatial_thresholds']['eens']['parameter_interval']),
       'Top5紧约束线路（按网格重复出现次数）：'+str(d['top5_binding_lines']),'',
       '## LP/MILP 偏差','',f'配对数：{len(pairs)}；完整表见lp_milp_comparison_v2.csv。',
       f'最大支援绝对差：{max(abs(x["lp_f1"]-x["milp_f1"]) for x in pairs):.6f} MWh。',
       f'最大ENS绝对差：{max(abs(x["lp_eens"]-x["milp_eens"]) for x in pairs):.6f} MWh。',
       'LP的第一优先目标ENS为整数问题下界；当ENS不同时，次级支援不保证同序。','',
       'Physics G建议爬坡值仅适用于该诊断路径，不能作为所有场景的通用硬阈值。']
    (OUT/'IEEE118节点保供风险触发机理阈值汇总表_v2.md').write_text('\n'.join(lines),encoding='utf-8')
    required=[(a['thresholds'][j]['f1_support'],a['thresholds'][j]['eens'])
              for j in range(len(a['thresholds']))]
    capacity_edges=read('capacity_milp_edges_v2.json') if (OUT/'capacity_milp_edges_v2.json').exists() else []
    capacity_check_count=len({x['label'] for x in capacity_edges if certified(x['milp_case']['result'])})
    spatial_check_count=len({x['inputs']['parameter'] for x in d['integer_checks']
                             if x['inputs']['mode']=='milp' and certified(x['result'])})
    pure_file=OUT/'pure_ramp_milp_thresholds_v2.json'
    pure_milp=read(pure_file.name) if pure_file.exists() else {}
    pure_complete=set(pure_milp)=={'f1_support','eens'}
    duration_checks={(al,h) for al,h in [(1.,12),(1.15,2),(1.15,4),(1.15,6),(1.3,0),(1.3,12)]}
    checked_duration={tuple(x['inputs']['parameter']) for x in c
                      if x['inputs']['mode']=='milp' and certified(x['result'])}
    expected_spatial={v for metric in ['f1_support','eens']
                       for v in d['thresholds'][metric]['parameter_interval'] if v is not None}
    checked_spatial={x['inputs']['parameter'] for x in d['integer_checks']
                     if x['inputs']['mode']=='milp' and certified(x['result'])}
    coverage_ok=(len(required)==6 and len(c)>=18 and len(d['grid'])==18 and len(r)==2
                 and capacity_check_count==24 and expected_spatial<=checked_spatial
                 and duration_checks<=checked_duration and pure_complete)
    records_ok=all(certified(x['result'],x['inputs']['full']) for x in records)
    save('completion_audit_v2.json',dict(passed=baseline_ok and robust_ok and coverage_ok and records_ok,
         baseline_gate=baseline_ok,robustness_gate=robust_ok,records=len(records),pairs=len(pairs),
         scan_coverage=coverage_ok,all_records_certified=records_ok,
         capacity_milp_edges_completed=capacity_check_count,capacity_milp_edges_required=24,
         spatial_milp_edges_completed=spatial_check_count,
         max_constraint_violation=max(x['result']['constraint_violation'] for x in records)))
    machine['ready_for_stage2']=baseline_ok and robust_ok and coverage_ok and records_ok
    machine['validation_status']='complete' if machine['ready_for_stage2'] else 'incomplete_key_milp_checks'
    machine['capacity_milp_checks']=capacity_edges
    machine['duration_milp_checks']=[dict(alpha_load=x['inputs']['parameter'][0],
        hours=x['inputs']['parameter'][1],f1_support=x['result']['f1_support'],eens=x['result']['eens'])
        for x in c if x['inputs']['mode']=='milp']
    machine['spatial_milp_checks']=[dict(beta=x['inputs']['parameter'],
        f1_support=x['result']['f1_support'],eens=x['result']['eens'])
        for x in d['integer_checks'] if x['inputs']['mode']=='milp']
    machine['pure_ramp_milp_thresholds']={m:compact(v['boundary']) for m,v in pure_milp.items()}
    if pure_complete:
        # LP safe-side ramp can already be risky for integer commitments.
        safe=pure_milp['f1_support']['boundary']['max_up_ramp_interval'][0]
        machine['physics_g_ramp_recommendation'].update(
            value_mw_per_hour=safe,requires_milp_calibration=False,
            universally_safe=False,hard_constraint_recommended=False,
            applicability='Soft path-specific feature only; zero RES, 7200MW peak, hour17 step. Validate generated profiles by the risk surrogate.')
    save('thresholds_118_v2.json',machine)
    lines+=['','## 关键整数复核与验证状态','',
            f'容量边界 {capacity_check_count}/24；空间边界 {spatial_check_count}/{len(expected_spatial)}；',
            f'持续代表点 {len(duration_checks & checked_duration)}/{len(duration_checks)}；纯爬坡MILP二分 {pure_complete}。',
            f'当前允许阶段二读取：{machine["ready_for_stage2"]}。',
            'LP边界侧标记仅相对LP而言；若该侧MILP已正支援/正ENS，则不能称作MILP安全边界。',
            '零风光阶跃是剥离爬坡机理的诊断路径，未把它伪称为真实气象联合事件。',
            '基准88%策略最少弃电约211.88MWh，高于原经济调度28.18MWh；用户已确认预留裕度的代价。']
    for m,v in pure_milp.items():
        lines.append(f'纯爬坡MILP {m}：{v["boundary"].get("max_up_ramp_interval")} MW/h；边界no-ramp两侧均零风险须通过审计。')
    (OUT/'IEEE118节点保供风险触发机理阈值汇总表_v2.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',choices=['all','baseline','A','B','C','D','verify','report'],default='all');args=parser.parse_args()
    for key,func in [('baseline',baseline),('A',capacity),('B',ramps),('C',duration),('D',spatial),('report',summarize)]:
        if key=='report' and args.part in ['all','verify']:
            import runpy
            runpy.run_path(str(ROOT/'verify_capacity_edges.py'),run_name='__main__')
            runpy.run_path(str(ROOT/'verify_remaining_v2.py'),run_name='__main__')
            if args.part=='verify': summarize()
        if args.part in ['all',key]:func()
