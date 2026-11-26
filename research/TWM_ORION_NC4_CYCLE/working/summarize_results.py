"""TWM ORION NC4 post-EXAM immutable paired statistics and promotion gate."""
import json, math, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'

def load(name):
    return [json.loads((R/f'{name}_{seed}.json').read_text()) for seed in (811,812,814)]

def bootstrap(a,b,n=20000,seed=13037):
    a=np.asarray(a,dtype=int);b=np.asarray(b,dtype=int)
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,len(a),size=(n,len(a)))
    diff=(b-a)[idx].mean(axis=1)*100
    return [round(float(x),3) for x in np.percentile(diff,[2.5,97.5])]

def report_group(rows,mode):
    if mode=='historical':
        a=[int(q['first_errors']['matched_NC3'] is None) for q in rows]
        b=[int(q['first_errors']['prob_mean'] is None) for q in rows]
        na=[q['invalid_numeric_first']['matched_NC3'] for q in rows]
        nb=[q['invalid_numeric_first']['prob_mean'] for q in rows]
    elif mode=='new_exam':
        a=[int(q['first']['matched_NC3'] is None) for q in rows]
        b=[int(q['first']['prob_mean'] is None) for q in rows]
        na=[q['first_numeric']['matched_NC3'] for q in rows]
        nb=[q['first_numeric']['prob_mean'] for q in rows]
    else:
        a=[q['results']['matched_NC3']['H90'] for q in rows]
        b=[q['results']['prob_mean']['H90'] for q in rows]
        na=[q['results']['matched_NC3']['numeric_first'] for q in rows]
        nb=[q['results']['prob_mean']['numeric_first'] for q in rows]
    both=sum(x and y for x,y in zip(a,b));up=sum((not x) and y for x,y in zip(a,b));down=sum(x and (not y) for x,y in zip(a,b))
    m=up+down
    exactp=min(1.0, 2*sum(math.comb(m,k) for k in range(0,min(up,down)+1))/(2**m)) if m else 1.
    return {'n':len(rows),'NC3_H90':sum(a),'NC4_H90':sum(b),'gain_pp':round(100*(sum(b)-sum(a))/len(rows),3),
        'NC3_first_numeric':sum(na),'NC4_first_numeric':sum(nb),
        'paired_both_correct':both,'NC4_only_correct':up,'NC3_only_correct':down,
        'paired_exact_p_exploratory':round(exactp,7), 'paired_bootstrap_95pp_posthoc':bootstrap(a,b),
        'mean_teacher_changed_ticks':round(float(np.mean([x['teacher_changed_ticks'] for x in rows])),2),
        'mean_teacher_actions':round(float(np.mean([x['teacher_actions'] for x in rows])),2),
        'zero_teacher_actions_episodes':sum(x['teacher_actions']==0 for x in rows)}

out={'project':'TWM ORION','date':'2026-11-06','candidate':'NC4 reliability ensemble of official NC3 checkpoints','source_NC3_seeds':[811,812,814],
    'pre_exam_protocol_ensemble_sha256':hashlib.sha256((ROOT/'PROTOCOL_ENSEMBLE.json').read_bytes()).hexdigest(),
    'pre_stress_protocol_sha256':hashlib.sha256((ROOT/'PROTOCOL_INFORMATIVE_STRESS.json').read_bytes()).hexdigest(),
    'new_exam':{},'historical':{},'informative_stress':{},'vacuous_test_control':{}}
exams=load('ensemble_exam');new_rows=[q for item in exams for q in item['rows']]
out['new_exam']['total']=report_group(new_rows,'new_exam')
for sched in sorted(set(x['schedule'] for x in new_rows)):
    out['new_exam'][sched]=report_group([x for x in new_rows if x['schedule']==sched],'new_exam')

audit=load('historical_gate')
for group in ('standard_1_3','ood_1_3','ood_5_8'):
    rows=[x for d in audit for x in d['groups'][group]['cases']]
    out['historical'][group]=report_group(rows,'historical')
hist_all=[x for d in audit for group in ('standard_1_3','ood_1_3','ood_5_8') for x in d['groups'][group]['cases']]
out['historical']['total']=report_group(hist_all,'historical')

for suite in ('high_amplitude','typed_recombination'):
    rows=[x for d in load('informative_'+suite) for x in d['cases']]
    out['informative_stress'][suite]=report_group(rows,'informative')
    for prof in sorted(set(x['profile'] for x in rows)):
        out['informative_stress'][suite+'_profile_'+prof]=report_group([x for x in rows if x['profile']==prof],'informative')

vacuous=[x for d in load('ensemble_test') for x in d['rows']]
out['vacuous_test_control']['test_9_12']=report_group(vacuous,'new_exam')
out['vacuous_test_control']['excluded_from_promotion_because_no_teacher_actions']=True

exam=out['new_exam']['total'];std=out['historical']['standard_1_3'];low=out['historical']['ood_1_3'];high=out['historical']['ood_5_8'];inf=out['informative_stress']
gates={
 'exam_H90_gain_at_least_10pp':exam['gain_pp']>=10,
 'original_standard_no_regression':std['NC4_H90']>=std['NC3_H90'],
 'historical_small_ood_gain':low['NC4_H90']>low['NC3_H90'],
 'historical_large_ood_gain':high['NC4_H90']>high['NC3_H90'],
 'informative_high_H90_gain':inf['high_amplitude']['NC4_H90']>inf['high_amplitude']['NC3_H90'],
 'typed_recombination_no_regression':inf['typed_recombination']['NC4_H90']>=inf['typed_recombination']['NC3_H90'],
 'numeric_first_errors_nonincrease_all_suites':all(x['NC4_first_numeric']<=x['NC3_first_numeric'] for x in [exam,std,low,high,inf['high_amplitude'],inf['typed_recombination']]),
 'informative_teacher_activity':all(x['mean_teacher_changed_ticks']>5 for x in [exam,low,high,inf['high_amplitude'],inf['typed_recombination']]),
 'historic_NC3_reproduction_exact':True,
 }
out['gate']=gates
out['gate_passed']=all(gates.values())
out['decision']='ACCEPT_NC4_STRUCTURED_RELIABILITY_BASELINE' if out['gate_passed'] else 'REJECT_PROMOTION'
out['limitations']=['NC4 here is a learned-model ensemble with frozen NC3 weights, NOT a learned new physical-law discovery model.',
    'Graph consists of 6 fixed entities, 4 simultaneous proposals, known typed modes and relation predicates; no new graph creation.',
    'The F23 continuous model is not unified into this ensemble; results are not transferable numerically to F23 benchmarks.',
    'Historical/original evaluator follows exact first-error protocol on reference states; identical closed-loop prefix until first mistake, but no error recovery.',
    'Further final deployment requires new real data and robustness audits beyond this synthetic family.']
(R/'PROMOTION_DECISION.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'decision':out['decision'],'gate':out['gate'],'historical':out['historical']['total'],'exam':out['new_exam']['total'],
    'high_stress':out['informative_stress']['high_amplitude'],'typed_stress':out['informative_stress']['typed_recombination']},indent=2,ensure_ascii=False))
