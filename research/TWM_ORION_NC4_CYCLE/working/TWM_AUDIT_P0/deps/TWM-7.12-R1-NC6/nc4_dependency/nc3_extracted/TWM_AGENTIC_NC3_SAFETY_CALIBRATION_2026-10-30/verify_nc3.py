"""NC3 audit: immutable source hashes, train-only selection, episode hashes, oracle tripwire and exact replay."""
import os,sys,json,hashlib,random,math
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import eval_nc3 as E
import active_extrap_nc3 as A
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
CFG=json.loads((HERE/'PROTOCOL_FROZEN_BEFORE_DEV.json').read_text())
CHECKS=0

def check(ok,msg):
    global CHECKS
    CHECKS+=1
    if not ok:raise AssertionError(msg)

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify():
    torch.set_num_threads(1);os.chdir(E.P)
    manifest=(HERE/'PROTOCOL_SHA256.txt').read_text().split()[0]
    check(digest(HERE/'PROTOCOL_FROZEN_BEFORE_DEV.json')==manifest,'protocol changed')
    frozen=json.loads((HERE/'FROZEN_WEIGHTS_HASHES.json').read_text())
    for rel,sha in frozen.items():
        path=HERE.parent/rel
        check(path.is_file() and digest(path)==sha,'frozen checkpoint '+rel)
    for seed in CFG['seeds']:
        sel=json.loads((HERE/'results'/f'select_{seed}.json').read_text())
        c=sel['table']; nc1=sum(c['NC1'][k]['numeric_invalid'] for k in ('low','high','boundary'))
        approved=[]
        for m in CFG['candidates']['numeric_multiplier_vs_NC2']:
            name=f'NC2_x{m:g}'; row=c[name]; base=c['NC2_x1']
            invalid=sum(row[k]['numeric_invalid'] for k in ('low','high','boundary'))
            if invalid<=nc1 and row['low']['ce']<=1.1*base['low']['ce']+1e-12 and row['high']['ce']<=1.1*base['high']['ce']+1e-12:
                approved.append((0.5*(row['low']['ce']+row['high']['ce']),abs(m-1),m,name))
        approved.sort()
        check(sel['selected']['dev_arm']==(approved[0][3] if approved else 'NC1'),f'selection ungrounded {seed}')
        model,cal=E.load_models(seed)
        check(cal==sel['selected'],f'calibration load mismatch {seed}')
        # No teacher/oracle/numeric hard gating in neural inference.
        import twm_v77.world as w77
        import twm_v76.world as w76
        replacements=[]
        def forbidden(*args,**kwargs):raise AssertionError('forbidden oracle in inference')
        try:
            for module in [w77,w76]:
                for key in ('reference_transition','reference_joint','numeric_legal'):
                    if hasattr(module,key):replacements.append((module,key,getattr(module,key)));setattr(module,key,forbidden)
            test=dense_template(750005+seed,'nc3_tripwire',2)
            world=scheduled_world(test,test.state,0,'standard')
            preds=E.predict(model,cal,world)
            check(set(preds)==set(E.ARMS),f'oracle tripwire {seed}')
        finally:
            for module,key,value in replacements:setattr(module,key,value)
    summary=json.loads((HERE/'results'/'SUMMARY.json').read_text())
    for si,(name,sch,amin,amax,total) in enumerate(CFG['exam']['schedules']):
        rows=[]
        for seed in CFG['seeds']:
            obj=json.loads((HERE/'results'/f'eval_{seed}_{name}.json').read_text())
            cases=obj['cases'];check(len(cases)==total,f'case count {seed} {name}')
            for j,case in enumerate(cases):
                expected_seed=CFG['exam']['world_base']+seed*10000+si*1000000+j*71
                expected_amt=amin+j%(amax-amin+1)
                check(case['world_seed']==expected_seed and case['amount']==expected_amt,f'world seed formula {seed} {name} {j}')
                for arm in E.ARMS:
                    r=case['results'][arm]
                    check(r['complete_90']==int(r['first_error'] is None),f'invalid H90 {seed} {name} {j}')
                    check(r['prefix']==(90 if r['first_error'] is None else r['first_error']-1),f'invalid prefix {seed} {name} {j}')
                rows.append((seed,case))
        for arm in E.ARMS:
            check(summary[name][arm]['h90']==sum(x['results'][arm]['complete_90'] for _,x in rows),f'summary H90 {name} {arm}')
            check(summary[name][arm]['invalid_numeric_first']==sum(x['results'][arm]['invalid_numeric_first'] for _,x in rows),f'summary numeric {name} {arm}')
    # Regenerate 6 saved episodes with the original checkpoints. No changes to data or weights.
    tests=[(811,'standard_1_3',0),(812,'ood_1_3',3),(814,'ood_5_8',5),(811,'ood_5_8',7),(812,'standard_1_3',9),(814,'ood_1_3',2)]
    cache={}
    for seed,name,j in tests:
        if seed not in cache:cache[seed]=E.load_models(seed)
        models,cal=cache[seed]
        row=json.loads((HERE/'results'/f'eval_{seed}_{name}.json').read_text())['cases'][j]
        sched=next(s for n,s,mi,ma,tot in CFG['exam']['schedules'] if n==name)
        recalculated=E.episode(models,cal,row['world_seed'],sched,row['amount'])
        check(recalculated=={'results':row['results'],'teacher_actions':row['teacher_actions'],'teacher_changed':row['teacher_changed']},f'replay mismatch {seed} {name} {j}')
    # Check active post-hoc report, without claiming a training-blind result.
    active=json.loads((HERE/'results'/'ACTIVE_SUMMARY.json').read_text())
    rows=[]
    for seed in CFG['seeds']:
        rows+=json.loads((HERE/'results'/f'active_{seed}.json').read_text())['cases']
    for arm in E.ARMS:
        check(active[arm]['h90']==sum(row['results'][arm]['complete_90'] for row in rows),f'active count {arm}')
    gate=summary['gate']
    check(all(gate[k] for k in ('high_nondecrease','low_drop_le2','std_drop_le1','numeric_le_nc1'))==gate['passed'],'gate tally')
    print(f'PASS {CHECKS} checks; 6 exact 90-step replays, 168 cases assessed, frozen weights and training-only selection verified')

if __name__=='__main__':verify()
