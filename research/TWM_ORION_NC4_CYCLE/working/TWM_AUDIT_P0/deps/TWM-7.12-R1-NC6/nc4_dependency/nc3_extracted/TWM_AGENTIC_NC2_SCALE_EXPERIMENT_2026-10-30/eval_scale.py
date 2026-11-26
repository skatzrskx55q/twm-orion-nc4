"""NC2 held-out paired exam, registered before execution. Oracles ONLY here, not in selection.
"""
import sys,os,json,time,hashlib,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
WORK=HERE.parent/'agentic_nc1_analysis'
PARENT=WORK/'TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29'
NC1=WORK/'TWM_AGENTIC_NUMERIC_STABILITY_2026-10-30'
P=PARENT/'project'
sys.path[:0]=[str(HERE),str(NC1),str(PARENT),str(P)]
import exam_candidate as E
from numeric_model import numerical_features
from calibrated_candidate import load_calibrated
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_joint,reference_transition,write_joint
CFG=json.loads((HERE/'PROTOCOL_FROZEN_BEFORE_TRAIN.json').read_text())
ARMS=['v712_R1','local_retrained','NC1','NC2']
SCHEDULES=[('standard_amount_1_3','standard',1,3,20),
 ('scrambled_ood_amount_1_3','scrambled_ood',1,3,24),
 ('scrambled_ood_amount_5_8','scrambled_ood',5,8,12),
 ('scrambled_ood_amount_9_12','scrambled_ood',9,12,12)]

def load_models(seed):
    models=E.load_arms(seed)
    original=load_calibrated(seed)
    newer=load_calibrated(seed)
    ck=torch.load(HERE/'checkpoints'/f'nc2_local_{seed}.pt',map_location='cpu',weights_only=True)
    newer.local.load_state_dict(ck['model']);newer.eval()
    models.update(NC1=original,NC2=newer)
    assert E.tripwire({x:models[x] for x in ('v712_R1','local_retrained')})
    return models

@torch.no_grad()
def predict(models,world):
    data,loc=models['factorized'].data(world)
    base,u,p,bits,pp=data
    penalty=bits@F.softplus(-models['NC1'].numeric(numerical_features(u)))
    scores={
      'v712_R1':models['v712_R1'].local.score_cached(data)-models['v712_R1'].lam*penalty,
      'local_retrained':models['local_retrained'].local.score_cached(data)-models['local_retrained'].lam*penalty,
      'NC1':models['NC1'].local.score_cached(data)-models['NC1'].lam*penalty,
      'NC2':models['NC2'].local.score_cached(data)-models['NC2'].lam*penalty,
    }
    return {a:tuple(loc[j] for j in range(len(loc)) if (int(sc.argmax())>>j)&1) for a,sc in scores.items()}

def one(models,worldseed,schedule,amount):
    tpl=dense_template(worldseed,'nc2_sealed_eval',amount)
    state=tpl.state
    alive=set(ARMS)
    r={arm:{'first_error':None,'error_type':None,'invalid_numeric_first':0} for arm in ARMS}
    teacher_actions=0;teacher_changed=0
    for tick in range(90):
        world=scheduled_world(tpl,state,tick,schedule)
        reference=reference_transition(world)
        gold=set(reference_joint(world))
        teacher_actions+=len(gold)
        teacher_changed+=int(reference[0]!=world.state)
        if alive:
            selection=predict(models,world)
            for arm in tuple(alive):
                guess=selection[arm]
                after,allowed,diag=write_joint(world,guess)
                if (after,allowed)!=reference or diag['opposed_relations']:
                    missed=gold-set(guess);extra=set(guess)-gold
                    r[arm].update(first_error=tick+1,error_type='both' if missed and extra else 'miss' if missed else 'extra' if extra else 'state_only',invalid_numeric_first=int(diag['invalid_numeric']))
                    alive.remove(arm)
        state=reference[0]
    for arm in ARMS:
        f=r[arm]['first_error'];r[arm]['complete_90']=int(f is None)
        r[arm]['prefix']=90 if f is None else f-1
        r[arm]['h32']=int(f is None or f>32)
    return {'results':r,'teacher_edits_90':teacher_actions,'teacher_changed_ticks_90':teacher_changed}

def run(seed):
    os.chdir(P);torch.set_num_threads(1)
    models=load_models(seed)
    start=time.monotonic()
    for si,(name,schedule,amin,amax,count) in enumerate(SCHEDULES):
        path=HERE/'results'/f'eval_{seed}_{name}.json'
        obj=json.loads(path.read_text()) if path.exists() else {'seed':seed,'schedule':name,'cases':[]}
        cases=obj['cases']
        for ep in range(len(cases),count):
            ws=CFG['evaluation']['new_base']+seed*10000+si*1000000+ep*71
            amount=amin+ep%(amax-amin+1)
            result=one(models,ws,schedule,amount)
            cases.append({'world_seed':ws,'amount':amount,**result})
            if ep%4==3 or ep==count-1:
                path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
        print('EVAL',seed,name,'H90', {a:sum(x['results'][a]['complete_90'] for x in cases) for a in ARMS},'elapsed',round(time.monotonic()-start,1),flush=True)

def summarize():
    summary={}
    for name,_,amin,amax,count in SCHEDULES:
        rows=[]
        for seed in CFG['train']['seeds']:
            p=HERE/'results'/f'eval_{seed}_{name}.json'
            if not p.exists():raise FileNotFoundError(p)
            rows.extend((seed,x) for x in json.loads(p.read_text())['cases'])
        report={'n':len(rows),'teacher_mean_actions_90':statistics.mean(x['teacher_edits_90'] for s,x in rows),'teacher_mean_changed_ticks_90':statistics.mean(x['teacher_changed_ticks_90'] for s,x in rows)}
        for a in ARMS:
            report[a]={'h90':sum(x['results'][a]['complete_90'] for _,x in rows),
                       'h32':sum(x['results'][a]['h32'] for _,x in rows),
                       'invalid_numeric_first':sum(x['results'][a]['invalid_numeric_first'] for _,x in rows),
                       'mean_prefix':statistics.mean(x['results'][a]['prefix'] for _,x in rows),
                       'error_types':{etype:sum(x['results'][a]['error_type']==etype for _,x in rows) for etype in ['miss','extra','both','state_only']},
                       'by_seed':{str(s):sum(x['results'][a]['complete_90'] for ss,x in rows if ss==s) for s in CFG['train']['seeds']}}
        summary[name]=report
    gain=summary['scrambled_ood_amount_5_8']['NC2']['h90']-summary['scrambled_ood_amount_5_8']['NC1']['h90']
    std=summary['standard_amount_1_3'];small=summary['scrambled_ood_amount_1_3'];high=summary['scrambled_ood_amount_5_8']
    numeric_base=small['NC1']['invalid_numeric_first']+high['NC1']['invalid_numeric_first']
    numeric_new=small['NC2']['invalid_numeric_first']+high['NC2']['invalid_numeric_first']
    summary['gate']={'high_gain_ge3':gain>=3,'standard_drop_le1':std['NC2']['h90']>=std['NC1']['h90']-1,'small_ood_drop_le2':small['NC2']['h90']>=small['NC1']['h90']-2,
                     'numeric_nonincrease':numeric_new<=numeric_base}
    summary['gate']['pass']=all(summary['gate'].values())
    (HERE/'results'/'SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print('FINAL',json.dumps({name:{a:rec[a]['h90'] for a in ARMS} for name,rec in summary.items() if name!='gate'},ensure_ascii=False),flush=True)
    print('GATE',summary['gate'])
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':summarize()
    else:run(int(sys.argv[1]))
