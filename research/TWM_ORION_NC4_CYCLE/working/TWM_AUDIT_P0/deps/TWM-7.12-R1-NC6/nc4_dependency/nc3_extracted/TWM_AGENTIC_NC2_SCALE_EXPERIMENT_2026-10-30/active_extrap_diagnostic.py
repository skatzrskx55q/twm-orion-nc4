"""Post-primary diagnostic with active numerical transfers. No training/selection."""
import sys,os,json,time,statistics
from pathlib import Path
from dataclasses import replace
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import eval_scale as E
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_joint,reference_transition,write_joint
CFG=json.loads((HERE/'ACTIVE_EXTRAP_DIAGNOSTIC_PROTOCOL.json').read_text())

def eval_one(models,seed,ep):
    amt=CFG['amounts'][ep%4]
    worldseed=493000000+seed*10000+ep*131
    templ=dense_template(worldseed,'nc2_active_extrap',amt)
    cap=2*amt+8+ep%3
    stocks=tuple(amt+2+ep%3 if i%2==0 else 1+ep%2 for i in range(6))
    templ=replace(templ,state=replace(templ.state,capacities=(cap,)*6,stocks=stocks))
    state=templ.state
    alive=set(E.ARMS)
    rec={a:{'first_error':None,'error_type':None,'invalid_numeric_first':0} for a in E.ARMS}
    acts=0;changed=0
    for tick in range(90):
        world=scheduled_world(templ,state,tick,'scrambled_ood')
        truth=reference_transition(world)
        gold=set(reference_joint(world))
        acts+=len(gold);changed+=int(state!=truth[0])
        if alive:
            pred=E.predict(models,world)
            for a in tuple(alive):
                chosen=pred[a]
                after,allowed,diag=write_joint(world,chosen)
                if (after,allowed)!=truth or diag['opposed_relations']:
                    extra=set(chosen)-gold;missed=gold-set(chosen)
                    rec[a].update(first_error=tick+1,error_type='both' if extra and missed else 'miss' if missed else 'extra' if extra else 'state_only',invalid_numeric_first=int(diag['invalid_numeric']))
                    alive.remove(a)
        state=truth[0]
    for a in E.ARMS:
        f=rec[a]['first_error'];rec[a].update(complete_90=int(f is None),prefix=90 if f is None else f-1)
    return {'world_seed':worldseed,'amount':amt,'teacher_actions':acts,'teacher_changed_ticks':changed,'results':rec}

def run(seed):
    os.chdir(E.P);torch.set_num_threads(1)
    models=E.load_models(seed)
    path=HERE/'results'/f'active_extrap_{seed}.json'
    rows=json.loads(path.read_text())['cases'] if path.exists() else []
    for ep in range(len(rows),CFG['episodes_per_seed']):
        rows.append(eval_one(models,seed,ep))
        path.write_text(json.dumps({'seed':seed,'cases':rows},indent=2)+'\n')
    print('ACTIVE',seed,'teacher actions',sum(x['teacher_actions'] for x in rows), 'H90', {a:sum(x['results'][a]['complete_90'] for x in rows) for a in E.ARMS},flush=True)

def summary():
    rows=[]
    for seed in CFG['seeds']:
        rows+=json.loads((HERE/'results'/f'active_extrap_{seed}.json').read_text())['cases']
    rep={'n':len(rows),'teacher_actions_mean':statistics.mean(x['teacher_actions'] for x in rows),'teacher_changed_ticks_mean':statistics.mean(x['teacher_changed_ticks'] for x in rows)}
    for a in E.ARMS:
        rep[a]={'h90':sum(x['results'][a]['complete_90'] for x in rows),'invalid_numeric_first':sum(x['results'][a]['invalid_numeric_first'] for x in rows),'mean_prefix':statistics.mean(x['results'][a]['prefix'] for x in rows),'error_types':{k:sum(x['results'][a]['error_type']==k for x in rows) for k in ['miss','extra','both','state_only']}}
    (HERE/'results'/'ACTIVE_EXTRAP_SUMMARY.json').write_text(json.dumps(rep,indent=2)+'\n')
    print('ACTIVE_SUMMARY',rep)
if __name__=='__main__':
    if sys.argv[1]=='summary':summary()
    else:run(int(sys.argv[1]))
