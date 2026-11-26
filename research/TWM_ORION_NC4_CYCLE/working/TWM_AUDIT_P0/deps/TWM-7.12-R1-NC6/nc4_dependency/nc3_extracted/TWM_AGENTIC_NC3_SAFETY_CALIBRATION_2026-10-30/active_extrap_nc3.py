"""Post-primary diagnostic. The model and lambda cannot be adjusted from these results."""
import os,sys,json,statistics
from pathlib import Path
from dataclasses import replace
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import eval_nc3 as E
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_joint,reference_transition,write_joint
CFG=json.loads((HERE/'ACTIVE_DIAGNOSTIC_AFTER_EXAM.json').read_text())

def run(seed):
    torch.set_num_threads(1);os.chdir(E.P)
    models,cal=E.load_models(seed)
    path=HERE/'results'/f'active_{seed}.json'
    rows=json.loads(path.read_text())['cases'] if path.exists() else []
    for ep in range(len(rows),CFG['per_seed']):
        amount=CFG['amounts'][ep%len(CFG['amounts'])]
        ws=CFG['world_base']+seed*10000+ep*131
        templ=dense_template(ws,'nc3_active_diagnostic',amount)
        capacity=2*amount+8+ep%3
        stocks=tuple(amount+2+ep%3 if i%2==0 else 1+ep%2 for i in range(6))
        templ=replace(templ,state=replace(templ.state,capacities=(capacity,)*6,stocks=stocks))
        state=templ.state;alive=set(E.ARMS)
        out={a:{'first_error':None,'invalid_numeric_first':0} for a in E.ARMS}
        acts=0;changed=0
        for tick in range(90):
            w=scheduled_world(templ,state,tick,'scrambled_ood');truth=reference_transition(w)
            gold=set(reference_joint(w))
            acts+=len(gold);changed+=int(state!=truth[0])
            if alive:
                predictions=E.predict(models,cal,w)
                for arm in tuple(alive):
                    chosen=predictions[arm]
                    predicted,allowed,diag=write_joint(w,chosen)
                    if (predicted,allowed)!=truth or diag['opposed_relations']:
                        out[arm].update(first_error=tick+1,invalid_numeric_first=int(bool(diag['invalid_numeric'])))
                        alive.remove(arm)
            state=truth[0]
        for arm in E.ARMS:
            f=out[arm]['first_error'];out[arm]['complete_90']=int(f is None);out[arm]['prefix']=90 if f is None else f-1
        rows.append({'world_seed':ws,'amount':amount,'teacher_actions':acts,'teacher_changed':changed,'results':out})
        path.write_text(json.dumps({'seed':seed,'cases':rows},indent=2)+'\n')
    print('NC3_ACTIVE',seed,{arm:sum(x['results'][arm]['complete_90'] for x in rows) for arm in E.ARMS},flush=True)

def summarize():
    data=[]
    for seed in CFG['seeds']:
        a=json.loads((HERE/'results'/f'active_{seed}.json').read_text())['cases']
        assert len(a)==CFG['per_seed']
        data+=a
    rep={'n':len(data),'teacher_actions_mean':statistics.mean(x['teacher_actions'] for x in data),'teacher_changed_mean':statistics.mean(x['teacher_changed'] for x in data)}
    for arm in E.ARMS:
        rep[arm]={'h90':sum(x['results'][arm]['complete_90'] for x in data),'invalid_numeric_first':sum(x['results'][arm]['invalid_numeric_first'] for x in data),'mean_prefix':round(statistics.mean(x['results'][arm]['prefix'] for x in data),3)}
    (HERE/'results'/'ACTIVE_SUMMARY.json').write_text(json.dumps(rep,indent=2)+'\n')
    print('NC3_ACTIVE_FINAL',rep,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='summary':summarize()
    else:run(int(sys.argv[1]))
