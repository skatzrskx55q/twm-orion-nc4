"""TWM ORION NC3 frozen three-seed ensemble, no teacher in inference."""
import torch,numpy as np,json,sys,os,time
from pathlib import Path
from collections import defaultdict
import structured_cycle as v1
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
N=v1.N
MODELS={s:v1.loadnc3(s) for s in (811,812,814)}

def score(world,seed):
    models,cal=MODELS[seed];data,loc=models['factorized'].data(world)
    u=data[1];bits=data[3]
    raw=models[cal['arm']].local.score_cached(data)
    pen=bits@F.softplus(-models['NC2'].numeric(v1.numerical_features(u)))
    return raw-cal['lambda']*pen,loc

@torch.no_grad()
def candidates(world,refseed):
    ss=[];loc=None
    for seed in (811,812,814):
        sc,l=score(world,seed)
        if loc is None:loc=l
        elif l!=loc:raise ValueError('Different candidate bindings')
        ss.append(sc)
    base=ss[(811,812,814).index(refseed)]
    norm=torch.stack([(x-x.mean())/(x.std()+1e-4) for x in ss])
    p=torch.stack([x.softmax(0) for x in ss])
    return {'matched_NC3':base,'norm_mean':norm.mean(0),'prob_mean':p.mean(0),
        'raw_mean':torch.stack(ss).mean(0),'v811':ss[0],'v812':ss[1],'v814':ss[2]},loc

@torch.no_grad()
def eval(seed,split):
    if split=='novel_typed':
        cfg=json.loads((ROOT/'PROTOCOL_ENSEMBLE.json').read_text())['new_typed_recombination_test']
    else:
        cfg=json.loads((ROOT/'PROTOCOL.json').read_text())['splits'][split]
    scores={};rows=[];started=time.monotonic()
    for ep in range(cfg['episodes']):
        ws=cfg['base']+seed*13021+ep*673;amount=cfg['amounts'][(ep+seed)%len(cfg['amounts'])]
        sched=cfg['schedules'][(ep+seed)%len(cfg['schedules'])]
        tpl=N.dense_template(ws,'nc4_'+split,amount)
        if cfg.get('profiles'):
            from structured_cycle_v2 import transform
            tpl=transform(tpl,ws,cfg['profiles'][(ep+seed)%len(cfg['profiles'])])
        state=tpl.state;first={};first_numeric={};changed_ticks=0;teacher_actions=0
        for tick in range(cfg['ticks']):
            w=N.scheduled_world(tpl,state,tick,sched);ref=N.reference_transition(w)
            changed_ticks+=int(ref[0]!=state);teacher_actions+=len(N.reference_joint(w))
            if not first or any(v is None for v in first.values()):
                sc,loc=candidates(w,seed)
                if not first:
                    first={k:None for k in sc};first_numeric={k:0 for k in sc}
                for arm in first:
                    if first[arm] is not None:continue
                    z=int(sc[arm].argmax());chosen=[x for i,x in enumerate(loc) if z&(1<<i)]
                    after,acc,diag=N.write_joint(w,chosen)
                    if (after,acc)!=ref or diag['opposed_relations']:
                        first[arm]=tick+1;first_numeric[arm]=int(diag['invalid_numeric'])
            state=ref[0]
        rows.append({'ws':ws,'amount':amount,'schedule':sched,'profile':cfg.get('profiles', ['original'])[(ep+seed)%len(cfg.get('profiles',['original']))],
         'teacher_changed_ticks':changed_ticks,'teacher_actions':teacher_actions,'first':first,'first_numeric':first_numeric})
    summ={arm:{'H90':sum(r['first'][arm] is None for r in rows),'n':len(rows),
               'mean_prefix':round(sum(90 if r['first'][arm] is None else r['first'][arm]-1 for r in rows)/len(rows),2),
               'numeric_first_errors':sum(r['first_numeric'][arm] for r in rows)} for arm in rows[0]['first']}
    out={'seed':seed,'split':split,'summary':summ,'rows':rows,'duration':round(time.monotonic()-started,1)}
    (ROOT/'results'/f'ensemble_{split}_{seed}.json').write_text(json.dumps(out,indent=2))
    print('ENSEMBLE',seed,split,summ,'seconds',out['duration'],flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('--seed',type=int,default=811);a=p.parse_args();eval(a.seed,a.split)
