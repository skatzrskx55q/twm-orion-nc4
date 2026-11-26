#!/usr/bin/env python3
"""TWM ORION structured v2: long-prefix and mixed-mode learned residual energy.
Oracle labels only in offline synthetic datasets and assessment. No programmatic
feasibility classifications, arbitrary causal laws, or hard mask filtering in scoring.
"""
import os,json,copy,hashlib,sys,time,random,argparse
from pathlib import Path
from dataclasses import replace
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
import structured_cycle as v1
root=Path(__file__).resolve().parents[1]
Pfile=root/'PROTOCOL_V2.json'
P=json.loads(Pfile.read_text()); H=hashlib.sha256(Pfile.read_bytes()).hexdigest()


def transform(tpl,seed,profile):
    if profile=='original':return tpl
    rng=random.Random(seed+90017)
    props=[]
    for j,x in enumerate(tpl.proposals):
        law=x.law
        if profile=='balanced':mode=rng.choice(['transfer','consume','produce'])
        elif profile=='consume_bias':mode=rng.choice(['consume','consume','produce','transfer'])
        elif profile=='produce_bias':mode=rng.choice(['produce','produce','consume','transfer'])
        elif profile=='heldout_pattern':mode=('consume','produce','transfer','produce','consume','transfer')[j%6]
        else:raise ValueError(profile)
        add=bool(j%2) if profile=='heldout_pattern' else bool(rng.randint(0,1))
        law=replace(law,mode=mode,relation_add=add)
        props.append(replace(x,law=law))
    return replace(tpl,proposals=tuple(props))


def make(seed,split,models,cal):
    cfg=P['splits'][split];rows=[];ts=time.monotonic()
    for ep in range(cfg['episodes']):
        ws=cfg['base']+seed*13021+ep*673
        amt=cfg['amounts'][(ep+seed)%len(cfg['amounts'])]
        sched=cfg['schedules'][(ep+seed)%len(cfg['schedules'])]
        profile=cfg['profiles'][(ep+seed)%len(cfg['profiles'])]
        tpl=transform(v1.N.dense_template(ws,'nc4v2_'+split,amt),ws,profile)
        state=tpl.state
        for tick in range(cfg['ticks']):
            world=v1.N.scheduled_world(tpl,state,tick,sched)
            x,b,loc=v1.features(world,models,cal)
            gold=v1.label(world,loc)
            rows.append((x,b,gold,ep,profile))
            state=v1.N.reference_transition(world)[0]
    print('DATA',split,seed,len(rows),'seconds',round(time.monotonic()-ts,2),flush=True)
    return {'x':torch.stack([r[0] for r in rows]),'base':torch.stack([r[1] for r in rows]),
        'y':torch.tensor([r[2] for r in rows]),'episode':torch.tensor([r[3] for r in rows]),'profile':[r[4] for r in rows]}


def gate(scores,y,groups):
    pred=scores.argmax(-1)
    good=(pred==y)
    return {'accuracy':round(float(good.float().mean()),6),'correct':int(good.sum()),
        'H90':int(good.reshape(-1,90).all(-1).sum()) if len(good)%90==0 else None,
        'n':len(good)}

@torch.no_grad()
def evaluate_candidate(net,data,alphas):
    net.eval();s=net(data['x'],data['base']);out={}
    for alpha in alphas:
        pred=data['base']+alpha*(s-data['base'])
        met=gate(pred,data['y'],data['episode'])
        met['ce']=round(float(F.cross_entropy(pred,data['y'])),6)
        out[str(alpha)]=met
    return out


def train(seed):
    models,cal=v1.loadnc3(seed)
    tr=make(seed,'train',models,cal);dev=make(seed,'dev',models,cal)
    print('NC3 DEV',gate(dev['base'],dev['y'],dev['episode']),flush=True)
    output={'seed':seed,'protocol_sha256':H,'NC3_dev':gate(dev['base'],dev['y'],dev['episode']),'arms':{}}
    for arm,reg in P['variants'].items():
        torch.manual_seed(seed+319);net=v1.Head()
        opt=torch.optim.AdamW(net.parameters(),lr=P['train']['lr'],weight_decay=1e-5)
        rng=np.random.default_rng(seed+612)
        best=(-1,-1,-1e9);snap=None;stepbest=0;alpha_best=0;hist=[]
        for step in range(1,P['train']['steps']+1):
            ix=torch.tensor(rng.integers(len(tr['y']),size=P['train']['batch']))
            sc=net(tr['x'][ix],tr['base'][ix]);r=sc-tr['base'][ix]
            loss=F.cross_entropy(sc,tr['y'][ix])+reg*r.square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            if step in P['train']['eval_steps']:
                records=evaluate_candidate(net,dev,P['alphas'])
                hist.append({'step':step,'alphas':records})
                for alpha in P['alphas']:
                    m=records[str(alpha)]
                    key=(m['H90'],m['correct'],-m['ce'])
                    if key>best:
                        best=key;stepbest=step;alpha_best=alpha;snap=copy.deepcopy(net.state_dict())
        ck=root/'checkpoints'/f'v2_{arm}_{seed}.pt'
        torch.save({'model':snap,'seed':seed,'arm':arm,'step':stepbest,'alpha':alpha_best,'protocol_sha256':H},ck)
        output['arms'][arm]={'step':stepbest,'alpha':alpha_best,'selected_dev':next(h['alphas'][str(alpha_best)] for h in hist if h['step']==stepbest),'hist':hist}
        print('TRAIN V2',seed,arm,output['arms'][arm]['selected_dev'],'alpha',alpha_best,'step',stepbest,flush=True)
    (root/'results'/f'v2_train_{seed}.json').write_text(json.dumps(output,indent=2))


def loaded(seed):
    net={};alpha={}
    for arm in P['variants']:
        ck=torch.load(root/'checkpoints'/f'v2_{arm}_{seed}.pt',weights_only=True,map_location='cpu')
        assert ck['protocol_sha256']==H
        n=v1.Head().eval();n.load_state_dict(ck['model']);net[arm]=n;alpha[arm]=ck['alpha']
    return net,alpha

@torch.no_grad()
def eval_episodes(seed,split):
    models,cal=v1.loadnc3(seed);net,alpha=loaded(seed)
    cfg=P['splits'][split];rows=[]
    for ep in range(cfg['episodes']):
        ws=cfg['base']+seed*13021+ep*673
        amt=cfg['amounts'][(ep+seed)%len(cfg['amounts'])]
        sched=cfg['schedules'][(ep+seed)%len(cfg['schedules'])]
        profile=cfg['profiles'][(ep+seed)%len(cfg['profiles'])]
        tpl=transform(v1.N.dense_template(ws,'nc4v2_'+split,amt),ws,profile)
        state=tpl.state
        variants={'NC3':None,**{a:None for a in net}}
        errors={a:None for a in variants};illegal={a:0 for a in variants}
        changed_ticks=0;chosen_total=0
        for tick in range(cfg['ticks']):
            world=v1.N.scheduled_world(tpl,state,tick,sched)
            ref=v1.N.reference_transition(world)
            changed_ticks+=int(ref[0]!=state)
            chosen_total+=len(v1.N.reference_joint(world))
            if any(r is None for r in errors.values()):
                x,b,loc=v1.features(world,models,cal)
                for arm in variants:
                    if errors[arm] is not None:continue
                    if arm=='NC3':s=b
                    else:s=b+alpha[arm]*(net[arm](x[None],b[None])[0]-b)
                    index=int(s.argmax());selected=tuple(v for j,v in enumerate(loc) if index&(1<<j))
                    after,accepted,diag=v1.N.write_joint(world,selected)
                    if (after,accepted)!=ref or diag['opposed_relations']:
                        errors[arm]=tick+1;illegal[arm]=int(diag['invalid_numeric'])
            state=ref[0]
        rows.append({'world_seed':ws,'amount':amt,'schedule':sched,'profile':profile,'teacher_changed_ticks':changed_ticks,'teacher_actions':chosen_total,
            'models':{a:{'H90':int(errors[a] is None),'prefix':90 if errors[a] is None else errors[a]-1,
               'first_error':errors[a],'numeric_invalid_first':illegal[a]} for a in variants}})
        if ep%8==7:print('V2 EVAL',seed,split,ep+1,flush=True)
    data={'seed':seed,'split':split,'protocol_sha256':H,'cases':rows}
    (root/'results'/f'v2_{split}_{seed}.json').write_text(json.dumps(data,indent=2))
    return {arm:{'H90':sum(z['models'][arm]['H90'] for z in rows),'n':len(rows),
       'num_invalid':sum(z['models'][arm]['numeric_invalid_first'] for z in rows),
       'mean_prefix':round(sum(z['models'][arm]['prefix'] for z in rows)/len(rows),2)} for arm in variants}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=['train','eval']);ap.add_argument('--seed',type=int,default=811);ap.add_argument('--split',default='dev_h90')
    a=ap.parse_args()
    if a.cmd=='train':train(a.seed)
    else:print(json.dumps(eval_episodes(a.seed,a.split),indent=2),flush=True)
