#!/usr/bin/env python3
"""TWM ORION NC4 candidate cycle: learned whole-set structural correction to untouched NC3.
For TRAIN/DEV labels the historical teacher is used offline only. At inference the
network sees raw candidate features, hypothetical signed resource outcomes and
frozen NC3 scores. No gold, binary validity flags, hard legality mask or state repair.
"""
from __future__ import annotations
import os,sys,json,random,time,copy,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'working'/'TWM_AUDIT_P0'/'deps'/'TWM-7.12-R1-NC6'/'nc4_dependency'/'nc3_extracted'
NC3=D/'TWM_AGENTIC_NC3_SAFETY_CALIBRATION_2026-10-30'
sys.path.insert(0,str(NC3))
import eval_nc3 as N
from twm_v76.world import single_cases
from twm_v75.world import enumerate_bindings
from twm_v77.world import delta
import torch.nn.functional as TF
from numeric_model import numerical_features
PFILE=ROOT/'PROTOCOL.json'
P=json.loads(PFILE.read_text()); P_HASH=hashlib.sha256(PFILE.read_bytes()).hexdigest()
torch.set_num_threads(1)
os.chdir(N.P)

class Head(nn.Module):
    def __init__(self,hidden=96):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(178,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,base):
        # x = [B,16,177]; bias-free centering across candidate masks
        r=self.net(x).squeeze(-1)
        return base+r-r.mean(dim=-1,keepdim=True)

def loadnc3(seed):
    models,cal=N.load_models(seed)
    for v in models.values():
        if hasattr(v,'parameters'):
            for w in v.parameters(): w.requires_grad_(False)
    return models,cal

@torch.no_grad()
def features(world,models,cal):
    data,loc=models['factorized'].data(world)
    raw,u,p,bits,pp=data
    model=models[cal['arm']]
    penalty=bits@TF.softplus(-models['NC2'].numeric(numerical_features(u)))
    base=model.local.score_cached(data)-cal['lambda']*penalty
    # Generic declared typed deltas, not teacher acceptance or feasibility tests.
    s=world.state;n=len(s.entities);idx={q:i for i,q in enumerate(s.entities)}
    cases=single_cases(world)
    d=np.zeros((len(loc),n),dtype=np.float32)
    for j,(proposal,k) in enumerate(loc):
        c=cases[proposal];v=list(enumerate_bindings(c))[k];
        for node,change in delta(c.law,v[0],v[1]).items():d[j,idx[node]]+=change/16.
    a=torch.tensor(d)
    stocks=torch.tensor(s.stocks,dtype=torch.float32)/16.
    caps=torch.tensor(s.capacities,dtype=torch.float32)/16.
    after=stocks[None,:]+bits@a
    relstock=after/caps[None,:].clamp_min(.05)
    before=(stocks/caps.clamp_min(.05))[None,:].expand(16,-1)
    selected_u=bits@u
    selected_p=pp@p if len(p) else torch.zeros((16,10))
    # Explicitly do not generate illegal/allowed flags or per-law priority decisions.
    b=base-base.mean();b=b/(base.std()+1e-5)
    g=(base.max()-base.topk(2).values[-1]).clamp(0,20).expand(16,1)
    out=torch.cat([u.flatten().expand(16,-1),p.flatten().expand(16,-1),
       bits,pp,selected_u,selected_p,stocks[None].expand(16,-1),caps[None].expand(16,-1),
       after,relstock,before,(bits@a),b[:,None],g],-1)
    # dims: 48+60+4+6+12+10+6+6+6+6+6+6+1+1=178? 
    assert out.shape==(16,178),(out.shape,len(loc))
    return out.contiguous(),base.contiguous(),loc

def label(world,loc):
    true=set(N.reference_joint(world))
    return sum(1<<j for j,v in enumerate(loc) if v in true)

def make_worlds(seed,split,models,cal):
    cfg=P['splits'][split];rows=[];baseworld=cfg['base'];t=time.monotonic()
    amounts=cfg['amounts'];schedules=cfg['schedules'];episodes=cfg['episodes'];ticks=cfg['ticks']
    for ep in range(episodes):
        ws=baseworld+seed*13021+ep*673
        amt=amounts[(ep+seed)%len(amounts)]
        templ=N.dense_template(ws,'nc4_'+split,amt);state=templ.state
        sched=schedules[(ep+seed)%len(schedules)]
        for tick in range(ticks):
            world=N.scheduled_world(templ,state,tick,sched)
            x,b,loc=features(world,models,cal)
            gold=label(world,loc)
            rows.append((x,b,gold))
            state=N.reference_transition(world)[0]
    print('DATA',split,seed,len(rows),'sec',round(time.monotonic()-t,2),flush=True)
    return {'x':torch.stack([r[0] for r in rows]),'base':torch.stack([r[1] for r in rows]),
             'y':torch.tensor([r[2] for r in rows],dtype=torch.long)}

def metrics(net,data):
    with torch.no_grad():
        sc=net(data['x'],data['base']) if net is not None else data['base']
        correct=int((sc.argmax(-1)==data['y']).sum().item())
        return {'n':len(data['y']),'correct':correct,'accuracy':correct/len(data['y']),
               'ce':float(F.cross_entropy(sc,data['y']))}

def run_train(seed):
    models,cal=loadnc3(seed)
    tr=make_worlds(seed,'train',models,cal)
    dev=make_worlds(seed,'dev',models,cal)
    log={'seed':seed,'protocol_sha256':P_HASH,'NC3_dev':metrics(None,dev),'variants':{}}
    for arm,reg in P['variants'].items():
        torch.manual_seed(seed+983);net=Head();optimizer=torch.optim.AdamW(net.parameters(),lr=P['train']['lr'],weight_decay=1e-5)
        rng=np.random.default_rng(seed+74);best=(-1.,float('-inf'));selected=None;stepbest=None;history=[]
        for step in range(1,P['train']['steps']+1):
            ix=torch.tensor(rng.integers(len(tr['y']),size=P['train']['batch']))
            xb,bb,yb=tr['x'][ix],tr['base'][ix],tr['y'][ix]
            scores=net(xb,bb)
            r=scores-bb
            loss=F.cross_entropy(scores,yb)+reg*r.square().mean()
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.0);optimizer.step()
            if step in P['train']['eval_steps']:
                devmet=metrics(net,dev)
                # select by dev accuracy then CE, never EXAM
                key=(devmet['accuracy'],-devmet['ce'])
                history.append({'step':step,**devmet})
                if key>best:best=key;selected=copy.deepcopy(net.state_dict());stepbest=step
        out=ROOT/'checkpoints';out.mkdir(exist_ok=True)
        torch.save({'model':selected,'seed':seed,'arm':arm,'protocol_sha256':P_HASH,'step':stepbest},out/f'{arm}_{seed}.pt')
        log['variants'][arm]={'step':stepbest,'dev':next(i for i in history if i['step']==stepbest),'history':history}
        print('TRAIN',seed,arm,log['variants'][arm]['dev'],flush=True)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/f'train_{seed}.json').write_text(json.dumps(log,indent=2))

@torch.no_grad()
def predict(world,models,cal,variant=None):
    x,b,loc=features(world,models,cal)
    if variant is not None:b=variant(x[None],b[None])[0]
    z=int(b.argmax());return tuple(v for k,v in enumerate(loc) if z&(1<<k)),z,b

@torch.no_grad()
def eval_episodes(seed,split):
    from collections import defaultdict
    models,cal=loadnc3(seed)
    chk={a:torch.load(ROOT/'checkpoints'/f'{a}_{seed}.pt',map_location='cpu',weights_only=True) for a in P['variants']}
    nets={a:Head().eval() for a in chk}
    for a,net in nets.items():
        assert chk[a]['protocol_sha256']==P_HASH
        net.load_state_dict(chk[a]['model'])
    cfg=P['splits'][split];rows=[]
    for ep in range(cfg['episodes']):
        ws=cfg['base']+seed*13021+ep*673
        amt=cfg['amounts'][(ep+seed)%len(cfg['amounts'])]
        sched=cfg['schedules'][(ep+seed)%len(cfg['schedules'])]
        tpl=N.dense_template(ws,'nc4_'+split,amt);state=tpl.state
        alive={a:True for a in ['NC3',*nets]}
        errors={a:None for a in alive};nums={a:0 for a in alive};types={a:None for a in alive}
        for tick in range(cfg['ticks']):
            world=N.scheduled_world(tpl,state,tick,sched)
            ref=N.reference_transition(world);gold=set(N.reference_joint(world))
            if any(alive.values()):
                x,b,loc=features(world,models,cal)
                allscore={'NC3':b}
                for a,net in nets.items():
                    if alive[a]:allscore[a]=net(x[None],b[None])[0]
                for a,scores in allscore.items():
                    if not alive[a]:continue
                    z=int(scores.argmax()); chosen=tuple(v for k,v in enumerate(loc) if z&(1<<k))
                    after,accepted,diag=N.write_joint(world,chosen)
                    if (after,accepted)!=ref or diag['opposed_relations']:
                        errors[a]=tick+1;nums[a]=int(diag['invalid_numeric']);
                        types[a]='numeric' if diag['invalid_numeric'] else 'relational' if diag['opposed_relations'] else 'causal';alive[a]=False
            state=ref[0]
        rows.append({'worldseed':ws,'schedule':sched,'amount':amt,'variants':{
            a:{'H90':int(errors[a] is None),'first_error':errors[a],'prefix':cfg['ticks'] if errors[a] is None else errors[a]-1,
               'invalid_numeric_first':nums[a],'first_error_type':types[a]} for a in errors}})
        if ep%8==7:print('EVAL',seed,split,ep+1,'/',cfg['episodes'],flush=True)
    out={'seed':seed,'split':split,'protocol_sha256':P_HASH,'cases':rows}
    (ROOT/'results'/f'{split}_{seed}.json').write_text(json.dumps(out,indent=2))
    from collections import Counter
    return {a:{'H90':sum(r['variants'][a]['H90'] for r in rows),'n':len(rows),'numeric':sum(r['variants'][a]['invalid_numeric_first'] for r in rows),
       'mean_prefix':round(sum(r['variants'][a]['prefix'] for r in rows)/len(rows),2)} for a in rows[0]['variants']}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['train','exam','test','dev_h90']);ap.add_argument('--seed',type=int,default=811)
    args=ap.parse_args()
    if args.command=='train':run_train(args.seed)
    elif args.command in ('exam','test','dev_h90'):
        print(json.dumps(eval_episodes(args.seed,args.command),indent=2),flush=True)
