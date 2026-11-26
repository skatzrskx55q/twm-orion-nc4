"""Self-contained unchanged-architecture v7.11 optimizer and replay data.
Port of verified TWM compensation training core. Teacher ONLY in offline preparation.
"""
import time,random,hashlib
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
from twm_v711.model import load
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_joint,reference_transition
ROOT=Path(__file__).resolve().parent
P=ROOT/'project'
TC={"replay_schedules":["standard","phase"],"training_epochs":6,"batch_size":12,"steps":180,
    "learning_rate":0.00015,"weight_decay":0.0002,"grad_clip":3.0}

def replay_worlds(seed,num,offset):
    worlds=[];epi=0
    while len(worlds)<num:
        case_seed=75700000+seed*1000+offset+epi*283
        t=dense_template(case_seed,'compensation_train_history',1+epi%3)
        state=t.state;sch=TC['replay_schedules'][epi%2]
        for tick in range(45):
            w=scheduled_world(t,state,tick,sch)
            worlds.append(w)
            state=reference_transition(w)[0] # OFFLINE training example construction
            if len(worlds)==num:break
        epi+=1
    return worlds

def mask(w,loc):
    true=set(reference_joint(w)) # OFFLINE training label; no teacher in inference
    m={x:j for j,x in enumerate(loc)}
    return sum(1<<m[x] for x in true) if true.issubset(m) else None

def cache(model,worlds):
    d=[];hasher=hashlib.sha256();classes=[]
    for w in worlds:
        with torch.no_grad():b,res,rel,loc=model.features(w)
        y=mask(w,loc)
        if y is None:raise AssertionError('Teacher subset absent: '+w.domain)
        d.append((b.detach(),res.detach(),rel.detach(),y));classes.append(y)
        hasher.update(repr((w.domain,w.state.stocks,tuple(sorted(w.state.facts)),tuple((p.identity,p.law.amount,p.priority,p.law.mode) for p in w.proposals),y)).encode())
    return d,hasher.hexdigest(),dict(Counter(classes))

def train_one(seed,arm,worlds):
    torch.manual_seed(seed*100+7)
    model=load(str(P/f'checkpoints_v711/checkpoint_{seed}.pt'));model.train()
    data,data_hash,classes=cache(model,worlds)
    rng=random.Random(seed*10007+401)
    order=[]
    for epoch in range(TC['training_epochs']):
        perm=list(range(len(data)));rng.shuffle(perm);order.extend(perm)
    assert len(order)==TC['batch_size']*TC['steps']
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=TC['learning_rate'],weight_decay=TC['weight_decay'])
    losses=[];st=time.monotonic()
    for step in range(TC['steps']):
        opt.zero_grad();total=0.
        for k in order[step*TC['batch_size']:(step+1)*TC['batch_size']]:
            b,res,rel,y=data[k]
            logits=model.energies(b,res,rel)
            ls=F.cross_entropy(logits[None],torch.tensor([y]))/TC['batch_size']
            ls.backward();total+=float(ls.detach())
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),TC['grad_clip'])
        opt.step()
        if step in (0,29,59,89,119,149,179):losses.append([step,total])
    model.eval()
    orig=torch.load(P/f'checkpoints_v711/checkpoint_{seed}.pt',weights_only=True,map_location='cpu')
    ck=ROOT/'checkpoints'/f'{arm}_{seed}.pt'
    torch.save(dict(model=model.state_dict(),parent_path=orig['parent_path'],width=model.width,arm=arm,seed=seed,steps=TC['steps'],dataset_sha256=data_hash),ck)
    return {'seed':seed,'arm':arm,'dataset_sha256':data_hash,'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),
            'losses':losses,'histogram':classes,'seconds':round(time.monotonic()-st,1)}
