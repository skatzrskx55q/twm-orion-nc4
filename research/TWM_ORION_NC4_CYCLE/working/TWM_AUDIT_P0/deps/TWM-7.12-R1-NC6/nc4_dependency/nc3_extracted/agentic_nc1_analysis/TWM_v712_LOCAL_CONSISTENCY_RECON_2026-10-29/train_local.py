"""Independent approximation of lost local_consistency, NOT recovered v7.12.
Offline oracle only creates training labels; deployment inference is neural energy selection.
Frozen R1 numeric and v7.11; fine-tune EXISTING factor unary/pair (no new head).
"""
import os,sys,json,random,time,hashlib,copy
from collections import Counter
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent;P=ROOT/'project'
sys.path[:0]=[str(ROOT),str(P)]
import experiment as X
import train_core as C
from factor_model import load_factor
from numeric_model import NumericConfidence,numerical_features
from twm_v76.world import single_cases
from twm_v75.world import enumerate_bindings
CFG=json.loads((ROOT/'PROTOCOL_PRETRAIN.json').read_text())

def boundary_worlds(seed,n):
    # Source worlds generated entirely from TRAIN-only seed space.
    old=X.transfer_worlds(seed+900,n)
    out=[]
    for i,w in enumerate(old):
        stocks=list(w.state.stocks);caps=w.state.capacities
        cases=single_cases(w)
        j=i%len(cases)
        bindings=list(enumerate_bindings(cases[j]))
        u,v,_=bindings[0]
        ix={e:k for k,e in enumerate(w.state.entities)}
        src=ix[u];dst=ix[v];amt=cases[j].law.amount
        mode=i%4
        # State construction is TRAIN data augmentation; reference labels subsequently
        # calculated by OFFLINE ground-truth, never during neural selection.
        if mode in (0,1):stocks[src]=max(0,min(caps[src],amt+(-1 if mode==0 else 0)))
        else:stocks[dst]=max(0,min(caps[dst],caps[dst]-amt+(-1 if mode==2 else 0)))
        out.append(replace(w,state=replace(w.state,stocks=tuple(stocks))))
    return out

def dataset(seed,dev=False):
    offset=seed+600 if dev else seed
    if dev:
        # Fixed, disjoint TRAIN-origin validation: 120 cases total.
        return C.replay_worlds(offset,30,7109)+X.other_worlds(offset,30)+X.transfer_worlds(offset,30)+boundary_worlds(offset,30)
    return C.replay_worlds(offset,240,1701)+X.other_worlds(offset,240)+X.transfer_worlds(offset,120)+boundary_worlds(offset,120)

def get_numeric(seed):
    ck=torch.load(ROOT/'checkpoints'/f'numeric_reconstructed_{seed}.pt',weights_only=True,map_location='cpu')
    n=NumericConfidence();n.load_state_dict(ck['model']);n.eval()
    for p in n.parameters():p.requires_grad_(False)
    return n,float(ck['lambda_train_only'])

def cache(model,net,lam,worlds):
    result=[];h=hashlib.sha256();classes=Counter()
    for w in worlds:
        with torch.no_grad():
            (base,u,p,bits,pp),loc=model.data(w)
            numeric_penalty=lam*(bits@F.softplus(-net(numerical_features(u))))
            original=model.score_cached((base,u,p,bits,pp))-numeric_penalty
        y=C.mask(w,loc)
        if y is None:raise ValueError(f'gold mask not encoded {w.domain}')
        result.append(((base,u,p,bits,pp),numeric_penalty.detach(),int(y)))
        classes[int(y)]+=1
        h.update(repr((w.state.stocks,w.state.capacities,sorted(w.state.facts),[(x.law.mode,x.law.amount,x.priority) for x in w.proposals],y)).encode())
    return result,h.hexdigest(),dict(classes)

def run(seed):
    torch.set_num_threads(1);torch.manual_seed(seed*100+290);os.chdir(P)
    model=load_factor(ROOT/'checkpoints'/f'factorized_{seed}.pt',P/'checkpoints_v711'/f'checkpoint_{seed}.pt')
    numeric,lam=get_numeric(seed)
    train,htrain,classes=cache(model,numeric,lam,dataset(seed))
    dev,hdev,_=cache(model,numeric,lam,dataset(seed,dev=True))
    for param in model.base.parameters():assert not param.requires_grad
    trainable=[p for n,p in model.named_parameters() if p.requires_grad]
    original_base={k:v.detach().clone() for k,v in model.base.state_dict().items()}
    original_numeric={k:v.detach().clone() for k,v in numeric.state_dict().items()}
    rng=random.Random(seed*917+121)
    order=[]
    for epoch in range(6):
        ids=list(range(len(train)));rng.shuffle(ids);order.extend(ids)
    assert len(order)>=CFG['train']['steps']*CFG['train']['batch']
    optim=torch.optim.AdamW(trainable,lr=CFG['train']['lr'],weight_decay=CFG['train']['weight_decay'])
    best=float('inf');best_params=None;best_step=0;trace=[]
    start=time.monotonic()
    for step in range(CFG['train']['steps']):
        optim.zero_grad();acc=0
        for j in order[step*12:(step+1)*12]:
            info,penalty,y=train[j]
            logits=model.score_cached(info)-penalty
            loss=F.cross_entropy(logits[None],torch.tensor([y]))/12
            loss.backward();acc+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable,3.)
        optim.step()
        if step==0 or (step+1)%120==0:
            with torch.no_grad():
                dev_loss=sum(float(F.cross_entropy((model.score_cached(info)-pen)[None],torch.tensor([y]))) for info,pen,y in dev)/len(dev)
            trace.append([step+1,round(acc,6),round(dev_loss,6)])
            if dev_loss<best:
                best=dev_loss;best_step=step+1
                best_params={k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('base.')}
            print('LOCAL TRAIN',seed,'step',step+1,'loss',round(acc,5),'dev',round(dev_loss,5),'best',best_step,flush=True)
    current=model.state_dict()
    for k,v in best_params.items():current[k]=v
    model.load_state_dict(current)
    assert all(torch.equal(v,model.base.state_dict()[k]) for k,v in original_base.items())
    assert all(torch.equal(v,numeric.state_dict()[k]) for k,v in original_numeric.items())
    ck={'model':model.state_dict(),'seed':seed,'best_train_only_step':best_step,'train_sha':htrain,'dev_sha':hdev,
        'local_consistency_candidate':'independent fine-tuning, not original local_consistency','numeric_lambda':lam}
    dest=ROOT/'checkpoints'/f'local_reconstructed_{seed}.pt';torch.save(ck,dest)
    rec={'seed':seed,'train_n':len(train),'dev_n':len(dev),'train_sha':htrain,'dev_sha':hdev,
         'train_classes':classes,'trace':trace,'best_step':best_step,'dev_ce':best,'elapsed_s':round(time.monotonic()-start,2),
         'numeric_lambda':lam,'checkpoint_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
         'frozen_v711_verified':True,'frozen_numeric_verified':True}
    (ROOT/'results'/f'train_local_{seed}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n')
    print('LOCAL COMPLETE',seed,'best',best_step,'time',rec['elapsed_s'],flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
