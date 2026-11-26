"""TRAIN-only NC2: mixed-scale fine-tuning of EXISTING local unary/pair; frozen NC1 numeric/base.
No oracle at inference. Reference_joint only supplies OFFLINE train/dev labels.
"""
import os,sys,json,random,hashlib,time,copy
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
WORK=HERE.parent/'agentic_nc1_analysis'
PARENT=WORK/'TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29'
NC1=WORK/'TWM_AGENTIC_NUMERIC_STABILITY_2026-10-30'
P=PARENT/'project'
sys.path[:0]=[str(HERE),str(NC1),str(PARENT),str(P)]
from calibrated_candidate import load_calibrated
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v76.world import single_cases
from twm_v75.world import enumerate_bindings
from twm_v77.world import reference_transition, reference_joint
from numeric_model import numerical_features
CONFIG=json.loads((HERE/'PROTOCOL_FROZEN_BEFORE_TRAIN.json').read_text())

SCHEDULES=CONFIG['train']['allowed_train_schedules']

def generated(seed,count,dev,kind):
    base=CONFIG['train']['validation_source_base' if dev else 'train_source_base']
    amount_choices=CONFIG['train']['low_amounts' if kind=='low' else 'high_amounts']
    result=[];episode=0
    while len(result)<count:
        amount=amount_choices[(episode+seed)%len(amount_choices)]
        worldseed=base+seed*100000+episode*1423 + (0 if kind=='low' else 5000000)
        template=dense_template(worldseed,'nc2_dev' if dev else 'nc2_train',amount)
        state=template.state
        schedule=SCHEDULES[(episode+seed)%len(SCHEDULES)]
        for tick in range(12):
            w=scheduled_world(template,state,tick,schedule)
            result.append(w)
            state=reference_transition(w)[0]  # TRAIN/DEV ONLY
            if len(result)>=count:break
        episode+=1
    return result

def boundaries(seed,source,count):
    out=[]; n=len(source)
    for i in range(count):
        w=source[(i*7+seed)%n]
        cases=single_cases(w)
        j=(i*3)%len(cases)
        bindings=list(enumerate_bindings(cases[j]))
        if not bindings:
            out.append(w);continue
        u,v,_=bindings[0]
        ix={e:k for k,e in enumerate(w.state.entities)}
        src,dst=ix[u],ix[v]
        amt=cases[j].law.amount;mode=i%4
        values=list(w.state.stocks);caps=w.state.capacities
        if mode==0:values[src]=max(0,amt-1)              # forbidden source
        elif mode==1:values[src]=min(caps[src],amt)      # exactly allowed source
        elif mode==2:values[dst]=max(0,caps[dst]-amt)    # exactly allowed capacity
        else:values[dst]=min(caps[dst],max(0,caps[dst]-amt+1)) # overflow by 1
        out.append(replace(w,state=replace(w.state,stocks=tuple(values))))
    return out

def build_dataset(seed,dev=False):
    part=80 if dev else 300
    low=generated(seed,part,dev,'low')
    high=generated(seed,part,dev,'high')
    if dev:return {'low':low,'high':high}
    bound=boundaries(seed,low+high,CONFIG['train']['worlds_per_seed']['boundary'])
    return {'low':low,'high':high,'boundary':bound}

def cache(model,worlds):
    arr=[];h=hashlib.sha256();hist={}
    for w in worlds:
        with torch.no_grad():
            data,loc=model.local.data(w)
            penalty=(data[3]@F.softplus(-model.numeric(numerical_features(data[1])))).detach()
        teacher=set(reference_joint(w))  # OFFLINE LABEL ONLY
        indices={locx:j for j,locx in enumerate(loc)}
        if not teacher.issubset(indices):raise RuntimeError('not represented teacher')
        label=sum(1<<indices[z] for z in teacher)
        arr.append((data,penalty,label));hist[label]=hist.get(label,0)+1
        h.update(repr((w.state.stocks,w.state.capacities,tuple(sorted(w.state.facts)),tuple((x.identity,x.law.amount,x.priority,x.law.mode) for x in w.proposals),label)).encode())
    return arr,h.hexdigest(),hist

def dev_ce(model,data,lam):
    with torch.no_grad():
        return sum(float(F.cross_entropy((model.local.score_cached(d)-lam*pen)[None],torch.tensor([y]))) for d,pen,y in data)/len(data)

def run(seed):
    os.chdir(P);torch.set_num_threads(1);torch.manual_seed(seed*111+202630)
    model=load_calibrated(seed)
    for p in model.local.unary.parameters():p.requires_grad_(True)
    for p in model.local.pair.parameters():p.requires_grad_(True)
    model.local.train()
    assert all(not p.requires_grad for p in model.local.base.parameters())
    assert all(not p.requires_grad for p in model.numeric.parameters())
    frozen_base={k:v.clone() for k,v in model.local.base.state_dict().items()}
    frozen_numeric={k:v.clone() for k,v in model.numeric.state_dict().items()}
    training=build_dataset(seed)
    validation=build_dataset(seed,dev=True)
    dtrain,thash,hist=cache(model,training['low']+training['high']+training['boundary'])
    dev_low,hashlow,_=cache(model,validation['low'])
    dev_high,hashhigh,_=cache(model,validation['high'])
    lam=model.lam
    original_low=dev_ce(model,dev_low,lam)
    original_high=dev_ce(model,dev_high,lam)
    original_state={k:v.clone() for k,v in model.local.state_dict().items()}
    bounds=1.10*original_low
    options=[]
    def checkpoint(step):
        low=dev_ce(model,dev_low,lam);high=dev_ce(model,dev_high,lam)
        allowed=low<=bounds+1e-10
        options.append({'step':step,'dev_low':low,'dev_high':high,'balanced_dev':(low+high)/2,'passes_low_gate':allowed})
        print('DEV',seed,step,round(low,5),round(high,5),'pass',allowed,flush=True)
    checkpoint(0)
    rng=random.Random(seed*7181+63)
    order=[]
    for _ in range(4):
        chunk=list(range(len(dtrain)));rng.shuffle(chunk);order+=chunk
    optim=torch.optim.AdamW([p for p in model.local.parameters() if p.requires_grad],lr=CONFIG['train']['lr'],weight_decay=CONFIG['train']['weight_decay'])
    best_state=copy.deepcopy(model.local.state_dict());best_step=0;best_score=(original_low+original_high)/2
    st=time.monotonic()
    for step in range(1,CONFIG['train']['steps']+1):
        optim.zero_grad()
        for j in order[(step-1)*12:step*12]:
            d,pen,y=dtrain[j]
            logits=model.local.score_cached(d)-lam*pen
            loss=F.cross_entropy(logits[None],torch.tensor([y]))/12
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.local.parameters() if p.requires_grad],CONFIG['train']['clip_grad'])
        optim.step()
        if step in CONFIG['train']['checkpoint_steps']:
            checkpoint(step)
            z=options[-1]
            if z['passes_low_gate'] and z['balanced_dev']<best_score:
                best_score=z['balanced_dev'];best_step=step;best_state=copy.deepcopy(model.local.state_dict())
    model.local.load_state_dict(best_state)
    assert all(torch.equal(v,model.local.base.state_dict()[k]) for k,v in frozen_base.items())
    assert all(torch.equal(v,model.numeric.state_dict()[k]) for k,v in frozen_numeric.items())
    out=HERE/'checkpoints';out.mkdir(exist_ok=True)
    ck=out/f'nc2_local_{seed}.pt'
    torch.save({'model':model.local.state_dict(),'seed':seed,'selected_step':best_step,'numeric_lambda_frozen':lam,'status':'NC2 experimental, NOT baseline',
                'train_sha256':thash,'dev_low_sha256':hashlow,'dev_high_sha256':hashhigh},ck)
    log={'seed':seed,'original_dev':{'low':original_low,'high':original_high},'all_options':options,'best_step':best_step,'training_counts':{k:len(v) for k,v in training.items()},'dev_counts':{k:len(v) for k,v in validation.items()},'train_histogram':hist,
         'hashes':{'train':thash,'dev_low':hashlow,'dev_high':hashhigh,'checkpoint':hashlib.sha256(ck.read_bytes()).hexdigest()},'elapsed_seconds':round(time.monotonic()-st,2)}
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results'/f'train_{seed}.json').write_text(json.dumps(log,ensure_ascii=False,indent=2)+'\n')
    print('TRAIN_COMPLETED',seed,'best',best_step,'elapsed',log['elapsed_seconds'],flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
