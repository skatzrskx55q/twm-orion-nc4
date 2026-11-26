"""NC3: select existing numeric penalty multiplier using TRAIN-origin dev only. Oracle OFFLINE ONLY."""
import os,sys,json,math,hashlib
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
NC2=HERE.parent/'TWM_AGENTIC_NC2_SCALE_EXPERIMENT_2026-10-30'
WORK=HERE.parent/'agentic_nc1_analysis'
PARENT=WORK/'TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29'
NC1=WORK/'TWM_AGENTIC_NUMERIC_STABILITY_2026-10-30'
P=PARENT/'project'
sys.path[:0]=list(map(str,[HERE,NC2,NC1,PARENT,P]))
import eval_scale as S
from numeric_model import numerical_features
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v76.world import single_cases
from twm_v75.world import enumerate_bindings
from twm_v77.world import reference_transition,reference_joint,write_joint
CFG=json.loads((HERE/'PROTOCOL_FROZEN_BEFORE_DEV.json').read_text())

def cases(seed,kind,n):
    ds=CFG['dev']; amounts=ds['amounts_low' if kind=='low' else 'amounts_high']; schedule=ds['training_schedules']
    arr=[]; epi=0
    while len(arr)<n:
        amt=amounts[(epi+seed)%len(amounts)]
        wseed=ds['source_base']+seed*100000+epi*1423+(0 if kind=='low' else 5000000)
        tpl=dense_template(wseed,'nc3_train_origin_validation',amt)
        state=tpl.state
        for tick in range(ds['ticks_per_template']):
            w=scheduled_world(tpl,state,tick,schedule[(epi+seed)%len(schedule)])
            arr.append(w)
            state=reference_transition(w)[0]   # OFFLINE dev only
            if len(arr)>=n:break
        epi+=1
    return arr

def boundaries(seed,src,n):
    out=[]
    for i in range(n):
        w=src[(i*7+seed)%len(src)]
        c=single_cases(w)
        j=(i*3)%len(c)
        opts=list(enumerate_bindings(c[j]))
        if not opts:
            out.append(w);continue
        u,v,_=opts[0]; ix={e:k for k,e in enumerate(w.state.entities)}
        a,b=ix[u],ix[v]; amount=c[j].law.amount; capacity=w.state.capacities
        stocks=list(w.state.stocks)
        mode=i%4
        if mode==0:stocks[a]=max(0,min(capacity[a],amount-1))
        elif mode==1:stocks[a]=max(0,min(capacity[a],amount))
        elif mode==2:stocks[b]=max(0,min(capacity[b],capacity[b]-amount))
        else:stocks[b]=max(0,min(capacity[b],capacity[b]-amount+1))
        out.append(replace(w,state=replace(w.state,stocks=tuple(stocks))))
    return out

def scan(seed):
    torch.set_num_threads(1);os.chdir(P)
    models=S.load_models(seed)
    low=cases(seed,'low',CFG['dev']['low_per_seed']);high=cases(seed,'high',CFG['dev']['high_per_seed'])
    boundary=boundaries(seed,low+high,CFG['dev']['boundary_per_seed'])
    samples={'low':low,'high':high,'boundary':boundary}
    lamb_base=models['NC2'].lam
    mult=CFG['candidates']['numeric_multiplier_vs_NC2']
    names=['NC1']+[f'NC2_x{m:g}' for m in mult]
    accum={name:{kind:{'n':0,'ce_sum':0.,'numeric_invalid':0,'errors':0} for kind in samples} for name in names}
    dataset_hash=hashlib.sha256()
    with torch.no_grad():
      for kind,worlds in samples.items():
       for world in worlds:
        data,loc=models['NC2'].local.data(world)
        base,u,p,bits,pp=data
        penalty=bits@F.softplus(-models['NC2'].numeric(numerical_features(u)))
        a=models['NC1'].local.score_cached(data)
        b=models['NC2'].local.score_cached(data)
        gold=set(reference_joint(world))
        index={v:i for i,v in enumerate(loc)}
        if not gold.issubset(index):raise ValueError('gold missing')
        label=sum(1<<index[z] for z in gold)
        dataset_hash.update(repr((kind,world.state.stocks,world.state.capacities,tuple(sorted(world.state.facts)),[(x.law.mode,x.law.amount,x.priority) for x in world.proposals],label)).encode())
        for name in names:
            score=(a-models['NC1'].lam*penalty) if name=='NC1' else (b-lamb_base*float(name.split('x')[1])*penalty)
            ix=int(score.argmax())
            chosen=tuple(loc[j] for j in range(len(loc)) if ix & (1<<j))
            _,_,diag=write_joint(world,chosen)
            z=accum[name][kind];z['n']+=1
            z['ce_sum']+=float(F.cross_entropy(score[None],torch.tensor([label])))
            z['numeric_invalid']+=int(bool(diag['invalid_numeric']))
            z['errors']+=int(ix!=label)
    for arm in accum:
        for kind in samples:
            z=accum[arm][kind];z['ce']=z['ce_sum']/z['n'];del z['ce_sum']
    nc1=accum['NC1'];ref=accum['NC2_x1']
    ref_invalid=sum(ref[k]['numeric_invalid'] for k in samples)
    nc1_invalid=sum(nc1[k]['numeric_invalid'] for k in samples)
    eligible=[]
    for x in mult:
        name=f'NC2_x{x:g}';a=accum[name]
        inv=sum(a[k]['numeric_invalid'] for k in samples)
        passes=(inv<=nc1_invalid and a['low']['ce']<=1.1*ref['low']['ce']+1e-12 and a['high']['ce']<=1.1*ref['high']['ce']+1e-12)
        if passes:
            eligible.append((0.5*(a['low']['ce']+a['high']['ce']),abs(x-1),x,name))
    eligible.sort()
    if eligible:
        _,_,x,chosen=eligible[0]
        selected={'arm':'NC2','lambda':lamb_base*x,'multiplier':x,'dev_arm':chosen,'fallback':False}
    else:
        selected={'arm':'NC1','lambda':models['NC1'].lam,'multiplier':None,'dev_arm':'NC1','fallback':True}
    output={'seed':seed,'source_hash':dataset_hash.hexdigest(),'nc1_dev_invalid':nc1_invalid,'nc2_dev_invalid':ref_invalid,'table':accum,'selected':selected,'eligible':eligible,'reference_numeric_lambda':lamb_base}
    out=HERE/'results'/f'select_{seed}.json';out.write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n')
    print('NC3_DEV',seed,'nc1_invalid',nc1_invalid,'nc2_invalid',ref_invalid,'selected',selected,'highCE NC1/NC2',round(nc1['high']['ce'],4),round(ref['high']['ce'],4),flush=True)
    return output

if __name__=='__main__':
    for seed in CFG['seeds'] if len(sys.argv)==1 else [int(sys.argv[1])]:scan(seed)
