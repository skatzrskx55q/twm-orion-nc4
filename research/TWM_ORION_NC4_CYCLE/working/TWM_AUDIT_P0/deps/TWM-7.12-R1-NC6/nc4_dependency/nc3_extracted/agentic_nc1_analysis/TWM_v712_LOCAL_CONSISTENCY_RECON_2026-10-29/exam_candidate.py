"""Independent paired first-error evaluation; reference is ONLY in external evaluator.
The resulting logits are from neural selection; no ground-truth correction/filters.
"""
import sys,os,json,time,hashlib,statistics,random
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent;P=ROOT/'project'
sys.path[:0]=[str(ROOT),str(P)]
from twm_v711.model import load as load_v711
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_transition,reference_joint,write_joint
from factor_model import load_factor
from numeric_model import load_reconstruction
from local_candidate import load_local_candidate
CFG=json.loads((ROOT/'PROTOCOL_PRETRAIN.json').read_text())
SEEDS=CFG['seeds'];HORIZONS=[1,4,8,16,32,90]
ARMS=['v711','factorized','v712_R1','local_retrained']
SCHEDULES=['standard','scrambled_ood','blockmix','alternate']

def load_arms(seed):
    orig=P/'checkpoints_v711'/f'checkpoint_{seed}.pt'
    return {'v711':load_v711(str(orig)),
            'factorized':load_factor(ROOT/'checkpoints'/f'factorized_{seed}.pt',orig),
            'v712_R1':load_reconstruction(seed,ROOT),
            'local_retrained':load_local_candidate(seed,ROOT)}

def tripwire(models):
    # `numeric_legal` and reference can exist in the evaluation program, but
    # they must be unavailable to selection().
    import twm_v77.world as w77
    import twm_v76.world as w76
    keys=('reference_joint','reference_transition','numeric_legal')
    originals=[]
    def fail(*args,**kwargs):raise AssertionError('FORBIDDEN oracle called in neural inference')
    try:
        for mod in (w77,w76):
            for key in keys:
                if hasattr(mod,key):
                    originals.append((mod,key,getattr(mod,key)))
                    setattr(mod,key,fail)
        t=scheduled_world(dense_template(661882901,'tripwire',2), dense_template(661882901,'tripwire',2).state, 0, 'standard')
        for name,m in models.items():
            ans=m.selection(t)
            assert isinstance(ans,tuple),(name,type(ans))
    finally:
        for mod,key,fn in originals:setattr(mod,key,fn)
    return True

def shared_predictions(models,world):
    """Mathematically identical selection, with a single frozen parent feature pass.
    This is a computation-only optimization, not an architectural modification.
    """
    with torch.no_grad():
        data,locations=models['factorized'].data(world)
        vals={'v711':data[0],
              'factorized':models['factorized'].score_cached(data),
              'v712_R1':models['v712_R1'].score_from_data(data),
              'local_retrained':models['local_retrained'].score_from_data(data)}
        return {name:tuple(locations[j] for j in range(len(locations)) if int(sc.argmax()) & (1<<j))
                for name,sc in vals.items()}

def evaluate_one(models,world_seed,schedule,amount):
    templ=dense_template(world_seed,'fresh_local_heldout',amount)
    state=templ.state;alive=set(ARMS)
    records={a:{'first_error':None,'invalid_numeric_first':0,'error_type':None} for a in ARMS}
    for tick in range(90):
        if not alive:break
        world=scheduled_world(templ,state,tick,schedule)
        truth=reference_transition(world);gold=set(reference_joint(world))
        predictions=shared_predictions(models,world)
        for arm in tuple(alive):
            chosen=predictions[arm]
            predicted,allowed,diag=write_joint(world,chosen)
            if (predicted,allowed)!=truth or diag['opposed_relations']:
                missed=gold-set(chosen);extra=set(chosen)-gold
                records[arm].update(first_error=tick+1,
                  invalid_numeric_first=int(diag['invalid_numeric']),
                  error_type='both' if missed and extra else 'miss' if missed else 'extra' if extra else 'state_only')
                alive.remove(arm)
        state=truth[0]
    for arm in ARMS:
        rec=records[arm];step=rec['first_error']
        rec['complete_90']=int(step is None)
        rec['prefix']=90 if step is None else step-1
        rec['horizons']={str(h):int(step is None or step>h) for h in HORIZONS}
    return records

def run(kind='fresh'):
    torch.set_num_threads(1);os.chdir(P)
    split=CFG['fresh_heldout_exam' if kind=='fresh' else 'replication_exam' if kind=='replication' else 'open_diagnostic_exam']
    base=int(split['base']);totals={}
    for seed in SEEDS:
        models=load_arms(seed);assert tripwire(models)
        totals[str(seed)]={}
        for si,sch in enumerate(SCHEDULES):
            n=split['schedules'][sch]
            out=ROOT/'results'/f'{kind}_{seed}_{sch}.json'
            if out.exists():
                existing=json.loads(out.read_text());cases=existing['cases']
            else:cases=[]
            t0=time.monotonic()
            for ep in range(len(cases),n):
                world_seed=base+seed*10000+si*1000000+ep*71
                result=evaluate_one(models,world_seed,sch,1+ep%3)
                cases.append({'world_seed':world_seed,'results':result})
                # Periodically flush so interrupted evaluation can be resumed.
                if ep%5==4 or ep==n-1:out.write_text(json.dumps({'seed':seed,'schedule':sch,'cases':cases},ensure_ascii=False,indent=2)+'\n')
            totals[str(seed)][sch]={a:sum(x['results'][a]['complete_90'] for x in cases) for a in ARMS}
            print('EXAM',kind,seed,sch,n,totals[str(seed)][sch],'seconds',round(time.monotonic()-t0,1),flush=True)
    report={sch:{a:{'n':0,'complete_90':0,'horizons':{str(h):0 for h in HORIZONS},'invalid_numeric_first':0,'prefixes':[], 'seed_results':{}} for a in ARMS} for sch in SCHEDULES}
    for seed in SEEDS:
        for sch in SCHEDULES:
            cases=json.loads((ROOT/'results'/f'{kind}_{seed}_{sch}.json').read_text())['cases']
            for a in ARMS:
                r=report[sch][a];r['n']+=len(cases)
                r['seed_results'][str(seed)]=sum(x['results'][a]['complete_90'] for x in cases)
                for x in cases:
                    rec=x['results'][a]
                    r['complete_90']+=rec['complete_90']
                    r['invalid_numeric_first']+=rec['invalid_numeric_first']
                    r['prefixes'].append(rec['prefix'])
                    for h in HORIZONS:r['horizons'][str(h)]+=rec['horizons'][str(h)]
    for sch,arms in report.items():
        for a,r in arms.items():
            r['mean_prefix']=round(statistics.mean(r.pop('prefixes')),3)
    (ROOT/'results'/f'{kind}_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('SUMMARY',kind,{sch:{a:(x['complete_90'],x['n'],x['invalid_numeric_first']) for a,x in d.items()} for sch,d in report.items()},flush=True)
    return report
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'fresh')
