"""NC2 release checks: manifests, locked baseline, source integrity, all stored cases, and independent spot reruns."""
import os,sys,json,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
WORK=HERE.parent/'agentic_nc1_analysis'
PARENT=WORK/'TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29'
NC1=WORK/'TWM_AGENTIC_NUMERIC_STABILITY_2026-10-30'
P=PARENT/'project'
sys.path[:0]=[str(HERE),str(NC1),str(PARENT),str(P)]
import torch
import eval_scale as E
import active_extrap_diagnostic as D

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def main():
    os.chdir(P);torch.set_num_threads(1)
    checks=0
    sha_manifest=json.loads((HERE/'RELEASE_HASHES.json').read_text())
    for f,v in sha_manifest.items():
        path=HERE/f
        assert sha(path)==v,(f,'integrity mismatch')
        checks+=1
    nc1_pro=json.loads((NC1/'FROZEN_PROTOCOL.json').read_text())
    for name,h in nc1_pro['source_checkpoints_sha256'].items():
        path=PARENT/'checkpoints'/name
        assert sha(path)==h,(name,'frozen NC1 source changed')
        checks+=1
    for seed in (811,812,814):
        saved=json.loads((HERE/'results'/f'train_{seed}.json').read_text())
        assert sha(HERE/'checkpoints'/f'nc2_local_{seed}.pt')==saved['hashes']['checkpoint'];checks+=1
        ck=torch.load(HERE/'checkpoints'/f'nc2_local_{seed}.pt',weights_only=True,map_location='cpu')
        parent=torch.load(PARENT/'checkpoints'/f'local_reconstructed_{seed}.pt',weights_only=True,map_location='cpu')
        assert all(torch.equal(ck['model'][k],parent['model'][k]) for k in parent['model'] if k.startswith('base.'))
        checks+=1
        if seed==811:
            assert ck['selected_step']==0
            assert all(torch.equal(ck['model'][k],parent['model'][k]) for k in parent['model'])
            checks+=1
    summary=json.loads((HERE/'results'/'SUMMARY.json').read_text())
    for si,(name,sch,a,b,n) in enumerate(E.SCHEDULES):
        for seed in (811,812,814):
            cases=json.loads((HERE/'results'/f'eval_{seed}_{name}.json').read_text())['cases']
            assert len(cases)==n
            for ep,item in enumerate(cases):
                assert item['amount']==a+ep%(b-a+1)
                assert item['world_seed']==381000000+seed*10000+si*1000000+ep*71
                assert sum(item['results'][arm]['complete_90'] for arm in ('NC1','NC2')) in (0,1,2)
                checks+=1
        for arm in E.ARMS:
            r=summary[name][arm]
            cases=[x for seed in (811,812,814) for x in json.loads((HERE/'results'/f'eval_{seed}_{name}.json').read_text())['cases']]
            assert r['h90']==sum(x['results'][arm]['complete_90'] for x in cases)
            assert r['invalid_numeric_first']==sum(x['results'][arm]['invalid_numeric_first'] for x in cases)
            checks+=2
    active=json.loads((HERE/'results'/'ACTIVE_EXTRAP_SUMMARY.json').read_text())
    for seed in (811,812,814):
        cases=json.loads((HERE/'results'/f'active_extrap_{seed}.json').read_text())['cases']
        assert len(cases)==12 and all(x['teacher_actions']>0 for x in cases)
        checks+=len(cases)
    for arm in E.ARMS:
        cases=[x for seed in (811,812,814) for x in json.loads((HERE/'results'/f'active_extrap_{seed}.json').read_text())['cases']]
        assert active[arm]['h90']==sum(x['results'][arm]['complete_90'] for x in cases);checks+=1
    # Reference never called inside model's actual selection, source NC1 tripwire.
    for seed in (811,812,814):
        models=E.load_models(seed)
        assert E.E.tripwire({a:models[a] for a in ('v712_R1','local_retrained','NC1','NC2')});checks+=1
    # Recompute one fixed episode of the NEW exam plus ACTIVE extrap (selected before result checking).
    for seed in (811,812,814):
        models=E.load_models(seed)
        name,sch,a,b,n=E.SCHEDULES[2];ep=0
        saved=json.loads((HERE/'results'/f'eval_{seed}_{name}.json').read_text())['cases'][ep]
        result=E.one(models,saved['world_seed'],sch,saved['amount'])
        assert result['results']==saved['results'] and result['teacher_edits_90']==saved['teacher_edits_90']
        checks+=1
        saved=json.loads((HERE/'results'/f'active_extrap_{seed}.json').read_text())['cases'][0]
        result=D.eval_one(models,seed,0)
        assert result==saved
        checks+=1
    print('PASS NC2 release',checks,'checks; baseline frozen; 6 episodes freshly computed')

if __name__=='__main__':main()
