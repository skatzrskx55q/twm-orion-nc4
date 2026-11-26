"""Verify immutable checkpoints, the saved 2x252 reports, frozen inference, and raw-score pairing."""
import os,sys,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;P=R/'project'
sys.path[:0]=[str(R),str(P)]
import torch
from exam_candidate import load_arms,tripwire,shared_predictions,SEEDS,SCHEDULES,ARMS
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    torch.set_num_threads(1);os.chdir(P)
    cfg=json.loads((R/'REPLICATION_PRECOMMIT.json').read_text())
    for rel,expect in cfg['frozen_files_sha256'].items():
        got=sha(R/rel)
        assert got==expect,(rel,expect,got)
    print('FROZEN_ARTIFACT_HASHES_OK',len(cfg['frozen_files_sha256']))
    for seed in SEEDS:
        models=load_arms(seed)
        assert tripwire(models)
        for i in range(4):
            t=dense_template(299910000+seed*17+i,'source_free_smoke',1+i%3)
            w=scheduled_world(t,t.state,i,['standard','phase','crossmix','scrambled'][i])
            fast=shared_predictions(models,w)
            slow={a:models[a].selection(w) for a in ARMS}
            assert fast==slow,(seed,i)
        ck=torch.load(R/'checkpoints'/f'local_reconstructed_{seed}.pt',weights_only=True,map_location='cpu')
        b=torch.load(R/'checkpoints'/f'factorized_{seed}.pt',weights_only=True,map_location='cpu')
        for k in ck['model']:
            if k.startswith('base.'):
                assert torch.equal(ck['model'][k],b['model'][k]), (seed,k)
    print('FROZEN_PARENT_ORACLE_TRIPWIRE_SHARED_FEATURES_OK_3_SEEDS')
    for kind in ('fresh','replication'):
        summary=json.loads((R/'results'/f'{kind}_summary.json').read_text())
        for sch in SCHEDULES:
            rows=[]
            for seed in SEEDS:
                cases=json.loads((R/'results'/f'{kind}_{seed}_{sch}.json').read_text())['cases']
                assert len(cases)==(30 if sch in ('standard','scrambled_ood') else 12)
                rows.extend(cases)
            for arm in ARMS:
                src=summary[sch][arm]
                assert src['n']==len(rows)
                assert src['complete_90']==sum(x['results'][arm]['complete_90'] for x in rows)
                assert src['invalid_numeric_first']==sum(x['results'][arm]['invalid_numeric_first'] for x in rows)
                for h in (1,4,8,16,32,90):
                    assert src['horizons'][str(h)]==sum(x['results'][arm]['horizons'][str(h)] for x in rows)
        print('RAW_RECOUNT_OK',kind, sum((30 if sch in ('standard','scrambled_ood') else 12)*len(SEEDS) for sch in SCHEDULES),'paired episodes')
    history=R/'history'/'TWM_v7.12_RESEARCH_HISTORY_DEDUP_ALL_AVAILABLE_2026-10-29.zip'
    if history.exists():
        assert sha(history)==json.loads((R/'HISTORY_ARCHIVE_HASH.json').read_text())['sha256']
        print('HISTORICAL_ARCHIVE_SHA256_OK')
    print('VERIFY_RELEASE_PASS')

if __name__=='__main__':main()
