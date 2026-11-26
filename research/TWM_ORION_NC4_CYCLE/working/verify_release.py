"""Minimal independent reproduction of frozen NC4 results from clean extraction.
Loads exact original NC3 source + checkpoint weights, verifies protocols and
some heldout episodes from first principles. Full evaluations remain runnable.
"""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name in ('PROTOCOL','PROTOCOL_V2','PROTOCOL_ENSEMBLE','PROTOCOL_INFORMATIVE_STRESS'):
    assert sha(ROOT/f'{name}.json')==(ROOT/f'{name}_SHA256.txt').read_text().strip(),name
sys.path.insert(0,str(ROOT/'working'))
import ensemble_dev as ens
N=ens.N
assert len(ens.MODELS)==3
# Check scores from all frozen original NC3 networks agree on candidate identity.
for seed in (811,812,814):
    path=ROOT/'results'/f'ensemble_exam_{seed}.json'
    rec=json.loads(path.read_text())
    cfg=json.loads((ROOT/'PROTOCOL.json').read_text())['splits']['exam']
    for i in (0,1,7):
        recorded=rec['rows'][i]
        ws=cfg['base']+seed*13021+i*673
        assert recorded['ws']==ws
        amt=cfg['amounts'][(i+seed)%len(cfg['amounts'])]
        sched=cfg['schedules'][(i+seed)%len(cfg['schedules'])]
        tpl=N.dense_template(ws,'nc4_exam',amt)
        state=tpl.state;first={'matched_NC3':None,'prob_mean':None};numeric={k:0 for k in first}
        for tick in range(90):
            w=N.scheduled_world(tpl,state,tick,sched)
            ref=N.reference_transition(w)
            if any(q is None for q in first.values()):
                scores,loc=ens.candidates(w,seed)
                for arm in first:
                    if first[arm] is not None:continue
                    z=int(scores[arm].argmax());sel=tuple(loc[j] for j in range(len(loc)) if z&(1<<j))
                    nxt,accept,diag=N.write_joint(w,sel)
                    if (nxt,accept)!=ref or diag['opposed_relations']:
                        first[arm]=tick+1;numeric[arm]=int(diag['invalid_numeric'])
            state=ref[0]
        for arm in first:
            assert first[arm]==recorded['first'][arm],(seed,i,arm,first[arm],recorded['first'][arm])
            assert numeric[arm]==recorded['first_numeric'][arm]
    print('CLEAN REPLAY',seed,'3 new-EXAM H90 matched',flush=True)

p=json.loads((ROOT/'results'/'PROMOTION_DECISION.json').read_text())
assert p['gate_passed'] and p['decision']=='ACCEPT_NC4_STRUCTURED_RELIABILITY_BASELINE'
for item in ('new_exam','historical','informative_stress'):
    assert item in p
print('VERIFICATION PASS',flush=True)
