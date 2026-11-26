"""Pre-registered informative high-amplitude and typed-law structural closed-loop H90.
No teacher in inference. Intervention rebalances initial stocks to make high amount
possible rather than vacuously zero-action. FROZEN before evaluating this suite.
"""
import json,os,torch,random,sys,hashlib,time
from pathlib import Path
from dataclasses import replace
import ensemble_dev as e
from structured_cycle_v2 import transform
ROOT=Path(__file__).resolve().parents[1]
PROTO=ROOT/'PROTOCOL_INFORMATIVE_STRESS.json'
P=json.loads(PROTO.read_text());PH=hashlib.sha256(PROTO.read_bytes()).hexdigest()
N=e.N

def informative_template(seed,domain,amount,profile):
    tpl=N.dense_template(seed,domain,amount)
    if profile!='original':tpl=transform(tpl,seed,profile)
    # Equal role-agnostic capacities; alternating high and low stocks make
    # both resource conflict and actual transfer possible even for amounts 9-12.
    s=tpl.state
    cap=tuple(max(v, amount+5) for v in s.capacities)
    stocks=tuple((min(cap[j],amount+2) if j%2==0 else 1) for j in range(len(s.entities)))
    return replace(tpl,state=replace(s,stocks=stocks,capacities=cap))

@torch.no_grad()
def run(seed,suite):
    cfg=P['suites'][suite];rows=[];start=time.monotonic()
    for ep in range(cfg['episodes']):
        ws=cfg['base']+seed*13021+ep*673
        amount=cfg['amounts'][(seed+ep)%len(cfg['amounts'])]
        schedule=cfg['schedules'][(seed+ep)%len(cfg['schedules'])]
        profile=cfg['profiles'][(seed+ep)%len(cfg['profiles'])]
        tpl=informative_template(ws,'nc4_stress_'+suite,amount,profile)
        state=tpl.state
        first={'matched_NC3':None,'prob_mean':None};num={x:0 for x in first}
        changed_ticks=0;actions=0
        for tick in range(90):
            world=N.scheduled_world(tpl,state,tick,schedule)
            ref=N.reference_transition(world)
            changed_ticks+=int(ref[0]!=state);actions+=len(N.reference_joint(world))
            if any(v is None for v in first.values()):
                sc,loc=e.candidates(world,seed)
                for arm in first:
                    if first[arm] is not None:continue
                    mask=int(sc[arm].argmax());sel=tuple(loc[j] for j in range(len(loc)) if mask&(1<<j))
                    next_state,allowed,diag=N.write_joint(world,sel)
                    if (next_state,allowed)!=ref or diag['opposed_relations']:
                        first[arm]=tick+1;num[arm]=int(diag['invalid_numeric'])
            state=ref[0]
        rows.append({'world_seed':ws,'amount':amount,'schedule':schedule,'profile':profile,'teacher_actions':actions,
            'teacher_changed_ticks':changed_ticks,'results':{arm:{'H90':int(first[arm] is None),
                'first_error':first[arm],'numeric_first':num[arm],
                'prefix':90 if first[arm] is None else first[arm]-1} for arm in first}})
        if ep%8==7:print('INFO',seed,suite,ep+1,flush=True)
    out={'seed':seed,'suite':suite,'protocol_sha256':PH,'cases':rows}
    (ROOT/'results'/f'informative_{suite}_{seed}.json').write_text(json.dumps(out,indent=2))
    print('INFORMATIVE',seed,suite,'H90',{arm:sum(r['results'][arm]['H90'] for r in rows) for arm in first},
          'numeric',{arm:sum(r['results'][arm]['numeric_first'] for r in rows) for arm in first},
          'mean_teacher_changed',sum(r['teacher_changed_ticks'] for r in rows)/len(rows),
          'mean_teacher_actions',sum(r['teacher_actions'] for r in rows)/len(rows),'duration',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--suite',required=True);a=p.parse_args();run(a.seed,a.suite)
