"""Exact original NC3 historic gate side-by-side with frozen 3-NC3 ensemble.
Teacher/reference is used only in OFFLINE evaluation, never to construct scores.
"""
from pathlib import Path
import os,json,argparse,time,torch
import ensemble_dev as ens
N=ens.N
ROOT=Path(__file__).resolve().parents[1]
NC3=N.HERE
CFG=N.CFG
@torch.no_grad()
def run(seed):
    out={'seed':seed,'source':'original NC3 official protocol','groups':{}}
    start=time.monotonic()
    for ix,(name,sched,amin,amax,count) in enumerate(CFG['exam']['schedules']):
        recorded=json.loads((NC3/'results'/f'eval_{seed}_{name}.json').read_text())['cases']
        assert len(recorded)==count
        cases=[]
        for ep in range(count):
            ws=CFG['exam']['world_base']+seed*10000+ix*1000000+ep*71
            amount=amin+ep%(amax-amin+1)
            tpl=N.dense_template(ws,CFG['exam']['domain'],amount)
            state=tpl.state;first={'matched_NC3':None,'prob_mean':None};firstnum={x:0 for x in first}
            teacherchanged=0;teacheractions=0
            for tick in range(CFG['exam']['steps']):
                world=N.scheduled_world(tpl,state,tick,sched)
                ref=N.reference_transition(world)
                teacherchanged+=int(ref[0]!=state)
                teacheractions+=len(N.reference_joint(world))
                if any(v is None for v in first.values()):
                    scores,loc=ens.candidates(world,seed)
                    for arm in first:
                        if first[arm] is not None:continue
                        z=int(scores[arm].argmax());selected=tuple(q for j,q in enumerate(loc) if z&(1<<j))
                        after,accepted,diag=N.write_joint(world,selected)
                        if (after,accepted)!=ref or diag['opposed_relations']:
                            first[arm]=tick+1;firstnum[arm]=int(diag['invalid_numeric'])
                state=ref[0]
            orig=recorded[ep]
            assert orig['world_seed']==ws and orig['amount']==amount
            expected=orig['results']['NC3']
            if first['matched_NC3']!=expected['first_error'] or firstnum['matched_NC3']!=expected['invalid_numeric_first']:
                raise AssertionError(('historic mismatch',seed,name,ep,first['matched_NC3'],expected))
            cases.append({'seed':seed,'world_seed':ws,'amount':amount,'first_errors':first,'invalid_numeric_first':firstnum,
                          'teacher_changed_ticks':teacherchanged,'teacher_actions':teacheractions})
        summary={arm:{'H90':sum(x['first_errors'][arm] is None for x in cases),
                      'numeric':sum(x['invalid_numeric_first'][arm] for x in cases)} for arm in first}
        print('HIST',seed,name,summary,'t',round(time.monotonic()-start,1),flush=True)
        out['groups'][name]={'summary':summary,'cases':cases}
    (ROOT/'results'/f'historical_gate_{seed}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);a=p.parse_args();run(a.seed)
