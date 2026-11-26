"""Pre-registered paired NC3 evaluation. All reference computations outside model inference."""
import os,sys,json,time,statistics
from pathlib import Path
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
from twm_v77.world import reference_joint,reference_transition,write_joint
CFG=json.loads((HERE/'PROTOCOL_FROZEN_BEFORE_DEV.json').read_text())
ARMS=['NC1','NC2','NC3']

def load_models(seed):
    models=S.load_models(seed)
    calibration=json.loads((HERE/'results'/f'select_{seed}.json').read_text())['selected']
    return models,calibration

@torch.no_grad()
def predict(models,calibration,world):
    data,locations=models['factorized'].data(world)
    bits=data[3];unary=data[1]
    penalty=bits@F.softplus(-models['NC2'].numeric(numerical_features(unary)))
    one=models['NC1'].local.score_cached(data)-models['NC1'].lam*penalty
    two=models['NC2'].local.score_cached(data)-models['NC2'].lam*penalty
    three=(models[calibration['arm']].local.score_cached(data)-calibration['lambda']*penalty)
    return {arm:tuple(locations[j] for j in range(len(locations)) if (int(score.argmax())>>j)&1)
            for arm,score in zip(ARMS,[one,two,three])}

def episode(models,calibration,worldseed,schedule,amount):
    tpl=dense_template(worldseed,CFG['exam']['domain'],amount)
    state=tpl.state;alive=set(ARMS)
    out={arm:{'first_error':None,'invalid_numeric_first':0,'error_type':None} for arm in ARMS}
    actions=0;changed=0
    for tick in range(CFG['exam']['steps']):
        world=scheduled_world(tpl,state,tick,schedule)
        truth=reference_transition(world)
        gold=set(reference_joint(world))
        actions+=len(gold);changed+=int(world.state!=truth[0])
        if alive:
            guesses=predict(models,calibration,world)
            for arm in tuple(alive):
                chosen=guesses[arm]
                predicted,allowed,diag=write_joint(world,chosen)
                if (predicted,allowed)!=truth or diag['opposed_relations']:
                    miss=gold-set(chosen); extra=set(chosen)-gold
                    out[arm].update(first_error=tick+1,invalid_numeric_first=int(bool(diag['invalid_numeric'])),
                      error_type='both' if miss and extra else 'miss' if miss else 'extra' if extra else 'state_only')
                    alive.remove(arm)
        state=truth[0]
    for arm in ARMS:
        err=out[arm]['first_error'];out[arm]['complete_90']=int(err is None)
        out[arm]['prefix']=90 if err is None else err-1
    return {'results':out,'teacher_actions':actions,'teacher_changed':changed}

def run(seed):
    torch.set_num_threads(1);os.chdir(P)
    models,calib=load_models(seed)
    assert S.E.tripwire({k:models[k] for k in ('v712_R1','local_retrained')})
    t=time.monotonic()
    for si,(name,sched,amin,amax,total) in enumerate(CFG['exam']['schedules']):
        file=HERE/'results'/f'eval_{seed}_{name}.json'
        obj=json.loads(file.read_text()) if file.exists() else {'seed':seed,'schedule':name,'cases':[],'calibration':calib}
        cases=obj['cases']
        for j in range(len(cases),total):
            ws=CFG['exam']['world_base']+seed*10000+si*1000000+j*71
            amount=amin+j%(amax-amin+1)
            rec=episode(models,calib,ws,sched,amount)
            cases.append({'world_seed':ws,'amount':amount,**rec})
            if j%3==2 or j==total-1:
                file.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
        print('NC3_EVAL',seed,name,'H90',{a:sum(x['results'][a]['complete_90'] for x in cases) for a in ARMS},'invalid',{a:sum(x['results'][a]['invalid_numeric_first'] for x in cases) for a in ARMS},'time_s',round(time.monotonic()-t,1),flush=True)

def summary():
    report={}
    for name,sched,amin,amax,count in CFG['exam']['schedules']:
        rows=[]
        for seed in CFG['seeds']:
            file=HERE/'results'/f'eval_{seed}_{name}.json'
            cases=json.loads(file.read_text())['cases']
            assert len(cases)==count,(seed,name,len(cases))
            rows.extend((seed,r) for r in cases)
        x={'n':len(rows),'mean_teacher_actions':statistics.mean(r['teacher_actions'] for s,r in rows)}
        for arm in ARMS:
            x[arm]={
               'h90':sum(r['results'][arm]['complete_90'] for s,r in rows),
               'invalid_numeric_first':sum(r['results'][arm]['invalid_numeric_first'] for s,r in rows),
               'mean_prefix':round(statistics.mean(r['results'][arm]['prefix'] for s,r in rows),3),
               'by_seed':{str(seed):sum(r['results'][arm]['complete_90'] for s,r in rows if s==seed) for seed in CFG['seeds']},
               'error_types':{e:sum(r['results'][arm]['error_type']==e for s,r in rows) for e in ('miss','extra','both','state_only')}
            }
        report[name]=x
    high=report['ood_5_8'];small=report['ood_1_3'];std=report['standard_1_3']
    report['gate']={
      'high_nondecrease':high['NC3']['h90']>=high['NC2']['h90'],
      'low_drop_le2':small['NC3']['h90']>=small['NC2']['h90']-2,
      'std_drop_le1':std['NC3']['h90']>=std['NC2']['h90']-1,
      'numeric_le_nc1':small['NC3']['invalid_numeric_first']+high['NC3']['invalid_numeric_first']<=small['NC1']['invalid_numeric_first']+high['NC1']['invalid_numeric_first']}
    report['gate']['passed']=all(report['gate'].values())
    (HERE/'results'/'SUMMARY.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('NC3_FINAL', {k:{a:r[a]['h90'] for a in ARMS} for k,r in report.items() if k!='gate'},'GATE',report['gate'],flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':summary()
    else:
        for seed in CFG['seeds'] if len(sys.argv)==1 else [int(sys.argv[1])]:run(seed)
