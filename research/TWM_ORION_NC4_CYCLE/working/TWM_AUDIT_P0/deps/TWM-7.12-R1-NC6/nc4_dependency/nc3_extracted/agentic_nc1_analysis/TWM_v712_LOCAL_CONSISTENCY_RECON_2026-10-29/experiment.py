"""Original v7.11 architecture; equal-budget old replay vs diversified lawful structure.
No oracle, legality gate or posthoc correction in neural inference.
World gold only for OFFLINE precompute and subsequent external evaluation.
"""
import os,sys,json,hashlib,random,time,statistics,copy
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
P=ROOT/'project'
sys.path[:0]=[str(P),str(ROOT)]
from twm_v711.model import load
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_transition,reference_joint
import train_core as core
import exam_core as ev
CFG=json.loads((ROOT/'protocol.json').read_text())
SCHEDULES=('standard','scrambled_ood','blockmix','alternate')
ARMS=('baseline','replay_control','structural_replay')

def other_worlds(seed,n):
  worlds=[];episode=0
  while len(worlds)<n:
    schedule=('scrambled','crossmix','scrambled','crossmix','phase','standard')[episode%6]
    case_seed=88100000+seed*10000+episode*421
    template=dense_template(case_seed,domain='diversity_training',amount=1+episode%4)
    state=template.state
    for tick in range(36):
      w=scheduled_world(template,state,tick,schedule)
      worlds.append(w)
      state=reference_transition(w)[0]
      if len(worlds)==n:break
    episode+=1
  return worlds

def transfer_worlds(seed,n):
  # Resource counterfactual variation of each outgoing amount. All targets
  # obtained by external reference before any inference. No OOD schedule used.
  from dataclasses import replace
  from twm_v76.world import MultiCase
  rng=random.Random(seed*117+48011)
  arr=[];seen=set();tries=0
  while len(arr)<n and tries<100000:
    tries+=1
    stockA=rng.randint(1,9);d1=rng.randint(1,8);d2=rng.randint(1,8);inc=rng.randint(1,7)
    stockB=rng.randint(7,11)
    if stockB<inc or stockB+d1+d2-inc>16:continue
    if stockA+inc>16:continue
    v=(stockA,stockB,d1,d2,inc)
    if v in seen:continue
    seen.add(v)
    case_seed=89600000+seed*10000+tries*127
    t=dense_template(case_seed,domain='transfer_train',amount=1)
    state=replace(t.state,stocks=(stockA,stockB,8,4,7,4),capacities=(16,)*6)
    props=[]
    for slot,original_id in enumerate((1,0,6,2)):
      amt=(inc,d1,d2,1)[slot]
      law=replace(t.proposals[original_id].law,amount=amt)
      if slot==2:
        law=replace(law,effect_predicate=f'{t.domain}/second_outgoing_effect',relation_add=True)
      props.append(replace(t.proposals[original_id],law=law,priority=4-slot))
    arr.append(replace(t,state=state,proposals=tuple(props)))
  assert len(arr)==n
  return arr

def build_data(seed):
  replay=core.replay_worlds(seed,720,1701)
  diversified=other_worlds(seed,300)
  counterfactual=transfer_worlds(seed,180)
  # One shared 240-state prefix for paired comparisons, with equal 720 examples.
  return {'replay_control':replay,'structural_replay':replay[:240]+diversified+counterfactual}

def train_one(seed,arm,worlds):
  torch.manual_seed(seed*100+19)
  model=load(str(P/f'checkpoints_v711/checkpoint_{seed}.pt'));model.train()
  data,dhash,hist=core.cache(model,worlds)
  batch=12;epochs=CFG['train']['epochs'];rng=random.Random(seed*10007+17019)
  order=[]
  for epoch in range(epochs):
    perm=list(range(len(data)));rng.shuffle(perm);order.extend(perm)
  assert len(order)==CFG['train']['steps']*batch
  opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=CFG['train']['lr'],weight_decay=CFG['train']['wd'])
  losses=[];start=time.monotonic()
  for step in range(CFG['train']['steps']):
    opt.zero_grad();total=0.
    for j in order[step*batch:(step+1)*batch]:
      b,res,rel,y=data[j]
      logits=model.energies(b,res,rel)
      l=F.cross_entropy(logits[None],torch.tensor([y]))/batch
      l.backward();total+=float(l.detach())
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),3.0)
    opt.step()
    if (step+1)%80==0 or step==0:
      losses.append([step+1,round(total,5)])
  src=torch.load(P/f'checkpoints_v711/checkpoint_{seed}.pt',weights_only=True)
  name=ROOT/f'checkpoints/{arm}_{seed}.pt'
  torch.save({'model':model.state_dict(),'parent_path':src['parent_path'],'width':model.width,'seed':seed,'arm':arm,'train_data_sha256':dhash,'steps':CFG['train']['steps']},name)
  sd=model.state_dict();orig=src['model']
  frozen=[k for k in orig if k.startswith('parent.')]
  learned=[k for k in orig if not k.startswith('parent.')]
  assert len(frozen)==86 and len(learned)==14
  assert all(torch.equal(orig[k],sd[k]) for k in frozen)
  return {'arm':arm,'seed':seed,'dataset_sha256':dhash,'classes':hist,'checkpoint_sha256':hashlib.sha256(name.read_bytes()).hexdigest(),'losses':losses,'time_seconds':round(time.monotonic()-start,2),'parent_frozen_verified':True}

def train():
  torch.set_num_threads(1)
  os.chdir(P)
  for seed in CFG['seed_list']:
    data=build_data(seed)
    out={}
    for arm in ('replay_control','structural_replay'):
      out[arm]=train_one(seed,arm,data[arm]);print('TRAIN',seed,arm,out[arm]['losses'][-1],'sec',out[arm]['time_seconds'],flush=True)
    (ROOT/f'results/train_{seed}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

def run_eval():
  torch.set_num_threads(1);os.chdir(P)
  ev.ARMS=ARMS
  ev.E={'horizons':CFG['test']['horizons']}
  for seed in CFG['seed_list']:
    models={'baseline':load(str(P/f'checkpoints_v711/checkpoint_{seed}.pt'))}
    models.update({arm:load(str(ROOT/f'checkpoints/{arm}_{seed}.pt')) for arm in ARMS[1:]})
    allres={};scores={};start=time.monotonic()
    for si,sch in enumerate(SCHEDULES):
      n=CFG['test']['episodes_per_seed'][sch]
      examples=[]
      for ep in range(n):
        case_seed=CFG['test']['seed_base']+seed*10000+si*1000000+ep*71
        rec=ev.rollout(models,case_seed,sch,1+ep%3,90)
        examples.append({'case_seed':case_seed,'results':rec})
      allres[sch]=examples
      scores[sch]={arm:{'complete':sum(e['results'][arm]['complete_90'] for e in examples),
       'invalid':sum(e['results'][arm]['invalid_numeric'] for e in examples),
       'mean_prefix':statistics.mean([ (e['results'][arm]['first_error'] or 91)-1 for e in examples]),
       'miss':sum(e['results'][arm]['kind']=='miss' for e in examples),
       'extra':sum(e['results'][arm]['kind']=='extra' for e in examples),
       'horizons':{str(h):sum(e['results'][arm]['horizons'][str(h)] for e in examples) for h in CFG['test']['horizons']}} for arm in ARMS}
      print('EXAM',seed,sch,{arm:scores[sch][arm]['complete'] for arm in ARMS},'elapsed',round(time.monotonic()-start,1),flush=True)
      (ROOT/f'results/exam_{seed}.json').write_text(json.dumps({'seed':seed,'cases':allres,'scores':scores},ensure_ascii=False,indent=2)+'\n')

def summarize():
  raw=[json.loads((ROOT/f'results/exam_{seed}.json').read_text()) for seed in CFG['seed_list']]
  totals={}
  for sch in SCHEDULES:
    totals[sch]={}
    for arm in ARMS:
      group=[r['scores'][sch][arm] for r in raw]
      totals[sch][arm]={'complete':sum(z['complete'] for z in group), 'n':len(group)*CFG['test']['episodes_per_seed'][sch],
       'invalid':sum(z['invalid'] for z in group), 'miss':sum(z['miss'] for z in group), 'extra':sum(z['extra'] for z in group),
       'mean_prefix':statistics.mean(z['mean_prefix'] for z in group),
       'horizons':{str(h):sum(z['horizons'][str(h)] for z in group) for h in CFG['test']['horizons']}}
  comparisons={}
  for arm in ARMS[1:]:
    rng=random.Random(20261029)
    base=totals['scrambled_ood']['baseline'];t=totals['scrambled_ood'][arm]
    pairs=[[e['results'][arm]['complete_90']-e['results']['baseline']['complete_90'] for e in q['cases']['scrambled_ood']] for q in raw]
    boots=[]
    for rep in range(10000):
      sm=0
      for q in pairs:
        sm+=sum(q[rng.randrange(len(q))] for _ in q)
      boots.append(sm/90*100)
    boots.sort()
    baseline_std=totals['standard']['baseline'];t_std=totals['standard'][arm]
    std_seed_drops=[(r['scores']['standard']['baseline']['complete']-r['scores']['standard'][arm]['complete'])/30*100 for r in raw]
    tests={'ood_gain_ge15pp':(t['complete']-base['complete'])/90*100>=15,
        'paired95lower_positive':boots[250]>0,
        'standard_avg_drop_le5pp':(baseline_std['complete']-t_std['complete'])/90*100<=5,
        'standard_seed_maxdrop_le10pp':max(std_seed_drops)<=10,
        'invalid_numeric_nonincrease':t['invalid']<=base['invalid']}
    comparisons[arm]={'promote':all(tests.values()),'checks':tests,'ood_gain_pp':(t['complete']-base['complete'])/90*100,
      'bootstrap95_pp':[boots[250],boots[9750]],'standard_seed_drops_pp':std_seed_drops}
  summary={'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),'totals':totals,'comparisons':comparisons}
  (ROOT/'results/summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
  print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
  action=sys.argv[1] if len(sys.argv)>1 else 'train'
  if action=='train':train()
  elif action=='eval':run_eval()
  elif action=='summary':summarize()
