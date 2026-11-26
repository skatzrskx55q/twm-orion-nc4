"""Self-contained teacher-state 90-step evaluator. Never calls reference inside model inference."""
import torch
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_joint,reference_transition,write_joint
ARMS=('baseline','joint_eligibility_natural','joint_eligibility_balanced')
E={'horizons':[1,4,8,16,32,90]}

def selections(models,w):
    with torch.no_grad():b,res,rel,loc=models['baseline'].features(w)
    out={}
    with torch.no_grad():
        for a,m in models.items():
            sc=m.energies(b,res,rel)
            ix=int(sc.argmax());out[a]=tuple(loc[j] for j in range(len(loc)) if ix&(1<<j))
    return out

def rollout(models,seed,schedule,amount,length=90):
    t=dense_template(seed,'compensation_exam',amount);state=t.state
    rec={a:{'first_error':None,'missed':0,'extra':0,'invalid_numeric':0,'opposed_relations':0,'kind':None} for a in ARMS}
    active=set(ARMS)
    for tick in range(length):
        if not active:break
        w=scheduled_world(t,state,tick,schedule)
        expect=reference_transition(w);gold=set(reference_joint(w)) # OFFLINE external evaluator only
        pred=selections(models,w) # NEURAL only
        for a in tuple(active):
            chosen=set(pred[a]);predstate,yes,diag=write_joint(w,pred[a])
            if (predstate,yes)!=expect or diag['opposed_relations']:
                r=rec[a]
                r.update(first_error=tick+1,missed=len(gold-chosen),extra=len(chosen-gold),
                    invalid_numeric=int(diag['invalid_numeric']),opposed_relations=int(bool(diag['opposed_relations'])),
                    kind='both' if gold-chosen and chosen-gold else 'miss' if gold-chosen else 'extra' if chosen-gold else 'state_only')
                active.remove(a)
        state=expect[0] # teacher state until first error, no repair of learner output
    for r in rec.values():
        r['horizons']={str(h):int(r['first_error'] is None or r['first_error']>h) for h in E['horizons']}
        r['complete_90']=r['horizons']['90']
    return rec
