#!/usr/bin/env python3
"""TWM Agentic-JEPA numeric calibration paired evaluation.
All training/validation selection is frozen in FROZEN_PROTOCOL.json.
No reference/oracle calls in neural inference; oracle only in evaluator.
"""
import argparse, json, os, sys, time, statistics, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PARENT = Path(os.environ.get("TWM_PARENT", str(ROOT.parent / "TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29")))
P = PARENT / "project"
sys.path[:0] = [str(PARENT), str(P)]
import exam_candidate as E
from numeric_model import numerical_features
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world
from twm_v77.world import reference_transition, reference_joint, write_joint

PROTOCOL = json.loads((ROOT / "FROZEN_PROTOCOL.json").read_text())
ARMS = ["v711", "factorized", "v712_R1", "local_retrained", "calibrated"]
HORIZONS = [1,4,8,16,32,90]

@torch.no_grad()
def predictions(models,world,lam_cal):
    data, loc = models["factorized"].data(world)
    base, unary, pair, bits, pp = data
    penalty = bits @ F.softplus(-models["local_retrained"].numeric(numerical_features(unary)))
    fac = models["factorized"].score_cached(data)
    r1 = models["v712_R1"].local.score_cached(data) - models["v712_R1"].lam*penalty
    local = models["local_retrained"].local.score_cached(data)
    scores = {
        "v711": base, "factorized": fac, "v712_R1": r1,
        "local_retrained": local - models["local_retrained"].lam*penalty,
        "calibrated": local - lam_cal*penalty,
    }
    result = {name:tuple(loc[j] for j in range(len(loc)) if (int(score.argmax()) >> j)&1)
              for name,score in scores.items()}
    return result

def evaluate_one(models, seed, schedule, amount, lam_cal):
    templ = dense_template(seed,"fresh_local_heldout",amount)
    state = templ.state
    alive = set(ARMS)
    rec = {arm:{"first_error":None,"invalid_numeric_first":0,
                "error_type":None,"first_violated_individual":None} for arm in ARMS}
    for tick in range(90):
        if not alive: break
        world = scheduled_world(templ,state,tick,schedule)
        truth = reference_transition(world)
        gold = set(reference_joint(world))
        selected = predictions(models,world,lam_cal)
        for arm in tuple(alive):
            chosen = selected[arm]
            pred,allowed,diag = write_joint(world,chosen)
            if (pred,allowed)!=truth or diag["opposed_relations"]:
                missed=gold-set(chosen);extra=set(chosen)-gold
                rec[arm].update(first_error=tick+1,invalid_numeric_first=int(diag["invalid_numeric"]),
                    error_type=("both" if missed and extra else "miss" if missed else
                                "extra" if extra else "state_only"))
                alive.remove(arm)
        state=truth[0]
    for arm in ARMS:
        step=rec[arm]["first_error"]
        rec[arm]["complete_90"]=int(step is None)
        rec[arm]["prefix"]=90 if step is None else step-1
        rec[arm]["horizons"]={str(h):int(step is None or step>h) for h in HORIZONS}
    return rec

def run(schedules=None, max_episodes=None):
    os.chdir(P)
    torch.set_num_threads(1)
    schedule_order=PROTOCOL["new_exam"]["schedule_order"]
    if schedules: schedule_order=[s for s in schedule_order if s in schedules]
    totals={}
    for seed in PROTOCOL["new_exam"]["seeds"]:
        models=E.load_arms(seed)
        assert E.tripwire(models)
        cal=PROTOCOL["coefficients"][str(seed)]["lambda_calibrated"]
        for si,sch in enumerate(PROTOCOL["new_exam"]["schedule_order"]):
            if sch not in schedule_order:continue
            n=PROTOCOL["new_exam"][sch+"_per_seed"]
            if max_episodes is not None:n=min(n,max_episodes)
            path=ROOT/"results"/f"new_{seed}_{sch}.json"
            if path.exists():
                obj=json.loads(path.read_text())
                cases=obj["cases"]
            else:cases=[]
            start=time.monotonic()
            for ep in range(len(cases),n):
                wseed=PROTOCOL["new_exam"]["base"]+seed*10000+si*1000000+ep*71
                result=evaluate_one(models,wseed,sch,1+ep%3,cal)
                cases.append({"world_seed":wseed,"results":result})
                if ep%5==4 or ep==n-1:
                    path.write_text(json.dumps({"seed":seed,"schedule":sch,"cases":cases},indent=2)+"\n")
            totals[(seed,sch)]={arm:sum(c["results"][arm]["complete_90"] for c in cases) for arm in ARMS}
            print(seed,sch,len(cases),totals[(seed,sch)],"seconds",round(time.monotonic()-start,2),flush=True)
    report={}
    for sch in schedule_order:
        report[sch]={}
        for arm in ARMS:
            rows=[]
            for seed in PROTOCOL["new_exam"]["seeds"]:
                fp=ROOT/"results"/f"new_{seed}_{sch}.json"
                if fp.exists():
                    cases=json.loads(fp.read_text())["cases"]
                    rows += [(seed,c["results"][arm]) for c in cases]
            report[sch][arm]={"n":len(rows),"complete_90":sum(x["complete_90"] for _,x in rows),
                "invalid_numeric_first":sum(x["invalid_numeric_first"] for _,x in rows),
                "mean_prefix":statistics.mean(x["prefix"] for _,x in rows) if rows else None,
                "seed_results":{str(s):sum(x["complete_90"] for ss,x in rows if ss==s)
                                for s in PROTOCOL["new_exam"]["seeds"]},
                "horizons":{str(h):sum(x["horizons"][str(h)] for _,x in rows) for h in HORIZONS}}
    (ROOT/"results"/"new_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("FINAL",json.dumps({sch:{a:(v["complete_90"],v["n"],v["invalid_numeric_first"])
                    for a,v in arms.items()} for sch,arms in report.items()}),flush=True)
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--schedules", nargs="*",default=None)
    parser.add_argument("--max-episodes",type=int,default=None)
    args=parser.parse_args()
    run(args.schedules,args.max_episodes)
