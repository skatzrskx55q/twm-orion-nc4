#!/usr/bin/env python3
"""Verify NC1: checkpoint integrity, declared seeds, recorded results, and representative
fresh re-evaluation. Does not re-train models. Run from extracted full archive.
"""
import os,sys,json,hashlib,statistics
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
PARENT=Path(os.environ.get("TWM_PARENT",str(ROOT.parent/"TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29")))
assert PARENT.is_dir(),f"Original Local Reconstruction package missing: {PARENT}"
sys.path[:0]=[str(ROOT),str(PARENT),str(PARENT/"project")]
os.chdir(PARENT/"project")
import exam_candidate as E
from calibrated_candidate import load_calibrated
from eval_calibrated import evaluate_one,predictions,PROTOCOL
from twm_v711.dense_world import dense_template
from twm_v712.schedules import scheduled_world

torch.set_num_threads(1)
checks=0
for name,sha in PROTOCOL["source_checkpoints_sha256"].items():
    assert hashlib.sha256((PARENT/"checkpoints"/name).read_bytes()).hexdigest()==sha,name
    checks+=1

summary=json.loads((ROOT/"results"/"new_summary.json").read_text())
for si,sch in enumerate(PROTOCOL["new_exam"]["schedule_order"]):
    for seed in PROTOCOL["new_exam"]["seeds"]:
        case_file=ROOT/"results"/f"new_{seed}_{sch}.json"
        cases=json.loads(case_file.read_text())["cases"]
        assert len(cases)==PROTOCOL["new_exam"][sch+"_per_seed"]
        for ep,c in enumerate(cases):
            assert c["world_seed"]==PROTOCOL["new_exam"]["base"]+seed*10000+si*1000000+ep*71
            for arm in ("v711","factorized","v712_R1","local_retrained","calibrated"):
                r=c["results"][arm]
                assert r["complete_90"]==int(r["first_error"] is None)
                assert r["prefix"]==(90 if r["first_error"] is None else r["first_error"]-1)
                for h in (1,4,8,16,32,90):
                    assert r["horizons"][str(h)]==int(r["first_error"] is None or r["first_error"]>h)
                checks+=1
        for arm in ("v711","factorized","v712_R1","local_retrained","calibrated"):
            total=sum(c["results"][arm]["complete_90"] for c in cases)
            assert total==summary[sch][arm]["seed_results"][str(seed)],(sch,seed,arm)
            checks+=1
    for arm in ("v711","factorized","v712_R1","local_retrained","calibrated"):
        s=summary[sch][arm]
        assert s["n"]==sum(len(json.loads((ROOT/"results"/f"new_{seed}_{sch}.json").read_text())["cases"])
                           for seed in PROTOCOL["new_exam"]["seeds"])
        checks+=1

# Strictly evaluate new unseen-at-verification-time subset from stored first-error records;
# no use of stored predictions in inference.
for seed in PROTOCOL["new_exam"]["seeds"]:
    models=E.load_arms(seed)
    calibrated=load_calibrated(seed,PARENT)
    assert E.tripwire({**models,"calibrated":calibrated})
    for sch in ("standard","scrambled_ood"):
        saved=json.loads((ROOT/"results"/f"new_{seed}_{sch}.json").read_text())["cases"][0]
        templ=dense_template(saved["world_seed"],"fresh_local_heldout",1)
        world=scheduled_world(templ,templ.state,0,sch)
        with torch.no_grad():
            original=E.shared_predictions(models,world)
            now=predictions(models,world,calibrated.lam)
            for arm in original:
                assert original[arm]==now[arm],(seed,sch,arm)
            assert calibrated.selection(world)==now["calibrated"]
        rec=evaluate_one(models,saved["world_seed"],sch,1,calibrated.lam)
        assert rec==saved["results"],(seed,sch)
        checks+=1
# Verify the later magnitude-shift stress results and preregistered fixed coefficients.
stress=json.loads((ROOT/"STRESS_PROTOCOL_FROZEN.json").read_text())
assert stress["frozen_primary_protocol_sha256"]==hashlib.sha256((ROOT/"FROZEN_PROTOCOL.json").read_bytes()).hexdigest()
summary_stress=json.loads((ROOT/"results"/"stress_summary.json").read_text())
for seed in stress["seeds"]:
    cases=json.loads((ROOT/"results"/f"stress_{seed}.json").read_text())["cases"]
    assert len(cases)==stress["episodes_per_seed"]
    for ep,case in enumerate(cases):
        assert case["world_seed"]==stress["base"]+seed*10000+ep*71
        assert case["amount"]==5+ep%4
        checks+=1
for arm in ("v712_R1","local_retrained","calibrated"):
    cases=[case["results"][arm] for seed in stress["seeds"]
        for case in json.loads((ROOT/"results"/f"stress_{seed}.json").read_text())["cases"]]
    assert summary_stress[arm]["complete_90"]==sum(x["complete_90"] for x in cases)
    assert summary_stress[arm]["invalid_numeric_first"]==sum(x["invalid_numeric_first"] for x in cases)
    checks+=1
print(f"PASS {checks} checks; checkpoints frozen, 210 primary + 36 stress episodes, 6 fresh replays exact.")
