#!/usr/bin/env python3
import os,sys,json,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
PARENT=Path(os.environ.get("TWM_PARENT",str(ROOT.parent/"TWM_v712_LOCAL_CONSISTENCY_RECON_2026-10-29")))
sys.path[:0]=[str(ROOT),str(PARENT),str(PARENT/"project")]
import exam_candidate as E
from eval_calibrated import evaluate_one,PROTOCOL
STRESS=json.loads((ROOT/"STRESS_PROTOCOL_FROZEN.json").read_text())
def run():
  os.chdir(PARENT/"project");torch.set_num_threads(1)
  for seed in STRESS["seeds"]:
    models=E.load_arms(seed);assert E.tripwire(models)
    lam=PROTOCOL["coefficients"][str(seed)]["lambda_calibrated"]
    path=ROOT/"results"/f"stress_{seed}.json"
    rows=json.loads(path.read_text())["cases"] if path.exists() else []
    for ep in range(len(rows),STRESS["episodes_per_seed"]):
      worldseed=STRESS["base"]+seed*10000+ep*71
      row=evaluate_one(models,worldseed,"scrambled_ood",5+ep%4,lam)
      rows.append({"world_seed":worldseed,"amount":5+ep%4,"results":row})
      path.write_text(json.dumps({"seed":seed,"cases":rows},indent=2)+"\n")
    print("stress",seed,len(rows),{a:(sum(x["results"][a]["complete_90"] for x in rows),sum(x["results"][a]["invalid_numeric_first"] for x in rows))
          for a in ("v712_R1","local_retrained","calibrated")},flush=True)
if __name__=="__main__":run()
