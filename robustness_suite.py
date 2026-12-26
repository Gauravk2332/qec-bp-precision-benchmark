"""Predeclared supplementary robustness protocol, preserving all runs."""
import json, pathlib, contextlib, sys, csv, hashlib
import numpy as np
from qec_bp.cli import run
from qec_bp.metrics import paired
from verify_results import verify
ROOT=pathlib.Path.cwd()
plan_path=ROOT/"configs/robustness_plan.json"
plan=json.loads(plan_path.read_text(encoding="utf-8-sig"))
base=json.loads((ROOT/"configs/pilot.json").read_text(encoding="utf-8-sig"))
out=ROOT/"results/robustness"
out.mkdir(parents=True,exist_ok=False)
summaries=[]
pooled_a=[];pooled_b=[]
for case in plan["runs"]:
    cfg=dict(base)
    cfg["distance"]=case["distance"];cfg["rounds"]=case["rounds"]
    cfg["noise"]={k:case["p"] for k in base["noise"]}
    cfg["pilot_shots"]=case["shots"];cfg["pilot_seed"]=case["seed"]
    cp=ROOT/"configs"/f"{case['id']}.json"
    cp.write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    folder=out/case["id"]
    print("RUN",case,flush=True)
    with (out/f"{case['id']}.log").open("w",encoding="utf-8") as f,contextlib.redirect_stdout(f):
        result=run(cp,folder)
    verify(folder)
    pair=result["paired"];a=result["summary"]["fp32_clipped"];b=result["summary"]["int8"]
    item=dict(case,fp32_fail=a["all_shot_failure"],int8_fail=b["all_shot_failure"],
      fp32_rate=a["failure_rate"],int8_rate=b["failure_rate"],
      fp32_converged=a["valid_accepted"],int8_converged=b["valid_accepted"],
      fp32_only=pair["fp32_only_failure"],int8_only=pair["int8_only_failure"],
      diff=pair["int8_minus_fp32"],ci=pair["paired_bootstrap95"],pvalue=pair["exact_mcnemar_p"],
      reference=result["reference_agreement"])
    summaries.append(item)
    print(json.dumps(item),flush=True)
    if case["id"].startswith("replicate_"):
        with (folder/"per_shot.csv").open() as f:
            rows=list(csv.DictReader(f))
        pooled_a.extend(bool(int(r["failure"])) for r in rows if r["mode"]=="fp32_clipped")
        pooled_b.extend(bool(int(r["failure"])) for r in rows if r["mode"]=="int8")
    # Record cumulative progress after each complete and independently verified run.
    (out/"progress.json").write_text(json.dumps(summaries,indent=2)+"\n",encoding="utf-8")
pooled=paired(pooled_a,pooled_b,seed=2343)
R={"plan_sha256":hashlib.sha256(plan_path.read_bytes()).hexdigest(),"runs":summaries,
   "pooled_replication":{"shots":len(pooled_a),"fp32_fail":sum(pooled_a),"int8_fail":sum(pooled_b),
      "fp32_rate":float(np.mean(pooled_a)),"int8_rate":float(np.mean(pooled_b)),**pooled}}
(out/"robustness_summary.json").write_text(json.dumps(R,indent=2)+"\n",encoding="utf-8")
print("POOLED",json.dumps(R["pooled_replication"]),flush=True)

