"""Reproduce a locked, paired CPU benchmark and archive complete results."""
import argparse, csv, hashlib, importlib.metadata, json, os, platform, sys, time
from pathlib import Path
import numpy as np
from .dem import make_workload, sample_circuit, verify_dem
from .decoder import MinSum, MODES, reference_decode
from .metrics import outcomes, summarize, paired

def dump_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def run(config, output, shots_override=None, seed_override=None):
    cfg=json.loads(config.read_text(encoding="utf-8-sig"))
    c,dem,m=make_workload(cfg)
    verify_dem(dem,m,cfg["smoke_shots"],cfg["smoke_seed"])
    dec=MinSum(m.H,m.p,cfg["max_iter"],cfg["ms_factor"])
    smoke_s,smoke_o=sample_circuit(c,cfg["smoke_shots"],cfg["smoke_seed"])
    for mode in MODES:
        d=dec.decode(smoke_s,mode)
        outcomes(m,smoke_s,smoke_o,d)
    n=shots_override or cfg["pilot_shots"]
    seed=seed_override if seed_override is not None else cfg["pilot_seed"]
    s,o=sample_circuit(c,n,seed)
    output.mkdir(parents=True,exist_ok=False)
    (output/"circuit.stim").write_text(str(c),encoding="utf-8")
    (output/"detector_model.dem").write_text(str(dem),encoding="utf-8")
    np.savez_compressed(output/"samples.npz",syndromes=s,observables=o,H=m.H,O=m.O,probabilities=m.p)
    sha=hashlib.sha256(s.tobytes()+o.tobytes()).hexdigest()
    details=dict(config=cfg,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        input_sha256=sha,shots=n,seed=seed,detectors=int(m.H.shape[0]),mechanisms=int(m.H.shape[1]),
        observables=int(m.O.shape[0]),edges=int(m.H.sum()),reference="ldpc minimum_sum parallel one thread",
        platform=platform.platform(),python=sys.version,processor=platform.processor(),logical_cpus=os.cpu_count(),
        packages={k:importlib.metadata.version(k) for k in ["stim","ldpc","numpy","scipy","pytest","matplotlib"]})
    dump_json(output/"environment.json",details)
    # Fixed non-tuned run: no timing claim; record wall time only as run provenance.
    decoded={}; outs={}; summaries={}
    for mode in (*MODES,"ldpc_reference"):
        start=time.perf_counter()
        d=reference_decode(m,s,cfg["max_iter"],cfg["ms_factor"]) if mode=="ldpc_reference" else dec.decode(s,mode)
        out=outcomes(m,s,o,d)
        decoded[mode]=d;outs[mode]=out; summaries[mode]=summarize(d,out)
        summaries[mode]["run_wall_seconds_not_benchmark"]=time.perf_counter()-start
    a,b=decoded["fp32_unclipped"],decoded["ldpc_reference"]
    ao,bo=outs["fp32_unclipped"],outs["ldpc_reference"]
    agree=dict(
        exact_corrections=int(np.all(a.correction==b.correction,axis=1).sum()),
        convergence_agreement=int((a.converged==b.converged).sum()),
        iterations_agreement=int((a.iterations==b.iterations).sum()),
        raw_reference_iteration_counter_mismatches=int((b.raw_iterations!=b.iterations).sum()),
        both_valid=int((ao["accepted"]&bo["accepted"]).sum()),
        valid_logical_disagreements=int((ao["accepted"]&bo["accepted"]&np.any((a.correction@m.O.T)%2!=(b.correction@m.O.T)%2,axis=1)).sum()),
        all_shot_failure_agreement=int((ao["failure"]==bo["failure"]).sum()))
    pair=paired(outs["fp32_clipped"]["failure"],outs["int8"]["failure"],cfg["bootstrap_seed"])
    result=dict(protocol=details,summary=summaries,paired=pair,reference_agreement=agree)
    dump_json(output/"summary.json",result)
    for mode in decoded:
        np.savez_compressed(output/f"{mode}_corrections.npz",correction=decoded[mode].correction)
    columns=["shot","mode","converged","syndrome_valid","iterations","raw_reference_iterations","logical_prediction","logical_observed","logical_wrong_if_accepted","failure"]
    with (output/"per_shot.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(columns)
        for mode,d in decoded.items():
            out=outs[mode]; pred=d.correction@m.O.T%2
            for i in range(n):
                w.writerow([i,mode,int(d.converged[i]),int(out["valid"][i]),int(d.iterations[i]), int(d.raw_iterations[i]) if d.raw_iterations is not None else "",
                    "".join(map(str,pred[i])),"".join(map(str,o[i])),
                    int(out["wrong"][i]) if out["accepted"][i] else "",int(out["failure"][i])])
    fields=["mode","shots","converged","all_shot_failure","failure_rate","conditional_logical_errors","conditional_denominator","average_iterations","p99_iterations","message_payload_bytes_per_batch"]
    with (output/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for mode,v in summaries.items():w.writerow(dict(mode=mode,**v))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=["FP32 clipped","INT8","FP32 unclipped","ldpc reference"]
    keys=[*MODES,"ldpc_reference"]
    rates=np.array([summaries[z]["failure_rate"] for z in keys])
    ci=np.array([summaries[z]["failure_wilson95"] for z in keys])
    conv=np.array([summaries[z]["valid_accepted"]/n for z in keys])
    x=np.arange(len(names))
    fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    ax[0].bar(x,rates*100,color=["#235789","#e9a23b","#6383a7","#6b7280"])
    ax[0].errorbar(x,rates*100,yerr=np.stack((rates-ci[:,0],ci[:,1]-rates))*100,fmt="none",color="black",capsize=4)
    ax[0].set_ylabel("All-shot failure (%)");ax[1].bar(x,conv*100,color=["#235789","#e9a23b","#6383a7","#6b7280"])
    ax[1].set_ylabel("Valid convergence (%)")
    for a in ax:
        a.set_xticks(x,names,rotation=20,ha="right")
        a.grid(axis="y",alpha=.2)
    for i,z in enumerate(keys):ax[0].text(i,rates[i]*100,f"{summaries[z]['all_shot_failure']}/{n}",ha="center",va="bottom",fontsize=8)
    fig.suptitle(f"Surface-code CPU BP validation | d={cfg['distance']}, n={n}, seed={seed}")
    fig.savefig(output/"figure.png",dpi=180);plt.close(fig)
    print(json.dumps(result,indent=2,allow_nan=False))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=Path("configs/pilot.json"))
    p.add_argument("--output",type=Path,default=Path("results/pilot"))
    p.add_argument("--confirmatory",action="store_true")
    args=p.parse_args()
    run(args.config,args.output,10000 if args.confirmatory else None,2334 if args.confirmatory else None)

if __name__=="__main__": main()


