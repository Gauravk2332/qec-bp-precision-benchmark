"""Independent verification from saved arrays, not decoder internals."""
import argparse, hashlib, json, csv
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

def verify(folder):
    root=Path(folder)
    report=json.loads((root/"summary.json").read_text())
    rows=list(csv.DictReader((root/"per_shot.csv").open()))
    with np.load(root/"samples.npz") as data:
        H,O,s,o=[data[k] for k in ("H","O","syndromes","observables")]
    n=len(s)
    assert hashlib.sha256(s.tobytes()+o.tobytes()).hexdigest()==report["protocol"]["input_sha256"]
    failure={}
    for mode in report["summary"]:
        with np.load(root/f"{mode}_corrections.npz") as data:c=data["correction"]
        mr=[r for r in rows if r["mode"]==mode]
        assert len(mr)==n
        assert [int(r["shot"]) for r in mr]==list(range(n))
        # Explicit XOR products; use wide integer types independently of engine.
        syndrome=(c.astype(np.int64)@H.astype(np.int64).T)%2
        logical=(c.astype(np.int64)@O.astype(np.int64).T)%2
        valid=np.all(syndrome==s,axis=1)
        converged=np.array([bool(int(r["converged"])) for r in mr])
        assert np.all(~converged|valid)
        wrong=np.any(logical!=o,axis=1)
        f=~(valid&converged)|wrong
        assert np.array_equal(f,[bool(int(r["failure"])) for r in mr])
        assert np.array_equal(valid,[bool(int(r["syndrome_valid"])) for r in mr])
        expected=report["summary"][mode]
        assert f.sum()==expected["all_shot_failure"] and (valid&converged).sum()==expected["valid_accepted"]
        assert (valid&converged&wrong).sum()==expected["conditional_logical_errors"]
        assert int(converged.sum())==expected["converged"]
        failure[mode]=f
    a,b=failure["fp32_clipped"],failure["int8"]
    left=int(np.sum(a&~b));right=int(np.sum(~a&b))
    assert left==report["paired"]["fp32_only_failure"] and right==report["paired"]["int8_only_failure"]
    assert abs(float(b.mean()-a.mean())-report["paired"]["int8_minus_fp32"])<1e-12
    assert abs((binomtest(left,left+right,.5).pvalue if left+right else 1)-report["paired"]["exact_mcnemar_p"])<1e-12
    with np.load(root/"fp32_unclipped_corrections.npz") as u,np.load(root/"ldpc_reference_corrections.npz") as r:
        assert int(np.all(u["correction"]==r["correction"],axis=1).sum())==report["reference_agreement"]["exact_corrections"]
    print(f"Verified {root.name}: {n} paired circuit samples, {len(rows)} mode records; FP32-only failures {left}; INT8-only {right}.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder");verify(p.parse_args().folder)

