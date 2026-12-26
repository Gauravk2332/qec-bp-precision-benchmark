"""All-shot failure, conditional logical error, and paired uncertainty."""
import numpy as np
from scipy.stats import binomtest

def outcomes(model, syndromes, obs, decoded):
    valid = np.all((decoded.correction @ model.H.T) % 2 == syndromes,axis=1)
    if np.any(decoded.converged & ~valid):
        raise AssertionError("Claimed convergence with invalid syndrome")
    accepted = decoded.converged & valid
    wrong = np.any((decoded.correction @ model.O.T) % 2 != obs,axis=1)
    failure = ~accepted | wrong
    return dict(valid=valid,accepted=accepted,wrong=wrong,failure=failure)

def wilson(k,n):
    if not n: return [None,None]
    z=1.959963984540054
    p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,c-w)),float(min(1,c+w))]

def summarize(dec, out):
    n=len(dec.converged); k=int(out["failure"].sum())
    a=int(out["accepted"].sum()); w=int((out["accepted"] & out["wrong"]).sum())
    return dict(shots=n,converged=int(dec.converged.sum()),valid_accepted=a,
        nonconverged=int((~dec.converged).sum()),invalid_syndrome=int((~out["valid"]).sum()),
        all_shot_failure=k,failure_rate=k/n,failure_wilson95=wilson(k,n),
        conditional_logical_errors=w,conditional_denominator=a,
        conditional_logical_rate=w/a if a else None,
        average_iterations=float(np.mean(dec.iterations)),p99_iterations=float(np.quantile(dec.iterations,.99)),
        message_payload_bytes_per_batch=dec.payload_bytes)

def paired(fp, quant, seed=2335, draws=5000):
    x=np.asarray(fp,dtype=bool); y=np.asarray(quant,dtype=bool)
    if x.shape!=y.shape: raise ValueError("Paired outcomes differ in size")
    a=int((x & ~y).sum()); b=int((~x & y).sum())
    diff=y.astype(np.int8)-x.astype(np.int8)
    rng=np.random.default_rng(seed)
    # Multinomial bootstrap of the empirical paired outcome differences.
    boot=rng.multinomial(len(diff),[a/len(diff),1-(a+b)/len(diff),b/len(diff)],size=draws)
    ds=(boot[:,2]-boot[:,0])/len(diff)
    return dict(fp32_only_failure=a,int8_only_failure=b,discordant=a+b,
        int8_minus_fp32=float(diff.mean()),paired_bootstrap95=np.quantile(ds,[.025,.975]).tolist(),
        exact_mcnemar_p=float(binomtest(a,a+b,.5).pvalue) if a+b else 1.,
        underpowered=(a+b<10),bootstrap_seed=seed,bootstrap_draws=draws)

