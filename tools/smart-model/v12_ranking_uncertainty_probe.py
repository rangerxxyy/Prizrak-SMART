"""Scenario-wise bootstrap confidence intervals for SMART ranking metrics.

Diagnostic only. Resamples whole 25-route groups and reports uncertainty;
it does not alter model parameters or select a release candidate.
"""
import json,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

model_path=sys.argv[1] if len(sys.argv)>2 else None
out_path=sys.argv[2] if len(sys.argv)>2 else sys.argv[1]
model=v.lgb.Booster(model_file=model_path) if model_path else v.m
rng=np.random.default_rng(1202601)
report={"bootstrap_replicates":200,"scenarios":{},"diagnostic_only":True}
for i,case in enumerate(("short","cold_history","burst","idle","high_rtt","degraded","udp")):
    x,y=v.cohort(1202600+i,case,n=3000)
    scores=model.predict(v.T(x),num_threads=1)
    names=("pair","ndcg","regret")
    samples={k:[] for k in names}
    metrics=v.ranking(scores,y)
    groups=len(metrics["ndcg"])
    assert groups*25==len(y)
    for _ in range(200):
        ix=rng.integers(0,groups,size=groups)

        for k in names:samples[k].append(float(np.mean(metrics[k][ix])))
    report["scenarios"][case]={k:{
        "mean":float(np.mean(vals)),
        "ci95_low":float(np.quantile(vals,.025)),
        "ci95_high":float(np.quantile(vals,.975)),
        "std":float(np.std(vals,ddof=1))
    } for k,vals in samples.items()}
Path(out_path).write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
