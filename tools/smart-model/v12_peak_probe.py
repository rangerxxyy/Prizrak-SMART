"""Diagnostic search only; no production export."""
import sys,json
from pathlib import Path
import numpy as np
import v12_short_transfer as v
from v12_counterfactual import vectors
from v12_monotonic_probe import audit

m=v.lgb.Booster(model_file=sys.argv[1])
def base(x): return m.predict(v.T(x),num_threads=1)
def correction(x,amp,lo,hi):
    gate=(x[:,16]>.5)&(x[:,15]<=.5)&(x[:,1]<=.5)&(x[:,0]>=8)&(x[:,17]<=.002)&(x[:,18]<=.002)&(x[:,3]<=np.log1p(140))&(x[:,8]<=np.log1p(.25))&(x[:,8]>=np.log1p(4/1024))&(x[:,24]>np.log1p(2))
    return gate*amp*np.clip((x[:,10]-np.log1p(lo))/(np.log1p(hi)-np.log1p(lo)),0,1)
def ladders(p,variant):
    rates=np.geomspace(13.7 if variant else 12.5,11800 if variant else 12500,53 if variant else 40)
    drops=[]
    for size in ((5,12,24,48,62,66,100,200) if variant else (4,8,16,32,63,64,65,128,256)):
        for rtt in ((21,45,88,135,180) if variant else (15,60,139,141,250)):
            for hist in (0,8000):
                p0=p(vectors(size,rtt,rates,history=hist))
                drops.extend(np.maximum(-np.diff(p0),0))
    return dict(inversions=int(np.sum(np.asarray(drops)>1e-12)),severity=float(sum(drops)))
def legacy(p,seeds):
    out=[]
    for seed in seeds:
        x,fn=v.dataset(seed); a=base(x); b=p(x)
        aa,_=fn(a); bb,_=fn(b)
        out.append(dict(seed=seed,veto=v.guard(aa,bb),flips=int(np.sum((a<.4)!=(b<.4)))))
    return out
ref=ladders(base,False)
trials=[]
for lo,hi in ((100,1000),(200,8000),(1000,12500)):
    for amp in (.0025,.005,.01,.02,.04,.08):
        p=lambda x:base(x)+correction(x,amp,lo,hi)
        metrics=ladders(p,False)
        checks=legacy(p,(381001,381011,381021))
        ok=metrics["severity"]<ref["severity"] and metrics["inversions"]<=ref["inversions"] and not any(r["veto"] or r["flips"] for r in checks)
        trials.append(dict(lo=lo,hi=hi,amp=amp,metrics=metrics,legacy=checks,passed=ok))
valid=[r for r in trials if r["passed"]]
report=dict(baseline=ref,trials=trials,release_eligible=False)
if valid:
    best=min(valid,key=lambda r:r["metrics"]["severity"])
    p=lambda x:base(x)+correction(x,best["amp"],best["lo"],best["hi"])
    report.update(selected=best,holdout_baseline=ladders(base,True),holdout_candidate=ladders(p,True),holdout_legacy=legacy(p,(391001,391011,391021)))
Path(sys.argv[2]).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
