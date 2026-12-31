"""Diagnostic search only; no production export."""
import sys,json
from pathlib import Path
import numpy as np
import v12_short_transfer as v
from v12_counterfactual import vectors
from v12_monotonic_probe import audit

m=v.lgb.Booster(model_file=sys.argv[1])
def base(x): return m.predict(v.T(x),num_threads=1)
def correction(x,amp,lo,hi,steps=0):
    gate=(x[:,16]>.5)&(x[:,15]<=.5)&(x[:,1]<=.5)&(x[:,0]>=8)&(x[:,17]<=.002)&(x[:,18]<=.002)&(x[:,3]<=np.log1p(140))&(x[:,8]<=np.log1p(.25))&(x[:,8]>=np.log1p(4/1024))&(x[:,24]>np.log1p(2))
    z=np.clip((x[:,10]-np.log1p(lo))/(np.log1p(hi)-np.log1p(lo)),0,1)
    if steps: z=np.floor(z*steps)/steps
    return gate*amp*z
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
# Compare deployable staircase residuals, not only continuous Python functions.
def target_check(p,seed):
    out=[]
    for case in ("short","cold_history","burst","idle","high_rtt","degraded","udp"):
        x,y=v.cohort(seed+("short","cold_history","burst","idle","high_rtt","degraded","udp").index(case),case)
        a,b=base(x),p(x)
        out.append(dict(case=case,changed=int(np.sum(a!=b)),flips=int(np.sum((a<.4)!=(b<.4))),baseline=v.ranking(a,y),candidate=v.ranking(b,y)))
    return out
# Record both Pareto extremes and quantized variants for subsequent export.
pareto=[r for r in valid if not any(s["metrics"]["inversions"]<=r["metrics"]["inversions"] and s["metrics"]["severity"]<=r["metrics"]["severity"] and s["metrics"]!=r["metrics"] for s in valid)]
report["pareto"]=pareto
report["quantized"]=[]
for r in pareto:
    for steps in (4,8,16,32):
        p=lambda x:base(x)+correction(x,r["amp"],r["lo"],r["hi"],steps)
        report["quantized"].append(dict(amp=r["amp"],lo=r["lo"],hi=r["hi"],steps=steps,validation=ladders(p,False),holdout=ladders(p,True),legacy=legacy(p,(481001,481011,481021)),target=target_check(p,482001)))
# Select on validation only; holdout is descriptive, not a tuning objective.
def means(d):
    return {k:float(np.mean(d[k])) for k in ("ndcg","pair","regret")}
for r in report["quantized"]:
    r["target_summary"]=[]
    for t in r["target"]:
        a,b=means(t["baseline"]),means(t["candidate"])
        r["target_summary"].append(dict(case=t["case"],baseline=a,candidate=b,delta={k:b[k]-a[k] for k in a},flips=t["flips"],changed=t["changed"]))
    r["target_pass"]=all(t["flips"]==0 and (t["changed"]==0 if t["case"] in ("idle","high_rtt","degraded","udp") else t["delta"]["ndcg"]>=-1e-12 and t["delta"]["pair"]>=-1e-12 and t["delta"]["regret"]<=1e-12) for t in r["target_summary"])
    del r["target"]
eligible=[r for r in report["quantized"] if r["target_pass"] and not any(t["veto"] or t["flips"] for t in r["legacy"]) and r["validation"]["inversions"]<ref["inversions"] and r["validation"]["severity"]<ref["severity"]]
if eligible:
    winner=min(eligible,key=lambda r:(r["validation"]["severity"]/ref["severity"]+r["validation"]["inversions"]/ref["inversions"],r["steps"]))
    p=lambda x:base(x)+correction(x,winner["amp"],winner["lo"],winner["hi"],winner["steps"])
    fresh=[]
    for seed in (582001,582011,582021):
        for t in target_check(p,seed):
            a,b=means(t["baseline"]),means(t["candidate"])
            fresh.append(dict(seed=seed,case=t["case"],delta={k:b[k]-a[k] for k in a},changed=t["changed"],flips=t["flips"]))
    report["quantized_selected"]=winner
    report["fresh_target"]=fresh
    report["fresh_legacy"]=legacy(p,(591001,591011,591021))
    report["fresh_target_pass"]=all(t["flips"]==0 and (t["changed"]==0 if t["case"] in ("idle","high_rtt","degraded","udp") else t["delta"]["ndcg"]>=-1e-12 and t["delta"]["pair"]>=-1e-12 and t["delta"]["regret"]<=1e-12) for t in fresh)
else:
    report["quantized_selected"]=None
Path(sys.argv[2]).write_text(json.dumps(report,indent=2,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item() if isinstance(o,np.generic) else str(o)))
print(json.dumps(report,indent=2,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item() if isinstance(o,np.generic) else str(o)))
