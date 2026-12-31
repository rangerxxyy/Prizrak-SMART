"""Bounded history-disagreement residual on top of frozen PRMC.
Synthetic current-quality target; last_used is recency, not a time series.
Reject on any legacy regression or threshold crossing. No production edits.
"""
import json,re,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out=Path(sys.argv[1])
base=out/"PRMC-experimental.bin"
m=v.lgb.Booster(model_file=str(base))
assert m.num_trees()==59
def predict(x): return m.predict(v.T(x),num_threads=1)

def cohort(seed,n=10000):
    r=np.random.default_rng(seed)
    x=np.zeros((n,30))
    x[:,16]=1
    x[:,0]=r.integers(8,400,n)
    size=np.repeat(r.uniform(512,4096,n//25),25)
    rate=np.exp(r.uniform(np.log(32),np.log(16000),n))
    hist=np.exp(r.uniform(np.log(64),np.log(24000),n))
    age=np.exp(r.uniform(np.log(1),np.log(86400),n))
    rtt=r.uniform(15,220,n)
    conn=rtt*r.uniform(.8,1.4,n)
    loss=r.uniform(0,.035,n)
    duration=conn/1000+size/rate
    up=size*.03
    hvol=r.uniform(4,64,n)
    hdur=hvol*1024/(hist*.6)/60
    x[:,[2,3,4,8,9,10,11,12,13,14,24]]=np.log1p(np.column_stack(
        [conn,rtt,up/1024,size/1024,hvol,rate,hist,duration/60,hdur,age,(size+up)*60/1024/duration]))
    x[:,17]=loss
    x[:,18]=loss*r.uniform(.5,1.5,n)
    x[:,23]=-.03
    # Current completion time and observed loss; no historical peak in target.
    y=np.exp(-12*loss)/(1+duration/2)
    return x,y

def gate(age,peak,hist):
    return [(16,.5,True),(15,.5,False),(0,7.5,True),(1,.5,False),
            (8,np.log1p(.5),True),(9,np.log1p(4),True),
            (14,np.log1p(age),True),(10,np.log1p(peak),False),
            (11,np.log1p(hist),True),(17,.008,True)]
def correction(x,g,amp):
    ok=np.ones(len(x),dtype=bool)
    for i,c,more in g:ok &= ((x[:,i]>c)==more)
    return -amp*ok
def evaluate(x,y,p,g,amp):
    q=p+correction(x,g,amp)
    a,b=v.ranking(p,y),v.ranking(q,y)
    delta={k:float(b[k].mean()-a[k].mean()) for k in a}
    return dict(delta=delta,changed=int(np.sum(p!=q)),flips=int(np.sum((p<.4)!=(q<.4))))
def good(d):
    return d["flips"]==0 and d["delta"]["pair"]>=-1e-12 and d["delta"]["ndcg"]>=-1e-12 and d["delta"]["regret"]<=1e-12
def legacy(g,amp,seeds):
    result=[]
    for seed in seeds:
        x,fn=v.dataset(seed)
        p=predict(x); q=p+correction(x,g,amp)
        a,_=fn(p); b,_=fn(q)
        result.append(dict(seed=seed,veto=v.guard(a,b),flips=int(np.sum((p<.4)!=(q<.4)))))
    return result
x,y=cohort(712001); p=predict(x)
trials=[]
for age in (300,1800,7200):
    for peak,hist in ((128,2048),(512,8192)):
        g=gate(age,peak,hist)
        for amp in (.005,.01,.02,.04):
            d=evaluate(x,y,p,g,amp)
            trials.append(dict(gates=g,amp=amp,validation=d))
valid=[t for t in trials if good(t["validation"]) and t["validation"]["changed"] and t["validation"]["delta"]["pair"]>0]
report=dict(trials=trials,accepted=False,release_eligible=False)
for t in sorted(valid,key=lambda t:t["validation"]["delta"]["pair"],reverse=True):
    checks=legacy(t["gates"],t["amp"],(713001,713011,713021))
    if any(c["veto"] or c["flips"] for c in checks):continue
    report["selected"]=t
    report["legacy_validation"]=checks
    break
if "selected" in report:
    t=report["selected"]; g=t["gates"]; amp=t["amp"]
    hold=[]
    for seed in (914001,914011,914021):
        x,y=cohort(seed); hold.append(evaluate(x,y,predict(x),g,amp))
    report["holdout"]=hold
    report["legacy_holdout"]=legacy(g,amp,(915001,915011,915021))
    if all(map(good,hold)) and sum(d["delta"]["pair"] for d in hold)>0 and not any(c["veto"] or c["flips"] for c in report["legacy_holdout"]):
        node=-amp
        for i,c,more in reversed(g):node=(i,c,0.,node) if more else (i,c,node,0.)
        block=v.serialize(node,59)
        s=re.sub(r"tree_sizes=.*",lambda z:z.group()+" "+str(len(block)),m.model_to_string())
        candidate=v.lgb.Booster(model_str=s.replace("end of trees",block+"end of trees",1))
        f=out/"History-unverified.tmp"
        v.h.save_with_transforms(candidate,str(f),v.tf)
        candidate=v.lgb.Booster(model_file=str(f))
        assert candidate.num_trees()==60
        assert candidate.dump_model()["tree_info"][:59]==m.dump_model()["tree_info"]
        assert f.stat().st_size<=110*1024
        for seed in (916001,916011):
            x,_=cohort(seed)
            np.testing.assert_allclose(candidate.predict(v.T(x),num_threads=1),predict(x)+correction(x,g,amp),rtol=0,atol=1e-12)
        f.rename(out/"History-experimental.bin")
        report.update(accepted=True,sha=v.sha(out/"History-experimental.bin"))
(out/"history-residual.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
