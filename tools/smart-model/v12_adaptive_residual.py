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

# Learn pairwise residuals from matched groups, rather than a fixed penalty.
def eligible(x):
    return (x[:,16]>.5)&(x[:,15]<=.5)&(x[:,0]>7.5)&(x[:,1]<=.5)&(x[:,8]>np.log1p(.5))&(x[:,9]>np.log1p(4))
def metrics(p,q,y):
    a,b=v.ranking(p,y),v.ranking(q,y)
    return dict(delta={k:float(b[k].mean()-a[k].mean()) for k in a},flips=int(np.sum((p<.4)!=(q<.4))),changed=int(np.sum(p!=q)))
def good(d):
    return not d["flips"] and d["delta"]["pair"]>=-1e-12 and d["delta"]["ndcg"]>=-1e-12 and d["delta"]["regret"]<=1e-12
def legacy(fn,seeds):
    result=[]
    for seed in seeds:
        x,calc=v.dataset(seed); p=predict(x); q=p+fn(x)
        a,_=calc(p); b,_=calc(q)
        result.append(dict(seed=seed,veto=v.guard(a,b),flips=int(np.sum((p<.4)!=(q<.4)))))
    return result
x,y=cohort(1012001,50000); p=predict(x)
# Group-centered target: learn score differences, not absolute calibration.
res=(y.reshape(-1,25)-p.reshape(-1,25))
res=(res-res.mean(axis=1,keepdims=True)).ravel()
features=[2,3,8,9,10,11,12,13,14,17,18,24]
train=v.T(x)[:,features]
validation=[cohort(s) for s in (1013001,1013011,1013021)]
validation=[(a,b,predict(a)) for a,b in validation]
trials=[]; candidates=[]
for depth in (2,3,4):
    model=v.lgb.train(dict(objective="regression",verbosity=-1,num_threads=2,max_depth=depth,num_leaves=2**depth,min_data_in_leaf=200,learning_rate=1.,lambda_l2=10,seed=1012),v.lgb.Dataset(train,label=res),num_boost_round=1)
    tree=model.dump_model()["tree_info"][0]["tree_structure"]
    if "split_index" not in tree:continue
    for amp in (.0025,.005,.01,.02,.04):
        def fn(a,model=model,amp=amp):
            return eligible(a)*np.clip(model.predict(v.T(a)[:,features],num_threads=1),-amp,amp)
        d=[metrics(p,p+fn(a),b) for a,b,p in validation]
        record=dict(depth=depth,amp=amp,validation=d)
        trials.append(record)
        if all(map(good,d)) and sum(z["delta"]["pair"] for z in d)>0:
            candidates.append((record,fn,tree))
report=dict(trials=trials,accepted=False,release_eligible=False)
for record,fn,tree in sorted(candidates,key=lambda t:sum(d["delta"]["pair"] for d in t[0]["validation"]),reverse=True):
    checks=legacy(fn,(1014001,1014011,1014021))
    if any(c["veto"] or c["flips"] for c in checks):continue
    report["selected"]=record;report["legacy_validation"]=checks
    hold=[]
    for seed in (1024001,1024011,1024021):
        a,b=cohort(seed); p=predict(a);hold.append(metrics(p,p+fn(a),b))
    report["holdout"]=hold
    report["legacy_holdout"]=legacy(fn,(1025001,1025011,1025021))
    if all(map(good,hold)) and sum(d["delta"]["pair"] for d in hold)>0 and not any(c["veto"] or c["flips"] for c in report["legacy_holdout"]):
        def convert(t):
            if "leaf_value" in t:return float(np.clip(t["leaf_value"],-record["amp"],record["amp"]))
            return (features[t["split_feature"]],float(t["threshold"]),convert(t["left_child"]),convert(t["right_child"]))
        node=convert(tree)
        for i,c,more in reversed([(16,.5,True),(15,.5,False),(0,7.5,True),(1,.5,False),(8,np.log1p(.5),True),(9,np.log1p(4),True)]):
            z=np.zeros((1,30));z[0,i]=c;c=float(v.T(z)[0,i])
            node=(i,c,0.,node) if more else (i,c,node,0.)
        block=v.serialize(node,59,scaled=True)
        s=re.sub(r"tree_sizes=.*",lambda z:z.group()+" "+str(len(block)),m.model_to_string())
        candidate=v.lgb.Booster(model_str=s.replace("end of trees",block+"end of trees",1))
        f=out/"Adaptive-unverified.tmp"
        v.h.save_with_transforms(candidate,str(f),v.tf)
        candidate=v.lgb.Booster(model_file=str(f))
        assert candidate.num_trees()==60
        assert candidate.dump_model()["tree_info"][:59]==m.dump_model()["tree_info"]
        assert f.stat().st_size<=110*1024
        for seed in (1026001,1026011):
            a,_=cohort(seed)
            np.testing.assert_allclose(candidate.predict(v.T(a),num_threads=1),predict(a)+fn(a),rtol=0,atol=1e-12)
        f.rename(out/"Adaptive-experimental.bin")
        report.update(accepted=True,sha=v.sha(out/"Adaptive-experimental.bin"))
    break
(out/"adaptive-residual.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
