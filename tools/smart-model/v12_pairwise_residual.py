"""Pairwise Lambda-style residual learner for frozen SMART v1.2 PRMC.

Learns per-item score corrections from within-group pairwise ranking gradients.
Diagnostic candidate only; accepted only after independent holdout + legacy guards.
"""
import json,re,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out=Path(sys.argv[1]); base=out/"PRMC-experimental.bin"
m=v.lgb.Booster(model_file=str(base))
assert m.num_trees()==59
features=[2,3,8,9,10,11,12,13,14,17,18,24]
def predict(x): return m.predict(v.T(x),num_threads=1)
def cohort(seed,n=20000):
    r=np.random.default_rng(seed); x=np.zeros((n,30)); x[:,16]=1
    x[:,0]=r.integers(8,400,n)
    size=r.uniform(512,4096,n)
    rate=np.exp(r.uniform(np.log(32),np.log(16000),n))
    hist=np.exp(r.uniform(np.log(64),np.log(24000),n))
    age=np.exp(r.uniform(np.log(1),np.log(86400),n))
    rtt=r.uniform(15,220,n); conn=rtt*r.uniform(.8,1.4,n)
    loss=r.uniform(0,.035,n); duration=conn/1000+size/rate
    up=size*.03; hvol=r.uniform(4,64,n); hdur=hvol*1024/(hist*.6)/60
    x[:,[2,3,4,8,9,10,11,12,13,14,24]]=np.log1p(np.column_stack([conn,rtt,up/1024,size/1024,hvol,rate,hist,duration/60,hdur,age,(size+up)*60/1024/duration]))
    x[:,17]=loss; x[:,18]=loss*r.uniform(.5,1.5,n); x[:,23]=-.03
    # Relative utility of a completed transfer; deliberately independent of historical peak.
    y=np.exp(-12*loss)/(1+duration/2)
    return x,y

def eligible(x):
    return (x[:,16]>.5)&(x[:,15]<=.5)&(x[:,0]>7.5)&(x[:,1]<=.5)&(x[:,8]>np.log1p(.5))&(x[:,9]>np.log1p(4))
def metrics(p,q,y):
    a,b=v.ranking(p,y),v.ranking(q,y)
    return {"delta":{k:float(np.mean(b[k]-a[k])) for k in a},
            "flips":int(np.sum((p<.4)!=(q<.4))),"changed":int(np.sum(p!=q))}
def acceptable(d):
    return d["flips"]==0 and d["delta"]["pair"]>=-1e-12 and d["delta"]["ndcg"]>=-1e-12 and d["delta"]["regret"]<=1e-12
def legacy(fn,seeds):
    out=[]
    for seed in seeds:
        x,calc=v.dataset(seed); p=predict(x); q=p+fn(x); a,_=calc(p); b,_=calc(q)
        out.append({"seed":seed,"veto":v.guard(a,b),"flips":int(np.sum((p<.4)!=(q<.4)))})
    return out

# Pairwise gradients are computed inside each 25-route comparison group.
def lambda_objective(base_scores):
    def objective(residual, dataset):
        y=dataset.get_label().reshape(-1,25)
        s=(base_scores+residual).reshape(-1,25)
        grad=np.zeros_like(s); hess=np.zeros_like(s)
        ii,jj=np.triu_indices(25,1)
        for g in range(len(s)):
            dy=y[g,ii]-y[g,jj]
            mask=np.abs(dy)>.002
            if not np.any(mask): continue
            sign=np.sign(dy[mask]); weight=np.abs(dy[mask])
            margin=np.clip(sign*(s[g,ii[mask]]-s[g,jj[mask]]),-30,30)
            prob=1/(1+np.exp(margin))
            lam=weight*prob
            hes=weight*prob*(1-prob)*2
            np.add.at(grad[g],ii[mask],-sign*lam)
            np.add.at(grad[g],jj[mask], sign*lam)
            np.add.at(hess[g],ii[mask],hes)
            np.add.at(hess[g],jj[mask],hes)
        return grad.ravel(),np.maximum(hess.ravel(),1e-5)
    return objective

x,y=cohort(1312001,50000); base_scores=predict(x)
train_x=v.T(x)[:,features]
dset=v.lgb.Dataset(train_x,label=y,free_raw_data=False)
trials=[]; selected=None
for depth in (2,3,4):
    learner=v.lgb.train({"verbosity":-1,"num_threads":2,"max_depth":depth,"num_leaves":2**depth,
                         "min_data_in_leaf":250,"learning_rate":1.0,"lambda_l2":25,
                         "seed":1312,"feature_pre_filter":False,
                         "objective":lambda pred,data: lambda_objective(base_scores)(pred,data)},
                        dset,num_boost_round=1)
    tree=learner.dump_model()["tree_info"][0]["tree_structure"]
    if "split_index" not in tree: continue
    for amp in (.0025,.005,.01,.02,.04):
        def fn(a,learner=learner,amp=amp):
            return eligible(a)*np.clip(learner.predict(v.T(a)[:,features],num_threads=1),-amp,amp)
        validation=[]
        for seed in (1313001,1313011,1313021):
            a,b=cohort(seed); p=predict(a); validation.append(metrics(p,p+fn(a),b))
        passed=all(acceptable(z) for z in validation) and sum(z["delta"]["pair"] for z in validation)>0
        trials.append({"depth":depth,"amp":amp,"validation":validation,"passed":passed})
        if passed:
            key=sum(z["delta"]["pair"] for z in validation)
            if selected is None or key>selected[0]:
                selected=(key,depth,amp,learner,tree,fn,validation)
report={"trials":trials,"accepted":False,"release_eligible":False,"method":"within-group pairwise logistic lambdas (exportable feature-space only; no non-exportable base-score gate)"}
if selected:
    _,depth,amp,learner,tree,fn,validation=selected
    lv=legacy(fn,(1314001,1314011,1314021))
    hold=[]
    for seed in (1324001,1324011,1324021):
        a,b=cohort(seed); p=predict(a); hold.append(metrics(p,p+fn(a),b))
    lh=legacy(fn,(1325001,1325011,1325021))
    report.update(selected={"depth":depth,"amp":amp,"validation":validation},
                  legacy_validation=lv,holdout=hold,legacy_holdout=lh)
    if all(acceptable(z) for z in hold) and sum(z["delta"]["pair"] for z in hold)>0 and not any(z["veto"] or z["flips"] for z in lv+lh):
        def convert(t):
            if "leaf_value" in t:return float(np.clip(t["leaf_value"],-amp,amp))
            # Learner splits in v.T()-transformed feature space; serialize(..., scaled=True) keeps those thresholds verbatim.
            return (features[t["split_feature"]],float(t["threshold"]),convert(t["left_child"]),convert(t["right_child"]))
        node=convert(tree)
        for i,c,more in reversed([(16,.5,True),(15,.5,False),(0,7.5,True),(1,.5,False),(8,np.log1p(.5),True),(9,np.log1p(4),True)]):
            z=np.zeros((1,30));z[0,i]=c;c=float(v.T(z)[0,i])
            node=(i,c,0.,node) if more else (i,c,node,0.)
        block=v.serialize(node,59,scaled=True)
        raw=m.model_to_string()
        raw=re.sub(r"tree_sizes=.*",lambda z:z.group()+" "+str(len(block)),raw)
        candidate=v.lgb.Booster(model_str=raw.replace("end of trees",block+"end of trees",1))
        tmp=out/"Pairwise-unverified.tmp";v.h.save_with_transforms(candidate,str(tmp),v.tf)
        candidate=v.lgb.Booster(model_file=str(tmp))
        assert candidate.num_trees()==60 and candidate.dump_model()["tree_info"][:59]==m.dump_model()["tree_info"]
        assert tmp.stat().st_size<=110*1024
        for seed in (1326001,1326011):
            a,_=cohort(seed);np.testing.assert_allclose(candidate.predict(v.T(a),num_threads=1),predict(a)+fn(a),rtol=0,atol=1e-12)
        tmp.rename(out/"Pairwise-experimental.bin")
        report.update(accepted=True,sha=v.sha(out/"Pairwise-experimental.bin"))
(out/"pairwise-residual.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
