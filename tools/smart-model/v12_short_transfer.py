"""v1.2 experiment: frozen v1.1 + bounded short-transfer residual.
Run: python tools/smart-model/v12_short_transfer.py NEW_OUTPUT_DIRECTORY
No production files are modified. Synthetic evidence only.
"""
import json
import sys
import re
from pathlib import Path
import numpy as np
from evolution import T, h, lgb, root, sha, serialize, dataset, ranking, guard

base = root / "balanced/final/Balanced.bin"
assert sha(base) == "fb9c206e46cd71e6b7e898f641819b2add7056623af59dbcf1e6fa63ed977ae4"
m = lgb.Booster(model_file=str(base))
assert m.num_trees() == 57
tf = h.parse_transforms(str(base))

def predict(x):
    return m.predict(T(x), num_threads=3)

# Restrict correction to healthy TCP, 4–64 KiB, download-dominant,
# observed duration, adequate success evidence. No claim of identifying application.
gates = [(16,.5,True),(15,.5,False),(1,.5,False),(0,7.5,True),
         (17,.002,False),(18,.002,False),(2,np.log1p(100),False),
         (3,np.log1p(140),False),(8,np.log1p(4/1024),True),
         (8,np.log1p(64/1024),False),(12,0.,True),
         (12,np.log1p(10/60),False),(23,0.,False)]
base_gates = tuple(gates)
cuts = np.log1p(np.array([.025,.05,.1,.2,.4,.8,1.6,3.2])/60)
def active(x):
    ok = np.ones(len(x),dtype=bool)
    for i,c,more in gates:
        ok &= ((x[:,i]>c)==more)
    return ok

def cohort(seed,case,n=25000):
    r=np.random.default_rng(seed)
    x=np.zeros((n,30))
    x[:,16]=1
    x[:,0]=r.integers(8,400,n)
    size=np.repeat(r.uniform(5,63,n//25),25)
    rate=np.exp(r.uniform(np.log(12.5),np.log(12500),n))
    rtt=r.uniform(10,95,n)
    conn=rtt*r.uniform(.6,1.3,n)
    up=size*r.uniform(.01,.1,n)
    duration=conn/1000+size/rate
    peak=rate*r.uniform(1,3,n)
    hist=np.zeros(n) if case=="cold_history" else r.uniform(1000,20000,n)
    if case=="burst": peak*=20
    if case=="idle": size*=.01
    if case=="high_rtt": rtt+=200
    if case=="degraded": x[:,17]=.08
    if case=="udp": x[:,15]=1; x[:,16]=0
    x[:,[2,3,4,8,10,11,12,24]]=np.log1p(np.column_stack(
        [conn,rtt,up/1024,size/1024,peak,hist,duration/60,
         (up+size)*60/1024/duration]))
    x[:,23]=-up/size
    return x,1/(1+duration/.2)

def node(weights):
    def split(a,b):
        if b-a==1: return float(weights[a])
        j=(a+b)//2
        return (12,float(cuts[j-1]),split(a,j),split(j,b))
    t=split(0,len(weights))
    for i,c,more in reversed(gates):
        t=(i,c,0.,t) if more else (i,c,t,0.)
    return t

def evaluate(weights,seed):
    report={}
    for j,case in enumerate(("short","cold_history","burst","idle","high_rtt","degraded","udp")):
        x,y=cohort(seed+j,case)
        p=predict(x)
        q=p+active(x)*weights[np.searchsorted(cuts,x[:,12],side="left")]
        report[case]={"base":{k:float(v.mean()) for k,v in ranking(p,y).items()},
                      "candidate":{k:float(v.mean()) for k,v in ranking(q,y).items()},
                      "changed":int(np.sum(p!=q)),
                      "block_flips":int(np.sum((p<.4)!=(q<.4)))}
    return report

def acceptable(d):
    for case,v in d.items():
        if v["block_flips"]: return False
        if case in ("idle","high_rtt","degraded","udp") and v["changed"]: return False
        for k,sign in (("pair",1),("ndcg",1),("regret",-1)):
            if sign*(v["candidate"][k]-v["base"][k]) < -1e-12: return False
    return True

def legacy_check(w,seeds):
    result=[]
    for seed in seeds:
        x,fn=dataset(seed); p=predict(x)
        q=p+active(x)*w[np.searchsorted(cuts,x[:,12],side="left")]
        a,_=fn(p); b,_=fn(q)
        result.append({"seed":seed,"veto":guard(a,b),
                       "flips":int(np.sum((p<.4)!=(q<.4))),
                       "changed":int(np.sum(p!=q)),
                       "delta":{k:b[k]-a[k] for k in ("pair","ndcg","regret","ad","ood","rho")}})
    return result

def main():
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=False)
    trials=[]
    # Validation only: bounded monotone completion-time residual.
    global gates
    configurations = {"base": [], "density": [(24,np.log1p(.5),True)], "density_strict": [(24,np.log1p(2),True)], "low_rtt": [(3,np.log1p(75),False)], "density_low_rtt": [(24,np.log1p(.5),True),(3,np.log1p(75),False)]}
    for name,extra in configurations.items():
      gates=list(base_gates)+extra
      for amplitude in (.0025,.005,.01,.02,.04,.06,.08,.12):
        w=np.linspace(amplitude,0,len(cuts)+1)
        d=evaluate(w,120001)
        legacy=legacy_check(w,(181001,181011,181021))
        d["legacy_validation"]=legacy
        trials.append((w,d,acceptable({k:v for k,v in d.items() if k!="legacy_validation"}) and not any(v["veto"] or v["flips"] for v in legacy),name))
    valid=[t for t in trials if t[2] and t[1]["short"]["changed"]]
    report={"baseline_sha":sha(base),"validation":[{"weights":w.tolist(),"metrics":d,"pass":ok,"gate":name} for w,d,ok,name in trials]}
    if valid:
        w,_,_,name=max(valid,key=lambda t:t[1]["short"]["candidate"]["pair"])
        gates=list(base_gates)+configurations[name]
        report["selected_gate"]=name
        report["holdout"]=evaluate(w,2940001)
        report["legacy"]=[]
        ok=acceptable(report["holdout"])
        for seed in (2910031,2910041,2910051,2910061,2910071):
            x,fn=dataset(seed); p=predict(x)
            q=p+active(x)*w[np.searchsorted(cuts,x[:,12],side="left")]
            a,_=fn(p); b,_=fn(q); veto=guard(a,b)
            report["legacy"].append({"seed":seed,"veto":veto})
            ok &= not veto and not np.any((p<.4)!=(q<.4))
        if ok:
            text=m.model_to_string()
            block=serialize(node(w),57)
            text=re.sub(r"tree_sizes=.*",lambda z:z.group()+" "+str(len(block)),text)
            text=text.replace("end of trees",block+"end of trees",1)
            candidate=lgb.Booster(model_str=text)
            f=out/"Candidate.bin"; h.save_with_transforms(candidate,str(f),tf)
            candidate=lgb.Booster(model_file=str(f))
            assert candidate.num_trees()==58
            x=np.vstack([cohort(950001+i,"short")[0] for i in range(4)])
            expected=predict(x)+active(x)*w[np.searchsorted(cuts,x[:,12],side="left")]
            np.testing.assert_array_equal(candidate.predict(T(x),num_threads=3).view("u8"),expected.view("u8"))
            report["candidate_sha"]=sha(f)
        report["synthetic_gate_pass"]=bool(ok)
    report["release_eligible"]=False
    report["remaining"]="Independent physical tests, Go parity, ARM64 benchmarks required."
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__": main()
