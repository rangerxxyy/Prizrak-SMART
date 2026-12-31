"""Independent diagnostic: matched transfers, peak noise, gate boundaries.
No training or candidate selection. Run against frozen v1.1 and optional candidate.
"""
import json
import sys
import numpy as np
from scipy.stats import spearmanr
import v12_short_transfer as v

def vectors(size, rtt, rates, peak_factor=1., history=0.):
    rates=np.asarray(rates,dtype=float)
    n=len(rates)
    x=np.zeros((n,30))
    x[:,0]=30
    x[:,16]=1
    up=size*.03
    duration=rtt/1000+size/rates
    for i,z in {2:rtt,3:rtt,4:up/1024,8:size/1024,10:rates*peak_factor,
                11:history,12:duration/60,24:(size+up)*60/1024/duration}.items():
        x[:,i]=np.log1p(z)
    x[:,23]=-.03
    return x

def audit(predict):
    results=[]
    rates=np.geomspace(12.5,12500,40)
    for size in (4,8,16,32,63,64,65,128,256):
        for rtt in (15,60,139,141,250):
            for hist in (0,8000):
                x=vectors(size,rtt,rates,history=hist)
                p=predict(x)
                burst=x.copy()
                burst[:,10]=np.log1p(rates*20)
                q=predict(burst)
                rho=float(spearmanr(rates,p).statistic) if np.ptp(p)>0 else None
                results.append(dict(size=size,rtt=rtt,history=hist,rho=rho,
                    inversions=int(np.sum(np.diff(p)<-1e-12)),
                    peak_noise_mean=float(np.mean(abs(q-p))),
                    peak_noise_max=float(np.max(abs(q-p))),
                    block_flips=int(np.sum((p<.4)!=(q<.4)))))
    boundaries=[]
    for threshold in (4,64):
        for rtt in (15,60,139):
            a=predict(vectors(threshold-1e-5,rtt,rates,history=8000))
            b=predict(vectors(threshold+1e-5,rtt,rates,history=8000))
            boundaries.append(dict(size=threshold,rtt=rtt,max_jump=float(np.max(abs(b-a)))))
    return dict(ladders=results,boundaries=boundaries)

if __name__=="__main__":
    result={"baseline":audit(v.predict)}
    if len(sys.argv)>2:
        model=v.lgb.Booster(model_file=sys.argv[2])
        result["candidate"]=audit(lambda x:model.predict(v.T(x),num_threads=3))
    with open(sys.argv[1],"w") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for name,r in result.items():
        print(name,"ladders",len(r["ladders"]),
              "inversions",sum(x["inversions"] for x in r["ladders"]),
              "max_peak_noise",max(x["peak_noise_max"] for x in r["ladders"]),
              "max_boundary_jump",max(x["max_jump"] for x in r["boundaries"]))
