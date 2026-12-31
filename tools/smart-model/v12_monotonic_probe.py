import json,sys
from pathlib import Path
import numpy as np
from v12_counterfactual import vectors
import v12_short_transfer as v

def audit(predict):
    rows=[]
    rates=np.geomspace(12.5,12500,40)
    for size in (4,8,16,32,63,64,65,128,256):
        for rtt in (15,60,139,141,250):
            for hist in (0,8000):
                x=vectors(size,rtt,rates,history=hist)
                p=predict(x)
                for j in np.flatnonzero(np.diff(p)<-1e-12):
                    a,b=x[j:j+2]
                    # Exact Shapley attribution for three changing features.
                    ids=(10,12,24)
                    z=np.tile(a,(8,1))
                    for mask in range(8):
                        for k,i in enumerate(ids):
                            if mask & (1<<k): z[mask,i]=b[i]
                    q=predict(z)
                    phi=[]
                    for k in range(3):
                        bit=1<<k
                        phi.append(sum((q[m|bit]-q[m])*([1/3,1/6,1/3][m.bit_count()]) for m in range(8) if not m&bit))
                    assert abs(sum(phi)-(p[j+1]-p[j]))<1e-9
                    rows.append(dict(size=size,rtt=rtt,history=hist,rate_before=float(rates[j]),rate_after=float(rates[j+1]),drop=float(p[j]-p[j+1]),peak=phi[0],duration=phi[1],density=phi[2]))
    return rows

if __name__=="__main__":
    models={"baseline":v.predict}
    if len(sys.argv)>2:
        m=v.lgb.Booster(model_file=sys.argv[2])
        models["candidate"]=lambda x:m.predict(v.T(x),num_threads=1)
    report={}
    for name,p in models.items():
        rows=audit(p)
        report[name]=rows
        print(name,"inversions",len(rows),"total_drop",sum(r["drop"] for r in rows))
        for key in ("peak","duration","density"):
            print(key,"negative_attribution",sum(min(0,r[key]) for r in rows))
        print("worst",sorted(rows,key=lambda r:r["drop"],reverse=True)[:5])
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
