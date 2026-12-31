"""History trust and route-regime shift probe for SMART v1.2.

Measures how much historical throughput can influence a score when current
network evidence is held constant. Diagnostic only: it does not train/export.
"""
import json,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

model_path=sys.argv[1] if len(sys.argv)>2 else None\nout_path=sys.argv[2] if len(sys.argv)>2 else sys.argv[1]\nm=v.lgb.Booster(model_file=model_path) if model_path else v.m
levels=np.array([0,1,2,4,8,16,32,64,128,256,512,1024,4096,16384],dtype=float)
cases=("short","cold_history","burst","high_rtt","degraded","udp")
report={"history_levels":levels.tolist(),"cases":{},"diagnostic_only":True}
for ci,case in enumerate(cases):
    x,_=v.cohort(880001+ci,case,n=5000)
    # Replicate each exact present-time observation; alter only history slot 11.
    cube=np.repeat(x[None,:,:],len(levels),axis=0)
    cube[:,:,11]=np.log1p(levels)[:,None]
    flat=cube.reshape(-1,x.shape[1])
    pred=m.predict(v.T(flat),num_threads=1).reshape(len(levels),len(x))
    base=pred[0]
    rows=[]
    for i,level in enumerate(levels):
        d=pred[i]-base
        rows.append({"history":int(level),"mean_abs_delta":float(np.mean(np.abs(d))),
                     "p95_abs_delta":float(np.quantile(np.abs(d),.95)),
                     "max_abs_delta":float(np.max(np.abs(d))),
                     "rank_flip_vs_no_history":int(np.sum((base[:,None]-base[None,:])*(pred[i,:,None]-pred[i,None,:])<0)) if len(x)<=1000 else None})
    # Regime-shift probe: historical throughput is deliberately stale/opposite.
    stale=x.copy()
    stale[:,11]=np.log1p(16384)
    nohist=x.copy()
    nohist[:,11]=0
    p_stale=m.predict(v.T(stale),num_threads=1)
    p_zero=m.predict(v.T(nohist),num_threads=1)
    report["cases"][case]={"levels":rows,
        "stale_history_mean_abs_delta":float(np.mean(np.abs(p_stale-p_zero))),
        "stale_history_p99_delta":float(np.quantile(np.abs(p_stale-p_zero),.99))}
Path(out_path).write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
