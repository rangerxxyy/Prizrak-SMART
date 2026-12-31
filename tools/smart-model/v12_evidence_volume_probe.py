"""Evidence-volume sensitivity probe for SMART v1.2.

Holds each generated network observation fixed while varying only the
connection/evidence count feature. Diagnostic only; no model is trained/exported.
"""
import json,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

model_path=sys.argv[1] if len(sys.argv)>2 else None
out_path=sys.argv[2] if len(sys.argv)>2 else sys.argv[1]
model=v.lgb.Booster(model_file=model_path) if model_path else v.m
counts=np.array([0,1,2,4,8,16,32,64,128,256,512],dtype=float)
cases=("short","cold_history","burst","idle","high_rtt","degraded","udp")
report={"counts":counts.astype(int).tolist(),"cases":{},"diagnostic_only":True}
for ci,case in enumerate(cases):
    x,_=v.cohort(990001+ci,case,n=4000)
    cube=np.repeat(x[None,:,:],len(counts),axis=0)
    cube[:,:,0]=counts[:,None]
    pred=model.predict(v.T(cube.reshape(-1,x.shape[1])),num_threads=1).reshape(len(counts),len(x))
    rows=[]
    for i,count in enumerate(counts):
        delta=pred[i]-pred[0]
        rows.append({"count":int(count),"mean_abs_score_delta":float(np.mean(np.abs(delta))),
                     "p95_abs_score_delta":float(np.quantile(np.abs(delta),.95)),
                     "max_abs_score_delta":float(np.max(np.abs(delta))),
                     "block_rate":float(np.mean(pred[i]<0.4))})
    report["cases"][case]={"sensitivity":rows,
        "max_adjacent_mean_delta":float(max(np.mean(np.abs(np.diff(pred,axis=0)),axis=1)))}
Path(out_path).write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2,allow_nan=False))
