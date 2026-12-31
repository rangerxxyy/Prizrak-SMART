import struct,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

model=v.lgb.Booster(model_file=sys.argv[1])
out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
cases=("short","cold_history","burst","idle","high_rtt","degraded","udp")
xs=[]
for i,case in enumerate(cases):
    x,_=v.cohort(770001+i,case, n=15000)
    xs.append(x)
# Include exact threshold and non-finite boundary probes in the final 5k.
rng=np.random.default_rng(770099)
x=rng.normal(size=(5000,30))
x[:,0]=rng.choice([0,7,8,9,16,32,64,128],5000)
x[:,10]=rng.choice([np.log1p(999),np.log1p(1000),np.log1p(12500),np.log1p(12501)],5000)
xs.append(x)
raw=np.vstack(xs).astype("<f8",copy=False)
pred=model.predict(v.T(raw),num_threads=1).astype("<f8",copy=False)
p=out/"parity_v12_100k.bin"
with p.open("wb") as f:
    f.write(struct.pack("<II",len(raw),raw.shape[1]))
    f.write(raw.tobytes(order="C"))
    f.write(pred.tobytes(order="C"))
print("GO_PARITY_DATA",p,len(raw),raw.shape[1],v.sha(p))
