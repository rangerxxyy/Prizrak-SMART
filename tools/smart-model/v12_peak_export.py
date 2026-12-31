import json,re,sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out=Path(sys.argv[1])
r=json.loads((out/"peak-probe.json").read_text())
w=r.get("quantized_selected")
if not w or not r.get("fresh_target_pass") or any(t["veto"] or t["flips"] for t in r.get("fresh_legacy",[])):
    print("PRMC export skipped: validation veto")
    sys.exit(0)
base=out/"Candidate.bin"
m=v.lgb.Booster(model_file=str(base))
assert m.num_trees()==58
steps=w["steps"]
cuts=np.linspace(np.log1p(w["lo"]),np.log1p(w["hi"]),steps+1)[1:]
weights=np.arange(steps+1)*w["amp"]/steps
gates=[(16,.5,True),(15,.5,False),(1,.5,False),(0,8.,True),(17,.002,False),(18,.002,False),(3,np.log1p(140),False),(8,np.log1p(.25),False),(8,np.log1p(4/1024),True),(24,np.log1p(2),True)]
# Exact >= lower gates represented by predecessor float.
gates[3]=(0,7.5,True) # success counter is integer; midpoint survives normalization
gates[8]=(8,np.nextafter(np.log1p(4/1024),-np.inf),True)
def split(a,b):
    if b-a==1:return float(weights[a])
    j=(a+b)//2
    return (10,float(cuts[j-1]),split(a,j),split(j,b))
node=split(0,len(weights))
for i,c,more in reversed(gates):
    node=(i,c,0.,node) if more else (i,c,node,0.)
block=v.serialize(node,58)
s=m.model_to_string()
s=re.sub(r"tree_sizes=.*",lambda z:z.group()+" "+str(len(block)),s)
s=s.replace("end of trees",block+"end of trees",1)
candidate=v.lgb.Booster(model_str=s)
f=out/"PRMC-unverified.tmp"
v.h.save_with_transforms(candidate,str(f),v.tf)
candidate=v.lgb.Booster(model_file=str(f))
assert candidate.num_trees()==59
assert candidate.dump_model()["tree_info"][:58]==m.dump_model()["tree_info"]
assert f.stat().st_size<=110*1024
for i,case in enumerate(("short","cold_history","burst","idle","high_rtt","degraded","udp")):
    x,y=v.cohort(682001+i,case)
    gate=(x[:,16]>.5)&(x[:,15]<=.5)&(x[:,1]<=.5)&(x[:,0]>=8)&(x[:,17]<=.002)&(x[:,18]<=.002)&(x[:,3]<=np.log1p(140))&(x[:,8]<=np.log1p(.25))&(x[:,8]>=np.log1p(4/1024))&(x[:,24]>np.log1p(2))
    z=np.clip((x[:,10]-np.log1p(w["lo"]))/(np.log1p(w["hi"])-np.log1p(w["lo"])),0,1)
    a=m.predict(v.T(x),num_threads=1)
    expected=a+gate*w["amp"]*np.floor(z*steps)/steps
    b=candidate.predict(v.T(x),num_threads=1)
    bad=np.flatnonzero(np.abs(b-expected)>1e-12)
    if len(bad):
        for j in bad[:10]:
            raw=x[j]
            scaled=v.T(x[j:j+1])[0]
            print("PARITY_DIAGNOSTIC",case,int(j),"expected residual",float(expected[j]-a[j]),"actual residual",float(b[j]-a[j]),"gates",[(k,float(raw[k]),float(c),float(scaled[k]),bool((raw[k]>c)==more)) for k,c,more in gates],"peak",float(raw[10]),"scaled peak",float(scaled[10]),"leaf",candidate.predict(v.T(x[j:j+1]),pred_leaf=True)[0,-1])
    np.testing.assert_allclose(b,expected,rtol=0,atol=1e-12)
    assert not np.any((a<.4)!=(b<.4))
    if case in ("idle","high_rtt","degraded","udp"):np.testing.assert_array_equal(a,b)
    else:
        aa,bb=v.ranking(a,y),v.ranking(b,y)
        assert all((bb[k].mean()-aa[k].mean())*sign>=-1e-12 for k,sign in (("ndcg",1),("pair",1),("regret",-1)))
f.rename(out/"PRMC-experimental.bin")
f=out/"PRMC-experimental.bin"
print("PRMC experimental export",v.sha(f),f.stat().st_size,"bytes; 175000 synthetic parity rows; not release eligible")
