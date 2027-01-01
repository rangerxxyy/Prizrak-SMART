"""Fixed-topology pairwise optimization with conservative sampled safety bounds."""
from cohorts import Model, Path, e, np, save, sha, cases, cf
from routes import train_data, utility
from evaluate import run
from scipy import sparse
from scipy.optimize import lsq_linear
import re

def main():
    Path("out").mkdir(exist_ok=True)
    base = Model("finalists/local.bin")
    assert sha(base.path) == "9ab65a79ee96807b66fec265dcd2f1b9388dad175d3fa77bbc5073c34797ac3e"
    x = train_data()
    p, y = base.predict(x), utility(x)
    a = np.arange(len(x))
    b = a//25*25 + (a%25+7)%25
    dy, dp = y[a]-y[b], p[a]-p[b]
    wrong = (np.abs(dy)>0.04) & (dy*dp<=0)
    correct = (dy*dp>0) & (np.abs(dp)<0.08)
    keep = wrong | correct
    A = base.matrix(x)
    D = A[a[keep]]-A[b[keep]]
    target = np.where(wrong[keep],np.clip(0.35*dy[keep]-dp[keep],-0.1,0.1),0.0)
    protect = correct[keep]
    # Restrict to leaves in the existing route-calibration trees.
    ids = np.arange(base.offset[68],base.offset[73])
    D = D[:,ids]
    known = [s for start in (229000,232000,239000,249000,259000,269000)
             for s in range(start,start+500,100)]
    # Freeze leaves touched by near-threshold or counterfactual samples.
    frozen = np.zeros(len(ids),dtype=bool)
    for s in known:
        z,_ = e.dataset(s)
        z = np.vstack([z,*[a for a,y in cases(s).values()],
                       *[a for pair in cf(s+40,1000).values() for a in pair]])
        q = base.predict(z)
        critical = np.abs(q-0.4)<0.06
        critical[len(z)-34000:] = True
        # Protect all low-score routes and near ties in the legacy groups.
        critical |= q < 0.46
        frozen |= np.asarray(base.matrix(z[critical])[:,ids].sum(0)).ravel()>0
    free = np.flatnonzero(~frozen)
    print("free leaves",len(free),flush=True)
    if not len(free):
        save("out/v14-leaf.json",{"status":"no feasible free leaves"})
        return
    D = D[:,free]
    fits=[]
    for penalty in (2,8,32,128):
        w=np.where(protect,penalty,1.0)
        fits.append(lsq_linear(sparse.vstack([D.multiply(w[:,None]), sparse.eye(len(free))*16]).tocsr(),
                     np.r_[target*w,np.zeros(len(free))],bounds=(-0.01,0.01),lsmr_tol="auto").x)
    raw = base.path.read_text()
    header, rest = raw.split("tree_sizes=",1)
    trees, footer = rest.split("end of trees",1)
    blocks = ["Tree="+t for t in trees.split("Tree=")[1:]]
    models={"local":base}
    for k,(fit,scale) in enumerate((fit,scale) for fit in fits for scale in (0.25,0.5,0.75,1.0)):
        delta = np.zeros(base.offset[-1])
        delta[ids[free]] = fit*scale
        out=[]
        for i,block in enumerate(blocks):
            d=delta[base.offset[i]:base.offset[i+1]]
            def change(m):
                values=m[1].split()
                assert len(values)==len(d)
                return "leaf_value="+" ".join(v if dv==0 else format(float(v)+float(dv),".10g") for v,dv in zip(values,d))
            out.append(re.sub(r"(?m)^leaf_value=(.*)$",change,block))
        path=Path(f"out/v14-leaf-{k}.bin")
        path.write_text(header+"tree_sizes="+" ".join(str(len(t)) for t in out)+"\n\n"+"".join(out)+"end of trees"+footer)
        models[str(k)]=Model(path)
        assert len(models[str(k)].trees)==79 and models[str(k)].tf.raw_block==base.tf.raw_block
    result=run(models,known,False,"local")
    decisions={}
    for k,m in models.items():
        if k=="local": continue
        failures=[]
        if m.path.stat().st_size>112640: failures.append("size")
        for s in map(str,known):
            a,b=result["local"][s],result[k][s]
            reasons=[]
            if b["veto"]: reasons.append("veto")
            if any(b["flips"]): reasons.append("threshold")
            reasons.extend("guard_"+v for v in e.guard(a["legacy"],b["legacy"]))
            if b["counter"]!=a["counter"]: reasons.append("counter")
            if b["scores"]!=a["scores"]: reasons.append("cohort")
            if b["legacy"]["ad"]>a["legacy"]["ad"]: reasons.append("ad")
            if b["legacy"]["regret"]>a["legacy"]["regret"]: reasons.append("regret")
            if reasons: failures.append(s+":"+",".join(reasons))
        decisions[k]={"sha":sha(m.path),"bytes":m.path.stat().st_size,"failures":failures,
                      "ad_delta":[result[k][str(s)]["legacy"]["ad"]-result["local"][str(s)]["legacy"]["ad"] for s in known]}
    save("out/v14-leaf.json",{"decisions":decisions,"results":result})
    print(decisions,flush=True)
    from collections import Counter
    for k,d in decisions.items():
        print("diagnostic",k,dict(Counter(r for s in d["failures"] for r in s.split(":")[-1].split(","))),flush=True)
if __name__=="__main__":
    main()
