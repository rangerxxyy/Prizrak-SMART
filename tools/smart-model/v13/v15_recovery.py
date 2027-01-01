"""Experimental recovery calibration; never replace the released model."""
import re
from cohorts import Model, Path, e, np, save, sha, cases, cf
from routes import selected
from maximum import scaled
from residual import gate
from evaluate import run
from v14_leaf import blocks

def main():
    Path("out").mkdir(exist_ok=True)
    base = Model("finalists/clock.bin")
    assert sha(base.path) == "55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9"
    h, original, f = blocks(base.path.read_bytes().decode())
    assert len(original) == 80
    train = [e.groups(s) for s in range(610000,610800,100)]
    x = np.vstack([a for a,_,_ in train])
    rec = np.concatenate([np.array([v.endswith(":recovering") for v in labels]) for _,_,labels in train])
    y = e.h.independent_eval_v41(x)
    p = base.predict(x)
    known = [s for start in (229000,232000,239000,249000,259000,269000,405000) for s in range(start,start+500,100)]
    # Protect non-recovery legacy rows, all other cohorts and counterfactuals.
    protected = []
    for s in known:
        z,_ = e.dataset(s)
        _,_,labels = e.groups(s)
        mask = np.ones(len(z),dtype=bool)
        mask[:len(labels)] = [not v.endswith(":recovering") for v in labels]
        mask |= abs(base.predict(z)-.4)<.08
        protected.extend([z[mask],*[a for a,_ in cases(s).values()],*[a for pair in cf(s+40,1000).values() for a in pair]])
    z = np.vstack(protected)
    models = {"clock":base}
    cols = [0,1,2,3,8,12,14,17,18,24]
    for j,loss in enumerate((.006,.012,.02)):
        gates = [(16,.5,True),(17,.003,False),(18,loss,True),(0,3.5,True)]
        ok = selected(x,gates)
        if (ok & rec).sum()<100: continue
        target = np.where(rec,np.clip(y-p,-.06,.06),0.)
        m = e.lgb.train(dict(objective="regression",learning_rate=1.,num_leaves=8,max_depth=4,min_data_in_leaf=30,num_threads=2,deterministic=True,force_col_wise=True,verbosity=-1),e.lgb.Dataset(e.T(x[ok])[:,cols],target[ok],weight=np.where(rec[ok],1.,8.)),num_boost_round=1)
        tree = m.dump_model()["tree_info"][0]["tree_structure"]
        if "leaf_index" in tree: continue
        eligible = selected(z,gates)
        frozen = set(m.predict(e.T(z[eligible])[:,cols],pred_leaf=True).ravel()) if eligible.any() else set()
        def node(t,scale):
            if "leaf_index" in t:
                return 0. if t["leaf_index"] in frozen else round(float(t["leaf_value"])*scale,7)
            return (cols[t["split_feature"]],float(t["threshold"]),node(t["left_child"],scale),node(t["right_child"],scale))
        for k,scale in enumerate((.25,.5,1.)):
            n = gate(node(tree,scale),[(i,scaled(i,v),b) for i,v,b in gates])
            extra = e.serialize(n,len(original),True)
            extra = re.sub(r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain|shrinkage)=.*\n","",extra)
            b = original+[extra]
            path = Path(f"out/v15-recovery-{j}-{k}.bin")
            path.write_bytes((h+"tree_sizes="+" ".join(str(len(t)) for t in b)+"\n\n"+"".join(b)+"end of trees"+f).encode())
            candidate = Model(path)
            assert blocks(path.read_bytes().decode())[1][:-1] == original
            assert candidate.tf.raw_block == base.tf.raw_block and len(candidate.trees)==81
            models[path.stem] = candidate
    results = run(models,known,False,"clock")
    decisions = {}
    for name,m in models.items():
        if name=="clock": continue
        failures=[]; deltas=[]
        if m.path.stat().st_size>114688: failures.append("size")
        for s in known:
            a,b=results["clock"][str(s)],results[name][str(s)]
            reasons=e.guard(a["legacy"],b["legacy"])
            if b["veto"] or b["flips"]!=a["flips"] or b["counter"]!=a["counter"] or b["scores"]!=a["scores"]: reasons.append("protection")
            data,_=e.dataset(s)
            if np.any((base.predict(data)<.4)!=(m.predict(data)<.4)): reasons.append("threshold")
            if reasons: failures.append(str(s)+":"+",".join(reasons))
            deltas.append(b["legacy"]["recovery"]-a["legacy"]["recovery"])
        decisions[name]={"sha":sha(m.path),"bytes":m.path.stat().st_size,"failures":failures,"recovery_delta":float(np.mean(deltas)),"improved":not failures and np.mean(deltas)<0}
    save("out/v15-recovery.json",{"decisions":decisions,"results":results})
    print(decisions,flush=True)

if __name__=="__main__":
    main()
