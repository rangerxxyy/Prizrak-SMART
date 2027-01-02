"""Directed top-route ranking experiment; never promotes a model automatically."""
import re
from cohorts import CLOCK, Model, Path, e, np, save, sha, cases
from evaluate import run
from v14_leaf import blocks
from residual import gate
from maximum import scaled
from cohorts import cf

TRAIN = [611000, 611100, 611200, 611300]
DEV = [612000, 612100, 612200]
VALID = [613000, 613100, 613200, 613300]
TASKS = ("short",)
COLS = [0,1,2,3,8,12,14,15,16,17,18,24]

def failures(a,b):
    reasons = list(e.guard(a["legacy"], b["legacy"]))
    if b["veto"] or any(b["flips"]): reasons.append("veto/threshold")
    if a["counter"] != b["counter"]: reasons.append("counter")
    for task, metrics in a["scores"].items():
        for key, old in metrics.items():
            new = b["scores"][task][key]
            if old is None or new is None:
                if old != new: reasons.append(task+"."+key)
            elif (new > old if key in ("regret","below") else new < old):
                reasons.append(task+"."+key)
    return reasons

def main():
    out = Path("out/v141/joint")
    out.mkdir(parents=True, exist_ok=True)
    h, original, footer = blocks(CLOCK.path.read_text())
    assert len(original) == 80
    models = {"clock": CLOCK}
    for task in TASKS:
        groups = [cases(s, 200)[task] for s in TRAIN]
        x = np.vstack([a for a,y in groups])
        y = np.concatenate([y for a,y in groups]).reshape(-1,25)
        p = CLOCK.predict(x).reshape(-1,25)
        winner, chosen = y.argmax(1), p.argmax(1)
        rows = np.arange(len(y))
        regret = y[rows,winner]-y[rows,chosen]
        target = np.zeros_like(y)
        target[rows,winner] += np.minimum(regret,.08)
        target[rows,chosen] -= np.minimum(regret,.08)
        target = target.ravel()
        target[np.abs(p.ravel()-.4)<.08] = 0
        m = e.lgb.train(dict(objective="regression", learning_rate=1,
            num_leaves=4,max_depth=2,min_data_in_leaf=80,num_threads=2,
            deterministic=True,force_col_wise=True,verbosity=-1),
            e.lgb.Dataset(e.T(x)[:,COLS],target),num_boost_round=1)
        tree = m.dump_model()["tree_info"][0]["tree_structure"]
        if "leaf_value" in tree: continue
        # Fit safety bounds on training-only protection samples.
        protected = []
        for seed in TRAIN:
            z,_ = e.dataset(seed)
            protected.extend([z,*[a for a,y in cases(seed).values()],
                              *[a for pair in cf(seed+40,1000).values() for a in pair]])
        z = np.vstack(protected)
        q = CLOCK.predict(z)
        ids = m.predict(e.T(z)[:,COLS],pred_leaf=True).ravel()
        payload = np.expm1(z[:,8])*1024
        for scale, upper, mode in [(a,b,c) for a in (.05,.2,.5) for b in (16,32,63) for c in ("positive","negative","both")]:
            active = (payload>5)&(payload<=upper)&(z[:,16]>.5)
            bounds = {}
            for leaf in np.unique(ids):
                v = q[active & (ids==leaf)]
                low = max(-.08,float(np.max(.4-v[v>=.4]))+1e-12) if np.any(v>=.4) else -.08
                high = min(.08,float(np.min(.4-v[v<.4]))-1e-12) if np.any(v<.4) else .08
                bounds[int(leaf)] = (min(0.,low),max(0.,high))
            def node(t):
                if "leaf_value" in t:
                    v = float(t["leaf_value"])*scale
                    if (mode=="positive" and v<0) or (mode=="negative" and v>0): return 0.
                    return float(np.clip(v,*bounds.get(t["leaf_index"],(0.,0.))))
                return (COLS[t["split_feature"]],float(t["threshold"]),
                        node(t["left_child"]),node(t["right_child"]))
            extra = e.serialize(gate(node(tree), [(8,scaled(8,np.log1p(5/1024)),True),(8,scaled(8,np.log1p(upper/1024)),False),(16,scaled(16,.5),True)]),80,True)
            extra = re.sub(r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain)=.*\n","",extra)
            trees = original+[extra]
            key = f"{task}-{scale}-{upper}-{mode}"
            path = out/(key+".bin")
            path.write_bytes((h+"tree_sizes="+" ".join(str(len(t.encode())) for t in trees)+"\n\n"+"".join(trees)+"end of trees"+footer).encode())
            model = Model(path)
            assert blocks(path.read_text())[1][:80] == original
            assert model.tf.raw_block == CLOCK.tf.raw_block
            if path.stat().st_size <= 131072: models[key] = model
    dev = run(models,DEV,reference="clock",reference_model=CLOCK)
    decisions = {}
    for key in models:
        if key == "clock": continue
        reasons = {str(s):failures(dev["clock"][str(s)],dev[key][str(s)]) for s in DEV}
        gain = float(np.mean([dev["clock"][str(s)]["scores"][t]["regret"]-dev[key][str(s)]["scores"][t]["regret"] for s in DEV for t in TASKS]))
        decisions[key] = {"gain":gain,"failures":reasons,"sha":sha(models[key].path)}
    eligible = [k for k,d in decisions.items() if d["gain"]>0 and not any(d["failures"].values())]
    report = {"development":decisions,"validation":None}
    if eligible:
        best = max(eligible,key=lambda k:decisions[k]["gain"])
        val = run({"clock":CLOCK,best:models[best]},VALID,reference="clock",reference_model=CLOCK)
        report["validation"] = {"candidate":best,"failures":{str(s):failures(val["clock"][str(s)],val[best][str(s)]) for s in VALID},"metrics":val}
    save(out/"report.json",report)
    print(report["development"],flush=True)

if __name__ == "__main__":
    main()
