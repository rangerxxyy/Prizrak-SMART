"""Directed top-route ranking experiment; never promotes a model automatically."""
import re
from cohorts import CLOCK, Model, Path, e, np, save, sha, cases
from evaluate import run
from v14_leaf import blocks
from residual import gate
from maximum import scaled
from cohorts import cf
from scipy.optimize import linprog

TRAIN = [614000, 614100, 614200, 614300]
DEV = [615000, 615100, 615200]
VALID = [616000, 616100, 616200, 616300]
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
    out = Path("out/v141/lp")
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
        for scale, upper in [(a,b) for a in (.001,.005,.02,.08) for b in (16,32,63)]:
            active = (payload>5)&(payload<=upper)&(z[:,16]>.5)
            bounds = {}
            for leaf in np.unique(ids):
                v = q[active & (ids==leaf)]
                low = max(-.08,float(np.max(.4-v[v>=.4]))+1e-12) if np.any(v>=.4) else -.08
                high = min(.08,float(np.min(.4-v[v<.4]))-1e-12) if np.any(v<.4) else .08
                bounds[int(leaf)] = (min(0.,low),max(0.,high))
            n = int(ids.max())+1
            def design(a):
                ix = m.predict(e.T(a)[:,COLS],pred_leaf=True).ravel()
                vol = np.expm1(a[:,8])*1024
                return np.eye(n)[ix]*((vol>5)&(vol<=upper)&(a[:,16]>.5))[:,None]
            A, B, E = [], [], []
            objective = np.zeros(n)
            for seed in TRAIN:
                for name,(a,truth) in cases(seed,200).items():
                    d = design(a).reshape(-1,25,n)
                    pred = CLOCK.predict(a).reshape(-1,25)
                    truth = truth.reshape(-1,25)
                    i,j = np.triu_indices(25,1)
                    delta = pred[:,i]-pred[:,j]
                    actual = truth[:,i]-truth[:,j]
                    diff = d[:,i]-d[:,j]
                    # Preserve every correctly ordered pair, including all non-target cohorts.
                    good = (delta*actual>0) if name==task else (delta!=0)
                    A.extend((-np.sign(delta)[...,None]*diff)[good])
                    B.extend(np.maximum(0,np.abs(delta[good])-1e-12))
                    if name==task:
                        w = truth.argmax(1); c = pred.argmax(1); r = np.arange(len(w))
                        objective -= ((d[r,w]-d[r,c])*(truth[r,w]-truth[r,c])[:,None]).sum(0)
                for a,b in cf(seed+40,1000).values():
                    E.extend(design(a)-design(b))
            # Compress identical linear constraints to their tightest bound.
            tight = {}
            for a,b in zip(A,B):
                k=tuple(a)
                if any(k): tight[k]=min(tight.get(k,float("inf")),b)
            eq = sorted(set(tuple(a) for a in E if np.any(a)))
            opt = linprog(objective,A_ub=np.array(list(tight)) if tight else None,
                b_ub=list(tight.values()) if tight else None,
                A_eq=np.array(eq) if eq else None,b_eq=np.zeros(len(eq)) if eq else None,
                bounds=[(max(-scale,bounds[i][0]),min(scale,bounds[i][1])) for i in range(n)],method="highs")
            if not opt.success: continue
            print("LP",upper,scale,opt.fun,opt.x.tolist(),flush=True)
            def node(t):
                if "leaf_value" in t: return float(opt.x[t["leaf_index"]])
                return (COLS[t["split_feature"]],float(t["threshold"]),
                        node(t["left_child"]),node(t["right_child"]))
            extra = e.serialize(gate(node(tree), [(8,scaled(8,np.log1p(5/1024)),True),(8,scaled(8,np.log1p(upper/1024)),False),(16,scaled(16,.5),True)]),80,True)
            extra = re.sub(r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain)=.*\n","",extra)
            trees = original+[extra]
            key = f"{task}-{scale}-{upper}"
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
