"""Development-only residual search; no release or holdout claims."""
from cohorts import Model, Path, e, np, save, sha
from routes import train_data, utility, selected
from maximum import compact, scaled
from residual import gate
from evaluate import run

def main():
    Path("out").mkdir(exist_ok=True)
    base = Model("finalists/local.bin")
    assert sha(base.path) == "9ab65a79ee96807b66fec265dcd2f1b9388dad175d3fa77bbc5073c34797ac3e"
    x = train_data()
    p = base.predict(x)
    y = utility(x)
    cols = [0, 1, 2, 3, 10, 17, 18, 22]
    gates = [(16, 0.5, True), (15, 0.5, False), (18, 0.025, True)]
    ok = selected(x, gates) & (p >= 0.4)
    assert ok.sum() >= 100
    # Pairwise residual targets within matched route groups.
    pg, yg = p.reshape(-1,25), y.reshape(-1,25)
    dy = yg[:,:,None] - yg[:,None,:]
    dp = pg[:,:,None] - pg[:,None,:]
    active = (np.abs(dy) > 0.04) & (dy*dp <= 0)
    target = np.clip((np.where(active, 0.35*dy-dp, 0).sum(2) /
                      np.maximum(1, active.sum(2))).ravel(), -0.08, 0.08)
    m = e.lgb.train(dict(objective="regression", learning_rate=0.25,
        num_leaves=6, max_depth=3, min_data_in_leaf=30, num_threads=2,
        deterministic=True, force_col_wise=True, verbosity=-1),
        e.lgb.Dataset(e.T(x[ok])[:, cols], target[ok]), num_boost_round=1)
    def node(t, scale):
        if "leaf_value" in t:
            return round(float(t["leaf_value"])*scale, 7)
        return (cols[t["split_feature"]], float(t["threshold"]),
                node(t["left_child"], scale), node(t["right_child"], scale))
    # Constrain each residual leaf using all known development and regression inputs.
    from cohorts import cases, cf
    known = [232000,232100,232200,232300,232400] + [
        s for start in (229000,239000,249000,259000,269000)
        for s in range(start,start+500,100)]
    blocks = [x]
    for s in known:
        z,_ = e.dataset(s)
        blocks.extend([z, *[a for a,y in cases(s).values()],
                       *[a for pair in cf(s+40,1000).values() for a in pair]])
    z = np.vstack(blocks)
    q = base.predict(z)
    eligible = selected(z,gates)
    leaf = m.predict(e.T(z[eligible])[:,cols], pred_leaf=True).ravel()
    scores = q[eligible]
    for j in range(m.num_model_per_iteration() * m.dump_model()["tree_info"][0]["num_leaves"]):
        v = scores[leaf == j]
        lo = max(-0.08, float(np.max(0.400001-v[v>=0.4]))) if np.any(v>=0.4) else -0.08
        hi = min(0.08, float(np.min(0.399999-v[v<0.4]))) if np.any(v<0.4) else 0.08
        lo, hi = min(lo,0.0), max(hi,0.0)
        m.set_leaf_output(0,j,float(np.clip(m.get_leaf_output(0,j),lo,hi)))
    models = {"local": base}
    for i, scale in enumerate((0.125, 0.25, 0.5, 1.0)):
        n = gate(node(m.dump_model()["tree_info"][0]["tree_structure"], scale),
                 [(j, scaled(j, c), b) for j,c,b in gates])
        models[f"candidate{i}"] = compact(f"v14-{i}", [n], base)
    seeds = [232000, 232100, 232200, 232300, 232400]
    results = run(models, seeds, False, "local")
    decisions = {}
    for name, model in models.items():
        if name == "local":
            continue
        failures = []
        if model.path.stat().st_size > 112640:
            failures.append("size")
        for s in map(str, seeds):
            a, b = results["local"][s], results[name][s]
            if b["veto"] or any(b["flips"]) or e.guard(a["legacy"], b["legacy"]):
                failures.append(s + ": guard")
            if b["legacy"]["ad"] > a["legacy"]["ad"] or b["legacy"]["regret"] > a["legacy"]["regret"]:
                failures.append(s + ": regret")
            for cohort, old in a["scores"].items():
                new = b["scores"][cohort]
                for metric in ("ndcg", "pair", "regret", "below"):
                    if old.get(metric) is None or new.get(metric) is None:
                        continue
                    if (new[metric] > old[metric] + 1e-12 if metric in ("regret", "below") else new[metric] < old[metric] - 1e-12):
                        failures.append(s + ": " + cohort + "." + metric)
            if b["counter"] != a["counter"]:
                failures.append(s + ": counter change")
        decisions[name] = {"ad_delta": [results[name][str(s)]["legacy"]["ad"] - results["local"][str(s)]["legacy"]["ad"] for s in seeds], "sha": sha(model.path), "bytes": model.path.stat().st_size,
                           "failures": failures, "development_pass": not failures}
    save("out/v14-development.json", {"results": results, "decisions": decisions})
    print(decisions, flush=True)

if __name__ == "__main__":
    main()
