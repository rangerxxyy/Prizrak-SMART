from cohorts import cases, cf, save
from special import cold, e, export, gate, local, np, scaled, sha
from special_eval import known

train = cf(317000, 10000)


def make(task):
    x, z = train[task]
    delta = local.predict(z) - local.predict(x)
    if task == "age":
        value = -np.median(delta)
        g = [(14, np.log1p(3600), True)]
    else:
        value = -np.median(delta[delta < 0])
        g = [(0, 159.5, True)]
    g.extend(
        [
            (8, np.log1p(0.249), True),
            (17, 0.002, False),
            (1, 0.5, False),
            (16, 0.5, True),
        ]
    )
    return gate(round(float(value), 6), [(i, scaled(i, v), b) for i, v, b in g])


res = {}
for task in ("age", "evidence"):
    m = export(task, [cold(), make(task)])
    r = {"hash": sha(m.path), "size": m.path.stat().st_size, "guard": [], "changes": {}}
    res[task] = r
    for s in known:
        x, c = e.dataset(s)
        a, b = [t.predict(x) for t in (local, m)]
        if e.guard(c(a)[0], c(b)[0]) or np.any((a < 0.4) != (b < 0.4)):
            r["guard"].append(s)
        for n, (z, y) in cases(s).items():
            if n == "cold":
                continue
            old, new = [e.ranking(t.predict(z), y) for t in (local, m)]
            for k in old:
                d = (new[k].mean() - old[k].mean()) * (-1 if k == "regret" else 1)
                if d:
                    r["changes"].setdefault(n + "." + k, []).append(d)
        z, w = cf(s + 40, 1000)[task]
        r.setdefault("cf", []).append(
            [
                [abs(d).mean(), (d < 0).mean(), (d > 0).mean()]
                for d in [t.predict(w) - t.predict(z) for t in (local, m)]
            ]
        )
    print(
        task,
        r["size"],
        len(r["guard"]),
        [k for k, v in r["changes"].items() if min(v) < 0],
        np.mean(r["cf"], 0),
        flush=True,
    )
    save("special-sensitivity.json", res)
