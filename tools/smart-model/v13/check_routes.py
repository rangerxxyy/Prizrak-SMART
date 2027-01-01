from statistics import mean

from cohorts import BASE, e, np
from routes_eval import load


def verify(name, start):
    models = load(name)
    results = []
    for s in range(start, start + 500, 100):
        x, calc = e.dataset(s)
        p = models["tv"].predict(x)
        q = models[name].predict(x)
        d, _ = calc(q)
        assert not e.guard(calc(p)[0], d) and not e.guard(calc(BASE.predict(x))[0], d)
        assert np.array_equal(p < 0.4, q < 0.4)
        results.append(d)
    for k, limit in {
        "ndcg": 0.995,
        "pair": 0.98,
        "ood": 0.99,
        "regret": 0.0025,
        "ad": 0.01,
    }.items():
        v = mean(d[k] for d in results)
        print(k, v)
        assert v <= limit if k in ("regret", "ad") else v >= limit


if __name__ == "__main__":
    verify("uplink", 219000)
    verify("volume", 229000)
