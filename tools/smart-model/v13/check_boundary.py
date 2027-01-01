"""Run independent checks on the sealed boundary models."""

from boundary_eval import load
from bounded import sweep
from cohorts import Model, Path, json, sha
from evaluate import run


def check():
    models = load()
    for name, h in json.loads(Path("tv-freeze.json").read_text()).items():
        m = Model("finalists/" + name + ".bin")
        assert sha(m.path) == h
        models[name] = m
    metrics = run(models, [189000, 189100, 189200])
    for s in (189000, 189100, 189200):
        r = sweep(models, s + 80)
        for k in models:
            v = metrics[k][str(s)]
            assert not any(v["flips"]) and not v["veto"]
            if k.startswith(("tv-", "energy-", "bounded-")):
                assert r[k]["max_abs"][r[k]["cuts"].index(0.002)] <= 0.086
                assert r[k]["worst"] <= r["ordered"]["worst"] + 1e-10
                assert v["scores"]["cold"]["ndcg"] > 0.93
                assert v["scores"]["loss"]["ndcg"] > 0.90


if __name__ == "__main__":
    check()
