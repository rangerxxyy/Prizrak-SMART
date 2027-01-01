from bounded import sweep
from cohorts import Model, Path, e, json, save, sha, source
from evaluate import run
from maximum import O
from routes import base
from shift import probe

seeds = [209000, 209100, 209200]


def load(prefix="routes"):
    models = {"tv": base}
    for k, h in json.loads(Path(prefix + "-freeze.json").read_text()).items():
        m = Model("finalists/" + k + ".bin")
        assert sha(m.path) == h and m.path.stat().st_size <= 112640
        models[k] = m
    return models


if __name__ == "__main__":
    import sys

    prefix = "uplink" if "--uplink" in sys.argv else "routes"
    if prefix == "uplink":
        seeds = list(range(219000, 219500, 100))
    if "--volume" in sys.argv:
        prefix = "volume"
        seeds = list(range(229000, 229500, 100))
    models = load(prefix)
    if prefix == "volume":
        models["uplink"] = load("uplink")["uplink"]
    d = run(
        {k: source(k) for k in ("large", "v11", "v12")} | {"ordered": O} | models,
        seeds,
        True,
        "tv",
    )
    for k in models:
        for s in map(str, seeds):
            d[k][s]["tv_veto"] = e.guard(d["tv"][s]["legacy"], d[k][s]["legacy"])
    save(prefix + "-results.json", d)
    save(
        prefix + "-shift.json",
        {s: {"shift": probe(models, s), "sweep": sweep(models, s + 80)} for s in seeds},
    )
