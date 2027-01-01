from bounded import sweep
from cohorts import Model, Path, e, json, save, sha, source
from evaluate import run
from maximum import O
from routes import base
from shift import probe

seeds = [209000, 209100, 209200]


def load():
    models = {"tv": base}
    for k, h in json.loads(Path("routes-freeze.json").read_text()).items():
        m = Model("finalists/" + k + ".bin")
        assert sha(m.path) == h and m.path.stat().st_size <= 112640
        models[k] = m
    return models


if __name__ == "__main__":
    models = load()
    d = run(
        {k: source(k) for k in ("large", "v11", "v12")} | {"ordered": O} | models,
        seeds,
        True,
        "tv",
    )
    for k in models:
        for s in map(str, seeds):
            d[k][s]["tv_veto"] = e.guard(d["tv"][s]["legacy"], d[k][s]["legacy"])
    save("routes-results.json", d)
    save(
        "routes-shift.json",
        {s: {"shift": probe(models, s), "sweep": sweep(models, s + 80)} for s in seeds},
    )
