from bounded import sweep
from cohorts import Model, Path, json, save, sha, source
from evaluate import run
from maximum import O
from shift import probe

seeds = [179000, 179100, 179200]


def load():
    models = {"ordered": O}
    for k in ("swift", "ramp"):
        models[k] = Model("finalists/" + k + ".bin")
    for k, h in json.loads(Path("boundary-freeze.json").read_text()).items():
        m = Model("finalists/" + k + ".bin")
        assert sha(m.path) == h and m.path.stat().st_size <= 112640
        models[k] = m
    return models


if __name__ == "__main__":
    models = load()
    import sys

    prefix = "boundary"
    if "--tv" in sys.argv:
        prefix = "tv"
        seeds = [189000, 189100, 189200]
        for k, h in json.loads(Path("tv-freeze.json").read_text()).items():
            m = Model("finalists/" + k + ".bin")
            assert sha(m.path) == h
            models[k] = m
    d = run(
        {k: source(k) for k in ["large", "v11", "v12"]} | models, seeds, True, "ordered"
    )
    save(prefix + "-results.json", d)
    save(
        prefix + "-shift.json",
        {s: {"sweep": sweep(models, s + 80), "shift": probe(models, s)} for s in seeds},
    )
