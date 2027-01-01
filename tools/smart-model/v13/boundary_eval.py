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
    d = run(
        {k: source(k) for k in ["large", "v11", "v12"]} | models, seeds, True, "ordered"
    )
    save("boundary-results.json", d)
    save(
        "boundary-shift.json",
        {s: {"sweep": sweep(models, s + 80), "shift": probe(models, s)} for s in seeds},
    )
