from cohorts import SOURCES, Model, Path, json, save, sha, source
from evaluate import run

models = {k: source(k) for k in SOURCES}
for path in ("freeze.json", "ordered-freeze.json"):
    for k, h in json.loads(Path(path).read_text()).items():
        model = Model("finalists/" + k + ".bin")
        assert sha(model.path) == h
        models[k] = model
save("ordered-holdout.json", run(models, [149000, 149100, 149200], True))
