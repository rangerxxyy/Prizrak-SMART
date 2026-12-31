from evaluate import Model, Path, json, run, save, sha

models = {}
for k, h in json.loads(Path("ablations.json").read_text()).items():
    p = Path("out/decay-" + k + ".bin")
    assert sha(p) == h
    models[k] = Model(p)
save("independent-ablation.json", run(models, [139000, 139100, 139200]))
