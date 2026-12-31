from shutil import copyfile

from cohorts import Path, json, save, sha, tasks

d = Path("finalists")
d.mkdir(exist_ok=True)
models = ["decay-60", "trim-60"]
v = json.loads(Path("decay-validation.json").read_text())
for k in models:
    for row in v[k].values():
        assert not row["veto"] and not any(row["flips"])
    copyfile("out/" + k + ".bin", d / (k + ".bin"))
save("freeze.json", {k: sha(d / (k + ".bin")) for k in models})
save("ablations.json", {k: sha("out/decay-" + k + ".bin") for k in ["full"] + tasks})
