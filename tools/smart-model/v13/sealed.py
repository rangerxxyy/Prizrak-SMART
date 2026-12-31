import json

from cohorts import source
from evaluate import run
from maximum import Model, O, Path, e, save, sha
from shift import probe

seeds = [159000, 159100, 159200]


def finalists():
    models = {}
    for k, h in json.loads(Path("maximum-freeze.json").read_text()).items():
        m = Model("finalists/" + k + ".bin")
        assert (
            sha(m.path) == h
            and m.path.stat().st_size <= 112640
            and m.tf.raw_block == O.tf.raw_block
        )
        models[k] = m
    return models


if __name__ == "__main__":
    models = (
        {k: source(k) for k in ("large", "v11", "v12")} | {"ordered": O} | finalists()
    )
    d = run(models, seeds, True, "ordered")

    def depth(t):
        return (
            0
            if "leaf_index" in t
            else 1 + max(depth(t["left_child"]), depth(t["right_child"]))
        )

    for k, m in models.items():
        d[k]["cost"]["deepest"] = max(depth(t["tree_structure"]) for t in m.trees)
        for s in map(str, seeds):
            d[k][s]["ordered_veto"] = e.guard(
                d["ordered"][s]["legacy"], d[k][s]["legacy"]
            )
    save("maximum-results.json", d)
    save("maximum-shift.json", {s: probe(models, s) for s in seeds})
