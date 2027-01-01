import sys

from cohorts import Model, Path, save, sha, source
from evaluate import run
from v14_leaf import blocks

known = [
    s + i
    for s in (229000, 232000, 239000, 249000, 259000, 269000)
    for i in range(0, 500, 100)
]
fresh = list(range(405000, 405500, 100))
local = Model("finalists/local.bin")

if __name__ == "__main__":
    phase = sys.argv[1]
    models = {"local": local}
    if phase == "base":
        models.update(large=source("large"), v12=source("v12"))
    else:
        import json

        for k, h in json.loads(Path("special-freeze.json").read_text()).items():
            m = Model("finalists/" + k + ".bin")
            assert sha(m.path) == h and m.path.stat().st_size <= 112640
            a, b, c = blocks(local.path.read_bytes().decode())
            u, v, w = blocks(m.path.read_bytes().decode())
            assert (a, b, c) == (u, v[:79], w)
            models[k] = m
    for label, seeds in [("known", known), ("fresh", fresh)]:
        if phase == "base" and label == "fresh":
            continue
        if label == "fresh" and phase != "ci":
            models.update(large=source("large"), v12=source("v12"))
        d = run(models, seeds, True, "local")
        if phase != "base":
            for s in map(str, seeds):
                ref = d["local"][s]
                row = d["clock"][s]
                assert not row["veto"] and not any(row["flips"]), s
                assert (
                    row["legacy"] == ref["legacy"] and row["counter"] == ref["counter"]
                ), s
                for name, m in ref["scores"].items():
                    new = row["scores"][name]
                    if name != "cold":
                        assert new == m, (s, name)
                    else:
                        assert (
                            new["below"] == m["below"]
                            and new["pair"] >= m["pair"]
                            and new["regret"] <= m["regret"]
                            and new["ndcg"] >= m["ndcg"]
                        ), s
        save(phase + "-" + label + ".json", d)
        print(label, flush=True)
