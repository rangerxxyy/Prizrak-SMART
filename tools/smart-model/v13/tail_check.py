from cohorts import json
from evaluate import run
from tail import Model, Path, e, save, sha, volume


def verify():
    h = json.loads(Path("local-freeze.json").read_text())["local"]
    m = Model("finalists/local.bin")
    assert sha(m.path) == h and m.path.stat().st_size <= volume.path.stat().st_size
    assert (
        len(m.trees) == len(volume.trees) == 79
        and m.tf.raw_block == volume.tf.raw_block
    )
    models = {"volume": volume, "local": m}
    seeds = [
        *range(229000, 229500, 100),
        *range(239000, 239500, 100),
        *range(249000, 249500, 100),
        *range(259000, 259500, 100),
    ]
    dev = run(models, seeds, False, "volume")
    fresh = list(range(269000, 269500, 100))
    d = run(models, fresh, True, "volume")
    for k in models:
        d[k].update(dev[k])
    seeds.extend(fresh)
    for s in map(str, seeds):
        old = d["volume"][s]
        row = d["local"][s]
        v = row["legacy"]
        veto = e.guard(old["legacy"], v)
        row["volume_veto"] = veto
        print(s, v["pair"], v["regret"], veto, row["flips"], flush=True)
        assert not veto and not row["veto"] and not any(row["flips"])
        assert v["pair"] >= 0.98 and v["regret"] <= 0.0025
        assert row["scores"] == old["scores"] and row["counter"] == old["counter"]
        assert v["ladder"] == old["legacy"]["ladder"]
    return d


if __name__ == "__main__":
    save("local-results.json", verify())
