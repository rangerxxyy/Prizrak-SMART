from cohorts import json
from evaluate import run
from tail import Model, Path, e, save, sha, volume


def verify():
    h = json.loads(Path("reserve-freeze.json").read_text())["reserve"]
    m = Model("finalists/reserve.bin")
    assert sha(m.path) == h and m.path.stat().st_size <= volume.path.stat().st_size
    assert (
        len(m.trees) == len(volume.trees) == 79
        and m.tf.raw_block == volume.tf.raw_block
    )
    models = {"volume": volume, "reserve": m}
    seeds = [*range(229000, 229500, 100), *range(249000, 249500, 100)]
    d = run(models, seeds, True, "volume")
    for s in map(str, seeds):
        old = d["volume"][s]
        row = d["reserve"][s]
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
    save("reserve-results.json", verify())
