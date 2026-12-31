from evaluate import run, BASE, Model, Path, json, sha, np, stats
from cohorts import group


def verify():
    models = {}
    for k, h in json.loads(Path("freeze.json").read_text()).items():
        m = Model("finalists/" + k + ".bin")
        assert sha(m.path) == h and m.tf.raw_block == BASE.tf.raw_block
        assert m.trees[:59] == BASE.trees[:59] and len(m.trees) == 60
        models[k] = m
    observed = run(models, [139000, 139100, 139200])
    expected = json.loads(Path("holdout.json").read_text())
    for k, series in observed.items():
        for s, row in series.items():
            assert not any(row["flips"]) and not row["veto"]
            for task, v in row["scores"].items():
                for metric, score in v.items():
                    np.testing.assert_allclose(
                        score,
                        expected[k][s]["scores"][task][metric],
                        atol=1e-10,
                        rtol=0,
                    )
            assert (
                row["legacy"]["stall"] == 1
                and row["legacy"]["idle"] == row["legacy"]["hr"] == 0
            )
    x, _ = group(31, "cold")
    np.testing.assert_array_equal(x[:, [4, 6, 8, 10, 12]], x[:, [5, 7, 9, 11, 13]])
    d = stats({"a": np.array([0.1, -0.1]), "b": np.zeros(5)})
    assert d["a"]["groups"] == 2 and d["a"]["worst"] == -0.1 and d["b"]["holm"] == 1


if __name__ == "__main__":
    verify()
