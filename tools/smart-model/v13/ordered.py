"""Snap solver noise to a decimal grid, then check every ordered edge."""

from shutil import copyfile

from cohorts import BASE, Path, json, np, save, sha
from evaluate import run
from focused import focused
from fusion import fuse
from optimize import export
from residual import assemble


def build():
    m, cols = assemble([focused(False, 0.25)], "ordered")
    d = np.array(json.loads(Path("decay.json").read_text())["full"]["weights"])
    weights = np.round(d, 8)
    assert abs(weights - d).max() < 5.01e-9
    rows = weights.reshape(5, 9)
    assert np.all(np.diff(rows, axis=1) <= 0) and np.all(
        np.diff(rows, axis=1) >= -0.0250000001
    )
    assert np.all(rows[3] <= rows[2]) and np.all(rows[1:4, -1] == 0)
    model = fuse(export(m, cols, weights, "ordered-full"), "ordered-60")
    assert model.trees[:59] == BASE.trees[:59]
    return model


if __name__ == "__main__":
    m = build()
    v = run({"v12": BASE, "ordered-60": m}, [141000, 141100])
    for s, row in v["ordered-60"].items():
        assert not row["veto"] and not any(row["flips"])
        print(row["counter"]["speed"], v["v12"][s]["counter"]["speed"])
    save("ordered-validation.json", v)
    copyfile(m.path, "finalists/ordered-60.bin")
    save("ordered-freeze.json", {"ordered-60": sha(m.path)})
