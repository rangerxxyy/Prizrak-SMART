"""Calibrate routes with recent improvement but substantial accumulated loss."""

from cohorts import Model, Path, e, np, save, sha
from evaluate import run
from maximum import compact
from prune_max import shrink
from routes import learn, train_data, utility

volume = Model("finalists/volume.bin")
assert (
    sha(volume.path)
    == "56cbcc6f82bfd542c662c1498aef353eaa356b1f521b2cec0c911c0835d0b705"
)


def pack(nodes, name, threshold):
    raw = volume.path.read_text()
    blocks = raw.split("tree_sizes=")[1].split("end of trees")[0].split("Tree=")[1:]
    blocks = ["Tree=" + b for b in blocks]
    for i, node in enumerate(nodes, 68):
        old = shrink(volume.trees[i]["tree_structure"], {18: (-np.inf, threshold)})
        # At accumulated loss > 0.014 both old branches contribute exactly zero.
        assert shrink(volume.trees[i]["tree_structure"], {18: (threshold, np.inf)}) == 0
        blocks[i] = e.serialize((18, threshold, old, node), i, True)
    if name in ("tier", "local"):
        blocks = [b.replace(" 0.0 ", " 0 ").replace(" 0.0 ", " 0 ") for b in blocks]
    if name == "local":
        blocks = [b.replace("shrinkage=1\n", "") for b in blocks]
    data = (
        raw.split("tree_sizes=")[0]
        + "tree_sizes="
        + " ".join(str(len(b)) for b in blocks)
        + "\n\n"
        + "".join(blocks)
        + "end of trees\n\n[transforms]"
        + raw.split("[transforms]")[1]
    )
    p = Path("out/calibration.tmp")
    p.write_bytes(data.encode())
    return compact(name, original=Model(p))


def build(name="recovery", rt=False, threshold=0.014):
    x = train_data()
    gates = [
        (18, threshold, True),
        (18, 0.05, False),
        (17, 0.003, False),
        (1, 3.5, True),
        (2, np.log1p(85), False),
        (3, np.log1p(140), False),
    ]
    if not rt:
        gates += [(0, 7.5, True), (1, 31.5, False)]
    if rt:
        gates += [(15, 0.5, True), (22, 2.5, False)]
    nodes = learn(x, volume.predict(x), utility(x), gates, 5, 9)
    # The first predicate is supplied by the fused tree.
    return pack([t[3] for t in nodes], name, threshold)


def report(models, seeds, path):
    d = run(models, seeds)
    for s in map(str, seeds):
        for k, m in models.items():
            r = d[k][s]
            v = r["legacy"]
            print(
                k,
                s,
                m.path.stat().st_size,
                [
                    round(v[i], 6)
                    for i in ("pair", "regret", "ndcg", "ad", "ood", "recovery")
                ],
                e.guard(d["volume"][s]["legacy"], v),
                r["flips"],
            )
    save(path, d)


if __name__ == "__main__":
    report(
        {"volume": volume, "recovery": build(), "rt": build("rt", True)},
        [229000, 229300, 232000, 232100],
        "tail-guarded.json",
    )
