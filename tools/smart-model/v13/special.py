import re

from cohorts import Model, Path, e, group, np, sha
from maximum import scaled
from residual import gate
from special_eval import local
from v14_leaf import blocks


def export(name, nodes):
    h, b, f = blocks(local.path.read_bytes().decode())
    for n in nodes:
        s = e.serialize(n, len(b), True)
        s = re.sub(
            r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain|shrinkage)=.*\n",
            "",
            s,
        )
        b.append(s)
    p = Path("out/" + name + ".bin")
    p.write_bytes(
        (
            h
            + "tree_sizes="
            + " ".join(str(len(t)) for t in b)
            + "\n\n"
            + "".join(b)
            + "end of trees"
            + f
        ).encode()
    )
    return Model(p)


def cold():
    # Rank time to completion using ordered quantiles of plausible winners.
    x, y = group(316000, "cold", 2400)
    t = np.expm1(x[:, 12]) * 60
    u = y.reshape(-1, 25)
    top = t.reshape(-1, 25)[np.arange(len(u)), u.argmax(1)]
    cuts = np.quantile(top, np.linspace(0.04, 0.99, 20))
    # cap correction by typical within-group score error
    p = local.predict(x)
    scale = np.std(p - np.polyval(np.polyfit(y, p, 1), y))

    def tree(i, j):
        if i == j:
            return float(round(2 * scale * (1 - i / len(cuts)), 6))
        k = (i + j) // 2
        return (12, scaled(12, np.log1p(cuts[k] / 60)), tree(i, k), tree(k + 1, j))

    return gate(
        tree(0, len(cuts)),
        [
            (i, scaled(i, v), b)
            for i, v, b in [
                (0, 1.5, False),
                (0, 0.5, True),
                (1, 0.5, False),
                (14, 0.001, False),
                (8, np.log1p(0.249), True),
                (17, 0.002, False),
                (16, 0.5, True),
            ]
        ],
    )


if __name__ == "__main__":
    m = export("clock", [cold()])
    print(m.path.stat().st_size, sha(m.path))
    from special_eval import known

    for name in ["cold"]:
        d = []
        for s in known:
            x, y = group(s + 14, name)
            a, b = [e.ranking(t.predict(x), y) for t in (local, m)]
            d.append([b[k].mean() - a[k].mean() for k in a])
        print(np.min(d, 0), np.mean(d, 0), np.max(d, 0))
