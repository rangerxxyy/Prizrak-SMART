from maximum import scaled
from residual import gate
from routes import selected
from tail import build, e, np, pack, save, shrink, train_data, utility, volume


def fit():
    high = build("reserve", threshold=0.025)
    nodes = [
        shrink(t["tree_structure"], {18: (0.025, np.inf)}) for t in high.trees[68:73]
    ]
    # Preserve the high-loss scope and use a robust constant for the intermediate tier.
    nodes = [(18, 0.025, 0.0, n) for n in nodes]
    conditions = [
        (18, 0.014, True),
        (18, 0.025, False),
        (15, 0.5, True),
        (22, 0.5, True),
        (22, 2.5, False),
        (17, 0.003, False),
        (1, 3.5, True),
        (1, 31.5, False),
        (0, 7.5, True),
        (2, np.log1p(85), False),
        (3, np.log1p(140), False),
    ]
    x = train_data()
    x = x[selected(x, conditions)]
    shift = float(round(np.median(1.14 * utility(x) + 0.157 - volume.predict(x)), 6))
    print(len(x), shift)
    nodes.append(gate(shift, [(i, scaled(i, c), b) for i, c, b in conditions[1:]]))
    return pack(nodes, "tier", 0.014)


if __name__ == "__main__":
    m = fit()
    print(m.path.stat().st_size)
    data = {}
    for s in [
        *range(229000, 229500, 100),
        *range(239000, 239500, 100),
        *range(249000, 249500, 100),
    ]:
        x, calc = e.dataset(s)
        a, b = [calc(t.predict(x))[0] for t in [volume, m]]
        print(s, b["pair"], b["regret"], e.guard(a, b), flush=True)
        data[s] = [a, b]
    save("tier-development.json", data)
