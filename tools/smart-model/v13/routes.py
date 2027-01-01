from cohorts import Model, Path, e, np, save, sha
from evaluate import run
from maximum import compact, scaled
from residual import gate

base = Model("finalists/tv-swift.bin")
assert (
    sha(base.path) == "6f0b3a7a4506ad4cd4bd39bd9a353e38bacc2b1e490dd783c1c3891233391985"
)


def train_data():
    p = Path("out/routes.npz")
    if not p.exists():
        x = np.vstack(
            [
                e.groups(s + i, **kw)[0]
                for s in (201000, 201100, 201200, 201300)
                for i, kw in enumerate(
                    [{}, {"all_degraded": True}, {"ood_shift": True}]
                )
            ]
        )
        np.savez(p, x=x)
    return np.load(p)["x"]


def utility(x):
    # Separate training proxy: smoothed reliability and exponentially discounted delivery.
    conn, rtt, rate = np.expm1(x[:, [2, 3, 10]]).T
    confidence = (x[:, 0] + 3) / (x[:, 0] + x[:, 1] + 4)
    realtime = (x[:, 15] > 0.5) & np.isin(x[:, 22], [1, 2])
    delay = np.exp(-np.log(2) * (rtt / np.where(realtime, 125, 255)) ** 1.95)
    setup = np.exp(-conn / 300)
    bw = np.minimum(1, np.sqrt(rate / 18000))
    bw = np.where(rate < 25, 1, bw)
    delivery = np.exp(-((x[:, 17] / 0.043) ** 1.85 + (x[:, 18] / 0.077) ** 1.65))
    return (0.36 * confidence + 0.34 * delay + 0.15 * setup + 0.15 * bw) * delivery


def gates(duration=0.04, protect=True):
    return [
        (17, 0.008, False),
        (18, 0.012, False),
        (2, np.log1p(100), False),
        (3, np.log1p(140), False),
        (4, np.log1p(0.002), True),
        (10, np.log1p(25), False),
    ], [
        (17, 0.017, False),
        (18, 0.014, False),
        (6, np.log1p(190), True),
        (10, np.log1p(170), True),
        (12, np.log1p(duration), True),
    ] + ([(2, np.log1p(350), False)] if protect else [])


def selected(x, g):
    return np.logical_and.reduce([(x[:, i] > c) == b for i, c, b in g])


def learn(x, p, y, g, rounds, leaves):
    ok = selected(x, g)
    cols = [0, 1, 2, 3, 10, 17, 18, 22]
    target = np.maximum(0.64, 1.14 * y + 0.157) - p
    weights = np.where(y > 0.80, 3.0, 1.0)
    d = e.lgb.Dataset(e.T(x[ok])[:, cols], target[ok], weight=weights[ok])
    m = e.lgb.train(
        {
            "objective": "regression",
            "learning_rate": 0.52,
            "num_leaves": leaves,
            "max_depth": 6,
            "min_data_in_leaf": 20,
            "num_threads": 2,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
        },
        d,
        num_boost_round=rounds,
    )

    def node(t):
        if "leaf_value" in t:
            return float(round(t["leaf_value"], 6))
        return (
            cols[t["split_feature"]],
            float(t["threshold"]),
            node(t["left_child"]),
            node(t["right_child"]),
        )

    return [
        gate(node(t["tree_structure"]), [(i, scaled(i, c), b) for i, c, b in g])
        for t in m.dump_model()["tree_info"]
    ]


def fit(duration=0.04, name="route", protect=True, collapse=False, isolate=False):
    x = train_data()
    p = base.predict(x)
    y = utility(x)
    a, b = gates(duration, protect)
    if collapse:
        b = [
            (i, np.log1p(256) if i == 6 else 0.015 if i == 17 else c, more)
            for i, c, more in b
        ]
    if isolate:
        a.append((8, np.log1p(0.0625), False))

    l = learn(x, p, y, a, 8, 11)
    r = learn(x, p, y, b, 11, 16)
    from itertools import zip_longest

    return compact(
        name,
        [
            (10, scaled(10, np.log1p(25)), i, j)
            for i, j in zip_longest(l, r, fillvalue=0.0)
        ],
        base,
    )


def trial(m, seeds):
    d = run({"tv": base, "candidate": m}, seeds)
    for s in map(str, seeds):
        row = d["candidate"][s]
        print(
            s,
            m.path.stat().st_size,
            [round(v, 6) for v in list(row["legacy"].values())[:5]],
            row["flips"],
            row["veto"],
            flush=True,
        )
    return d


if __name__ == "__main__":
    for duration, name in [(0.04, "route"), (0.1, "sustained"), (0.25, "long")]:
        save(
            "protected-" + name + ".json",
            trial(fit(duration, "protected-" + name), [202000, 202100]),
        )
