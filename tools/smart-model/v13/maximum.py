import re

from cohorts import Model, Path, cases, e, np, save, sha
from evaluate import run
from residual import gate

O = Model("finalists/ordered-60.bin")
assert sha(O.path) == "61bfb4ceea55897819c3c9c0eb40462f989ffb4654d029f0641a081b0cbcbd66"


def compact(tag, nodes=(), original=O):
    text = original.path.read_text()
    header, tail = text.split("tree_sizes=", 1)
    blocks, footer = tail.split("end of trees", 1)
    trees = ["Tree=" + t for t in blocks.split("Tree=")[1:]]
    trees.extend(
        e.serialize(n, len(original.trees) + i, True) for i, n in enumerate(nodes)
    )
    for i, t in enumerate(trees):
        t = re.sub(
            "(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain)=.*\n",
            "",
            t,
        )
        trees[i] = re.sub(
            "(?m)^(threshold|leaf_value)=(.*)$",
            lambda m: (
                m[1]
                + "="
                + " ".join(str(float(v)) if "." in v else v for v in m[2].split())
            ),
            t,
        )
    p = Path("out/" + tag + ".bin")
    p.write_bytes(
        (
            header
            + "tree_sizes="
            + " ".join(str(len(t)) for t in trees)
            + "\n\n"
            + "".join(trees)
            + "end of trees"
            + footer
        ).encode()
    )
    m = Model(p)
    assert m.tf.raw_block == O.tf.raw_block and len(m.trees) == len(trees)
    return m


def summary(models, seeds, path):
    d = run(models, seeds)
    save(path + ".json", d)
    for k, m in models.items():
        row = d[k][str(seeds[0])]
        print(
            k,
            m.path.stat().st_size,
            [
                (n, round(row["scores"][n]["ndcg"], 4))
                for n in (
                    "cold",
                    "uncertainty",
                    "reliability",
                    "bulk",
                    "peak",
                    "history",
                    "stale",
                    "idle",
                    "udp",
                )
            ],
            row["counter"]["peak"]["mae"],
            row["counter"]["speed"]["down"],
        )


def scaled(i, c):
    x = np.zeros((1, 30))
    x[0, i] = c
    return float(e.T(x)[0, i])


def rules(kind):
    common = [
        (23, -0.25, True),
        (23, -0.01, False),
        (17, 0.002, False),
        (18, 0.003, False),
        (3, np.log1p(150), False),
        (2, np.log1p(160), False),
    ]
    if kind == "ramp":
        return [
            (i, 0.009 if i == 17 else 0.011 if i == 18 else c, b)
            for i, c, b in rules("asym")
        ]
    if kind == "moderate":
        return [r for r in common if r[0] not in (17, 18)] + [
            (17, 0.002, True),
            (17, 0.007, False),
            (18, 0.008, False),
            (6, np.log1p(900), False),
            (16, 0.5, True),
            (8, np.log1p(0.25), True),
            (1, 0.5, False),
            (0, 7.5, True),
        ]
    if kind == "tiny":
        return common + [
            (8, np.log1p(4 / 1024), False),
            (12, np.log1p(0.01 / 60), True),
        ]
    bulk = common + [(16, 0.5, True), (1, 0.5, False), (8, np.log1p(0.25), True)]
    if kind == "cold":
        return bulk + [(0, 1.5, False), (14, 0.001, False)]
    if kind == "asym":
        return bulk + [(6, np.log1p(900), False), (0, 7.5, True)]
    if kind == "fast":
        return bulk + [
            (6, np.log1p(900), True),
            (12, np.log1p(2 / 60), False),
            (0, 7.5, True),
        ]
    return bulk + [(12, np.log1p(6 / 60), False), (0, 7.5, True)]


def train(kind, objective="robust", rounds=10, leaves=14, teacher=O):
    names = {
        "ramp": ["loss", "bulk", "stale", "history", "peak"],
        "moderate": ["loss"],
        "cold": ["cold"],
        "bulk": ["bulk", "stale", "peak", "history", "balance"],
        "tiny": ["uncertainty", "reliability", "idle", "udp"],
    }["bulk" if kind in ("asym", "fast") else kind]
    data = cases(151000, 400)
    x = np.vstack([data[n][0] for n in names])
    if kind == "ramp":
        rng = np.random.default_rng(151021)
        z = x.copy()
        z[:, 17] = rng.uniform(0.002, 0.009, len(z))
        z[:, 18] = z[:, 17] * rng.uniform(0.6, 1.15, len(z))
        x = np.vstack([x, z])
    if objective == "noise" and kind in ("asym", "fast", "ramp"):
        rng = np.random.default_rng(151017)
        extra = []
        for gain in [
            rng.lognormal(0.6, 0.65, len(x)),
            1 + rng.pareto(1.15, len(x)),
            rng.uniform(4, 45, len(x)),
        ]:
            z = x.copy()
            z[:, 10] = np.log1p(np.expm1(x[:, 10]) * np.maximum(1, gain))
            z[:, 11] = np.maximum(z[:, 11], z[:, 10])
            extra.append(z)
        x = np.vstack([x, *extra])
    t = np.expm1(x[:, 12]) * 60
    s, f = x[:, 0], x[:, 1]
    rtt = np.expm1(x[:, 3])
    conn = np.expm1(x[:, 2])
    if kind == "tiny":
        prior = (s + 3) / (s + f + 4)
        trust = prior - 0.65 * np.sqrt(prior * (1 - prior) / (s + f + 5))
        y = 0.69 + 1.02 * trust / (1 + (rtt + 0.3 * conn) / 90)
    else:
        y = 0.84 + 0.65 / (1 + t / 1.5) - 0.034 * np.log1p(t) - 4 * x[:, 17]
    if kind in ("asym", "fast"):
        y = 1.05 + 0.47 / (1 + t / 1.5) - 0.036 * np.log1p(t) - 4 * x[:, 17]
    if kind == "ramp":
        y = 1.05 + 0.47 / (1 + t / 1.5) - 0.036 * np.log1p(t) - 18 * x[:, 17]
    if kind == "moderate":
        y = 1.05 + 0.47 / (1 + t / 1.5) - 0.036 * np.log1p(t) - 14 * x[:, 17]
    p = teacher.predict(x)
    eligible = np.logical_and.reduce(
        [(x[:, i] > c) == more for i, c, more in rules(kind)]
    )
    weight = np.ones(len(p))
    if objective in ("robust", "noise"):
        # Upweight worst groups and under-ranked top routes with bounded influence.
        a = e.ranking(p, y)["regret"]
        weight += np.repeat(2 * (a >= np.quantile(a, 0.9)), 25)
        weight += 2 * (y > np.repeat(np.quantile(y.reshape(-1, 25), 0.88, axis=1), 25))
    ids = [0, 1, 2, 3, 6, 8, 10, 12, 14, 15, 17, 18, 24]
    X = e.T(x)[:, ids]
    params = {
        "objective": "regression",
        "learning_rate": 0.52,
        "num_leaves": leaves,
        "min_data_in_leaf": 30,
        "max_depth": 6,
        "num_threads": 2,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    m = e.lgb.train(
        params,
        e.lgb.Dataset(X[eligible], (y - p)[eligible], weight=weight[eligible]),
        num_boost_round=rounds,
    )

    def convert(t):
        if "leaf_value" in t:
            return float(round(t["leaf_value"], 7))
        return (
            ids[t["split_feature"]],
            float(t["threshold"]),
            convert(t["left_child"]),
            convert(t["right_child"]),
        )

    return [
        gate(
            convert(t["tree_structure"]),
            [(i, scaled(i, c), b) for i, c, b in rules(kind)],
        )
        for t in m.dump_model()["tree_info"]
    ]


def search():
    cold = train("cold", rounds=9)
    tiny = train("tiny", rounds=10)
    bulk = train("bulk", rounds=12)
    models = {
        "ordered": O,
        "prior": compact("prior", cold + tiny),
        "robust": compact("robust", cold + tiny + bulk),
    }
    summary(models, [152000, 152100], "stage1")


def branch(kind, node):
    for i, cut, _ in rules(kind):
        node = node[3] if _ else node[2]
    return node


def merge(a, b, c, d):
    def path(node, conditions):
        return gate(node, [(i, scaled(i, v), more) for i, v, more in conditions])

    def select(i, v, l, r):
        return (i, scaled(i, v), l, r) if l != r else l

    from itertools import zip_longest

    trees = []
    for aa, bb, cc, dd in zip_longest(a, b, c, d):
        tiny = path(branch("tiny", aa), rules("tiny")[7:]) if aa else 0.0
        cold = path(branch("cold", bb), rules("cold")[9:]) if bb else 0.0
        warm = select(
            6,
            np.log1p(900),
            branch("asym", cc) if cc else 0.0,
            path(branch("fast", dd), rules("fast")[10:11]) if dd else 0.0,
        )
        bulk = path(select(0, 1.5, cold, select(0, 7.5, 0.0, warm)), rules("asym")[6:9])
        trees.append(path(select(8, np.log1p(4 / 1024), tiny, bulk), rules("tiny")[:6]))
    return trees


def second():
    a = train("tiny", rounds=9, leaves=13)
    b = train("cold", rounds=8, leaves=13)
    c = train("asym", rounds=15, leaves=15)
    d = train("fast", rounds=7, leaves=8)
    models = {
        "ordered": O,
        "prior": Model("finalists/prior.bin"),
        "blend": compact("blend", merge(a, b, c, d)),
        "asym": compact("asym", merge(a, b, c, [])),
    }
    summary(models, [152000, 152100], "stage2")
