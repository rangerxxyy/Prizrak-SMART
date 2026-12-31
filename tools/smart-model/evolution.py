"""Frozen Lite-56 and constrained counterfactual residual experts."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "3"
import lightgbm as lgb
import nextgen_v491_research as h
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

root = Path(__file__).parent
inc = root / "releases/Model-smart-v4.3-lite.bin"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert sha(inc) == "44888fd43e8d3dca0f45e338b9d977bd5650f9f588d199f2c582f7857c7738e6"
model = lgb.Booster(model_file=str(inc))
tf = h.parse_transforms(str(inc))


def T(x):
    return h.apply_transforms(x, tf)


def score(x):
    return model.predict(T(x), num_threads=3)


def groups(seed, **kw):
    return h.generate_v41_groups(240, 25, seed, **kw)


def reshape(x):
    return x.reshape(-1, 25)


def ranking(p, y):
    p, y = map(reshape, (p, y))

    def dcg(z):
        return (
            np.take_along_axis(y, np.argsort(-z)[:, :5], 1) / np.log2(np.arange(2, 7))
        ).sum(1)

    i, j = np.triu_indices(25, 1)
    d = y[:, i] - y[:, j]
    mask = abs(d) > 0.05
    return {
        "ndcg": dcg(p) / dcg(y),
        "regret": y.max(1) - y[np.arange(len(y)), p.argmax(1)],
        "pair": 1
        - (mask & ((p[:, i] - p[:, j]) * d <= 0)).sum(1) / np.maximum(mask.sum(1), 1),
    }


def dataset(seed):
    x, _, l = groups(seed)
    a = groups(seed + 1, all_degraded=True)[0]
    o = groups(seed + 2, ood_shift=True)[0]
    hi = h.generate_high_rtt_healthy_idle(1500, seed=seed + 3)
    rows, lad = h.load_tc_netem_csv(str(root / "evolution/ladder.csv"))
    rates = np.array(
        [
            float(i["emulated_rate_mbit"]) if i["profile"].startswith("spd_") else -1
            for i in rows
        ]
    )
    data = np.vstack([x, a, o, hi, lad])
    idle = np.array(
        [
            s.split(":")[0]
            in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv")
            and s.endswith(":healthy_fast")
            for s in l
        ]
    )
    stall = np.array([s.endswith(":stall_16_20kb") for s in l])
    rec = np.array([s.endswith(":recovering") for s in l])
    y, ya, yo = map(h.independent_eval_v41, (x, a, o))

    def compute(pred):
        p, ad, ood, hr, spd = np.split(pred, [6000, 12000, 18000, 19500])
        per = ranking(p, y)
        per.update(ad=ranking(ad, ya)["regret"], ood=ranking(ood, yo)["ndcg"])
        z = np.array([spd[rates == r].mean() for r in sorted(set(rates)) if r > 0])
        d = {k: float(v.mean()) for k, v in per.items()}
        d.update(
            idle=float((p[idle] < 0.4).mean()),
            hr=float((hr < 0.4).mean()),
            stall=float((p[stall] < 0.4).mean()),
            recovery=float(abs(p[rec] - y[rec]).mean()),
            rho=float(spearmanr(range(9), z).statistic),
            strict=int(sum(np.diff(z) > 1e-10)),
            ladder=z.tolist(),
        )
        return d, per

    return data, compute


def guard(ref, v):
    return [
        k
        for k in ("ndcg", "pair", "ood", "stall", "rho", "strict")
        if not np.isfinite(v[k]) or v[k] < ref[k]
    ] + [
        k
        for k in ("regret", "ad", "idle", "hr", "recovery")
        if not np.isfinite(v[k]) or v[k] > ref[k]
    ]


# Trees built in raw slot coordinates. Every rejection branch is exactly zero.
def final():
    return not any(arg in sys.argv for arg in ["--pilot", "--tail", "--window"])


def supported():
    return "--supported" in sys.argv


def gates(mode):
    if supported():
        assert "--continuous" in sys.argv
        # Reject failures and inadequate volumes before evaluating speed.
        return [
            (1, 0.5, False),
            (8, np.log1p(0.0625), True),
            (8, np.log1p(1), False),
            (12, np.log1p(10 / 60), False),
            (16, 0.5, True),
            (17, 0.005, False),
            (18, 0.006, False),
            (0, 7.5, True),
            (2, np.log1p(100), False),
            (3, np.log1p(140), False),
            (11, np.log1p(1024), True),
            (10, np.log1p(64), True),
            (10, np.log1p(20000), False),
            (12, 0.0, True),
            (23, 0.0, False),
        ]
    if final():
        return [
            (16, 0.5, True),
            (17, 0.005, False),
            (18, 0.006, False),
            (2, np.log1p(100), False),
            (3, np.log1p(140), False),
            (8, np.log1p(0.0625), True),
            (12, np.log1p((0.0001 if "--continuous" in sys.argv else 0.02) / 60), True),
            (12, np.log1p(10 / 60), False),
            (0, 7.5, True),
            (1, 0.5, False),
            (11, np.log1p(1024), True),
            (10, np.log1p(64), True),
        ]
    g = [
        (16, 0.5, True),
        (17, 0.005, False),
        (18, 0.006, False),
        (2, np.log1p(100), False),
        (3, np.log1p(140), False),
        (8, np.log1p(0.024), True),
        (12, np.log1p((0.0001 if "--continuous" in sys.argv else 0.02) / 60), True),
        (0, 7.5, True),
        (1, 0.5, False),
    ]
    if mode == "Balanced":
        g = [t for t in g if t[0] != 1]
    if mode == "Quality":
        g = [t for t in g if t[0] not in (0, 1)]
    if "--pilot" in sys.argv:
        return g
    if "--tail" not in sys.argv:
        g = [v for v in g if v[0] not in (0, 1)]
        g.extend([(12, np.log1p(10 / 60), False), (0, 7.5, True), (1, 0.5, False)])
    return g + [(11, np.log1p(1024), True), (10, np.log1p(1024), False)]


def mask(x, g):
    a = np.ones(len(x), bool)
    for i, c, more in g:
        a &= (x[:, i] > c) == more
    return a


def fit(seed, count):
    # Construct matched route pairs without consulting any evaluation labels.
    rng = np.random.default_rng(seed)
    edges = np.linspace(np.log1p(5), np.log1p(20000), count + 1)
    mid = (edges[1:] + edges[:-1]) / 2
    x = np.zeros((600, 30))
    x[:, 0] = rng.integers(8, 400, len(x))
    x[:, 16] = 1
    for i, a, b in [
        (2, 5, 85),
        (3, 5, 95),
        (4, 0.001, 0.04),
        (5, 1, 25),
        (6, 3, 200),
        (7, 200, 6000),
        (8, 0.026, 3),
        (9, 2, 100),
        (11, 600, 30000),
        (13, 0.5, 20),
        (14, 1, 90),
    ]:
        x[:, i] = np.log1p(np.exp(rng.uniform(np.log(a), np.log(b), len(x))))
    x[:, 17:19] = rng.uniform(0, 0.002, (len(x), 2))
    q = np.repeat(x, count, 0)
    q[:, 10] = np.tile(mid, len(x))
    if "--continuous" in sys.argv:
        q[: 300 * count, 6] = q[: 300 * count, 10]
    u, d = np.expm1(q[:, 4]), np.expm1(q[:, 8])
    duration = (1024 * d / np.expm1(q[:, 10]) + np.expm1(q[:, 2]) / 1000) / 60
    q[:, 12] = np.log1p(duration)
    q[:, 23] = np.where(u > d, d / u, -u / d)
    q[:, 24] = np.log1p((u + d) / duration)
    p = score(q).reshape(len(x), count)
    # Differential utility per log-speed interval. Penalize negative adjacent margins.
    margin = 0.012 * np.diff(mid)

    def loss(w):
        err = np.diff(p + w, axis=1) - margin
        return np.mean(
            np.sqrt(err**2 + 0.000025) + 2 * np.maximum(-err, 0) ** 2
        ) + 0.18 * np.mean(w**2)

    opt = minimize(
        loss, np.zeros(count), method="L-BFGS-B", bounds=[(-0.09, 0.09)] * count
    )
    assert opt.success
    if "--pilot" in sys.argv:
        return edges[1:-1], opt.x, p, mid
    # Compensate adverse discontinuities observed across matched downloads.
    if "--tail" not in sys.argv:
        jumps = np.maximum(0, -np.quantile(np.diff(p, axis=1), 0.01, axis=0))
        increments = 0.015 * np.diff(mid) + jumps
    else:
        jumps = np.maximum(0, -np.quantile(np.diff(p, axis=1), 0.10, axis=0))
        increments = 0.006 * np.diff(mid) + jumps
    ref = np.searchsorted(edges[1:-1], np.log1p(1024))
    curve = np.r_[0, np.cumsum(increments)]
    w = np.clip(curve - curve[ref], -0.125 if "--tail" in sys.argv else -0.16, 0)
    if final():
        # A positive residual only when meaningful transfer evidence exists.
        # Integrate tail-risk margins per octave without extrapolating the last jump.
        w = 0.12 * np.tanh(
            (curve - curve[np.searchsorted(edges[1:-1], np.log1p(64))] + 0.014) / 0.12
        )
        w = np.maximum(0, w)
        if "--continuous" in sys.argv:
            # Positive slope within the measured range. Budget adverse steps separately.
            start = np.searchsorted(edges[1:-1], np.log1p(64))
            steps = np.r_[0, np.cumsum(jumps)]
            steps = np.maximum(0, steps - steps[start])
            w = (
                0.012
                + 0.015 * np.maximum(0, mid - mid[start])
                + 0.075 * steps / max(0.075, steps.max())
            )
    return edges[1:-1], w, p, mid


def duration_limits(edges):
    # For B > 64 KiB and peak <= U KiB/s, T <= 8*64/U seconds
    # guarantees B/T > peak/8 without using extra inference features.
    return np.log1p(512.0 / np.expm1(np.r_[edges, np.log1p(20000)]) / 60)


def density_limits(edges):
    # Total MiB/min must support at least an eighth of the bin upper peak.
    return np.log1p(np.expm1(np.r_[edges, np.log1p(20000)]) * 60 / (1024 * 8))


def eligible(x, g, edges):
    ok = mask(x, g)
    if supported():
        bins = np.searchsorted(edges, x[:, 10])
        ok &= np.where(
            x[:, 24] <= 0,
            x[:, 12] <= duration_limits(edges)[bins],
            x[:, 24] > density_limits(edges)[bins],
        )
    return ok


def tree(g, edges, w):
    def branch(a, b):
        if b - a == 1:
            if supported():
                if a < np.searchsorted(edges, np.log1p(64)):
                    return 0.0
                fallback = (12, duration_limits(edges)[a], float(w[a]), 0.0)
                return (
                    24,
                    density_limits(edges)[a],
                    (24, 0.0, fallback, 0.0),
                    float(w[a]),
                )
            return float(w[a])
        j = (a + b) // 2
        return (10, edges[j - 1], branch(a, j), branch(j, b))

    node = branch(0, len(w))
    for i, c, more in reversed(g):
        node = (i, c, 0.0, node) if more else (i, c, node, 0.0)
    return node


def serialize(node, idx, scaled=False):
    cuts = []
    leaves = []

    def visit(n):
        if isinstance(n, float):
            leaves.append(n)
            return -len(leaves)
        i, c, l, r = n
        x = np.zeros((1, 30))
        x[0, i] = c
        j = len(cuts)
        cuts.append(None)
        cuts[j] = (i, c if scaled else T(x)[0, i], visit(l), visit(r))
        return j

    visit(node)
    f, c, l, r = zip(*cuts)
    n = len(cuts)
    fields = {
        "split_feature": f,
        "split_gain": [0] * n,
        "threshold": c,
        "decision_type": [2] * n,
        "left_child": l,
        "right_child": r,
        "leaf_value": leaves,
        "leaf_weight": [0] * (n + 1),
        "leaf_count": [0] * (n + 1),
        "internal_value": [0] * n,
        "internal_weight": [0] * n,
        "internal_count": [0] * n,
    }
    return (
        f"Tree={idx}\nnum_leaves={n + 1}\nnum_cat=0\n"
        + "".join(k + "=" + " ".join(map(str, v)) + "\n" for k, v in fields.items())
        + "is_linear=0\nshrinkage=1\n\n\n"
    )


def export(f, nodes):
    text = model.model_to_string()
    trees = [serialize(n, 56 + i) for i, n in enumerate(nodes)]
    text = re.sub(
        "tree_sizes=.*",
        lambda m: m.group() + " " + " ".join(str(len(s)) for s in trees),
        text,
    )
    text = text.replace("end of trees", "".join(trees) + "end of trees")
    # Refresh feature importances and training metadata using the native parser.
    m = lgb.Booster(model_str=text)
    assert m.num_trees() == 56 + len(nodes)
    h.save_with_transforms(m, str(f), tf)
    return lgb.Booster(model_file=str(f))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    cohorts = []
    for seed in (
        (161001, 96751, 381105, 483112, 776330, 519031, 660723)
        if "--continuous" in sys.argv
        else (161001, 96751, 381105, 483112, 776330)
    ):
        x, fn = dataset(seed)
        pred = score(x)
        ref, per = fn(pred)
        cohorts.append((x, fn, pred, ref, per))
    if supported():
        # New groups held out from the previous research iterations.
        for seed in (910031, 910041, 910051, 910061, 910071):
            x, fn = dataset(seed)
            pred = score(x)
            ref, per = fn(pred)
            cohorts.append((x, fn, pred, ref, per))
    print(cohorts[0][3])
    ref = cohorts[0][3]
    for k, v in {
        "pair": 0.97203,
        "ndcg": 0.99219,
        "regret": 0.00367,
        "ad": 0.01543,
        "ood": 0.98364,
        "stall": 1,
        "idle": 0,
        "hr": 0,
    }.items():
        assert abs(ref[k] - v) < 0.0000051
    result = {"baseline": [c[3] for c in cohorts]}
    trials = {}
    for seed in (42, 101, 303, 509, 719):
        for name, n in (
            [("Balanced", 24)]
            if supported()
            else [("Lite", 12), ("Balanced", 24), ("Quality", 48)]
        ):
            ed, w, _p, _mid = fit(seed, n)
            g = gates(name)
            key = name + str(seed)
            trials[key] = []
            for x, fn, pred, ref, per in cohorts:
                active = eligible(x, g, ed)
                est = pred + active * w[np.searchsorted(ed, x[:, 10])]
                d, v = fn(est)
                d["active"] = int(active[:6000].sum())
                if supported():
                    d["activationCounts"] = [
                        int(a.sum())
                        for a in np.split(active, [6000, 12000, 18000, 19500])
                    ]
                    d["changedAboveThreshold"] = int(
                        np.sum((est < 0.4) != (pred < 0.4))
                    )
                d["veto"] = guard(ref, d)
                if seed == 42:
                    ids = np.random.default_rng(180).integers(240, size=(2000, 240))
                    d["CI"] = {
                        k: np.quantile(
                            (v[k] - per[k])[ids].mean(1), [0.025, 0.975]
                        ).tolist()
                        for k in per
                    }
                trials[key].append(d)
            print(
                key,
                [(round(i["rho"], 3), i["active"], i["veto"]) for i in trials[key]],
                flush=True,
            )
            if seed == 42:
                f = out / (name + ".bin")
                m = export(f, [tree(g, ed, w)])
                for x, fn, pred, ref, per in cohorts:
                    est = pred + eligible(x, g, ed) * w[np.searchsorted(ed, x[:, 10])]
                    np.testing.assert_array_equal(m.predict(T(x), num_threads=3), est)
                result[name] = {
                    "bytes": f.stat().st_size,
                    "sha256": sha(f),
                    "weights": w.tolist(),
                    "cuts": ed.tolist(),
                }
    result["trials"] = trials
    (out / "trials.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    if "--vec" in sys.argv:
        x = np.vstack(
            [i[0] for i in cohorts] + [h.generate_v41_groups(100, 25, 69111)[0]]
        )[:100000]
        for name in (
            ("baseline", "Balanced")
            if supported()
            else ("baseline", "Lite", "Balanced", "Quality")
        ):
            m = (
                model
                if name == "baseline"
                else lgb.Booster(model_file=str(out / (name + ".bin")))
            )
            with (out.parent / (name + ".vec")).open("xb") as f:
                np.column_stack([x, m.predict(T(x), num_threads=3)]).astype(
                    "<f8"
                ).tofile(f)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
