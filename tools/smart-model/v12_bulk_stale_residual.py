"""Deep probe & exportable residual expert for the two major conflicts found in conflict-audit.json:

1. Bulk TCP throughput blind spot:
   20 Mbps (90 ms RTT) scores 0.986 vs 0.5 Mbps (25 ms RTT) scores 1.226 (margin = -0.240!)
   for a 2 MiB download (0.9 s vs 32.8 s).
2. Stale-history bias:
   Cold-history healthy (10 Mbps now, hist=0, age=5 s) scores 1.172 vs
   stale degraded (1 Mbps now, hist=50 Mbps, age=24 h) scores 1.251 (margin = -0.080!).

Trains a strictly exportable feature-space gated pairwise Lambda residual tree on top of
PairwiseAligned-experimental.bin (60 trees, 101,632 B) focusing on large/sufficient-evidence
healthy TCP transfers where current measured throughput & freshness are statistically reliable.
"""

import json
import re
import sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out = Path(sys.argv[1])
base = out / "PairwiseAligned-experimental.bin"
if not base.exists():
    base = out / "PRMC-experimental.bin"
m = v.lgb.Booster(model_file=str(base))
base_trees = m.num_trees()

# Sufficient-evidence healthy TCP transfers (> 64 KiB): bulk + mid-size downloads.
# Strictly excludes UDP, idle (<64 KiB), degraded/lossy routes, high RTT, and short transfers.
gates = [
    (16, 0.5, True),
    (15, 0.5, False),
    (1, 0.5, False),
    (0, 7.5, True),
    (17, 0.002, False),
    (18, 0.002, False),
    (8, np.log1p(0.0625), True),
    (12, 0.0, True),
    (23, 0.0, False),
]

# Features capturing current speed vs historical speed, freshness, volume, duration, RTT.
features = [2, 3, 8, 9, 10, 11, 12, 13, 14, 17, 18, 24]


def predict(x):
    return m.predict(v.T(x), num_threads=1)


def eligible(x):
    ok = np.ones(len(x), dtype=bool)
    for i, c, more in gates:
        ok &= (x[:, i] > c) == more
    return ok


def bulk_stale_cohort(seed, n=20000):
    """Healthy TCP transfers covering bulk (0.25-8 MiB), mid-size, cold & stale history."""
    r = np.random.default_rng(seed)
    x = np.zeros((n, 30))
    x[:, 16] = 1.0
    x[:, 0] = r.integers(8, 300, n)
    dl_mb = np.repeat(np.exp(r.uniform(np.log(0.1), np.log(8.0), n // 25)), 25)
    rate_kb = np.exp(r.uniform(np.log(40.0), np.log(16000.0), n))
    # Mix cold history (hist=0), fresh matching history, and stale misleading history.
    mode = r.integers(0, 3, n)
    hist_kb = np.where(
        mode == 0,
        0.0,
        np.where(mode == 1, rate_kb * r.uniform(0.7, 1.3, n), np.exp(r.uniform(np.log(64.0), np.log(24000.0), n))),
    )
    age_s = np.where(mode == 2, np.exp(r.uniform(np.log(3600.0), np.log(86400.0), n)), np.exp(r.uniform(np.log(1.0), np.log(600.0), n)))
    rtt = r.uniform(12.0, 140.0, n)
    conn = rtt * r.uniform(0.65, 1.25, n)
    loss = r.uniform(0.0, 0.002, n)
    cumul = np.minimum(loss * r.uniform(0.5, 1.3, n), 0.002)
    up_mb = dl_mb * r.uniform(0.005, 0.05, n)
    dur_s = conn / 1000.0 + (dl_mb * 1024.0) / rate_kb
    dur_min = dur_s / 60.0
    x[:, [2, 3, 4, 8, 10, 11, 12, 14, 24]] = np.log1p(
        np.column_stack([conn, rtt, up_mb, dl_mb, rate_kb, hist_kb, dur_min, age_s, (dl_mb + up_mb) / dur_min])
    )
    x[:, 17] = loss
    x[:, 18] = cumul
    x[:, 23] = -up_mb / dl_mb

    # Physics-grounded completion utility: actual transfer time + low loss.
    # Completely ignores stale history!
    y = np.exp(-15.0 * loss) / (1.0 + dur_s / 2.0)
    return x, y


def metrics(p, q, y):
    a, b = v.ranking(p, y), v.ranking(q, y)
    return {
        "delta": {k: float(np.mean(b[k] - a[k])) for k in a},
        "flips": int(np.sum((p < 0.4) != (q < 0.4))),
        "changed": int(np.sum(p != q)),
    }


def acceptable(d):
    return (
        d["flips"] == 0
        and d["delta"]["pair"] >= -1e-12
        and d["delta"]["ndcg"] >= -1e-12
        and d["delta"]["regret"] <= 1e-12
    )


def legacy(fn, seeds):
    res = []
    for seed in seeds:
        x, calc = v.dataset(seed)
        p = predict(x)
        q = p + fn(x)
        a, _ = calc(p)
        b, _ = calc(q)
        res.append(
            {
                "seed": seed,
                "veto": v.guard(a, b),
                "flips": int(np.sum((p < 0.4) != (q < 0.4))),
                "changed": int(np.sum(p != q)),
                "delta": {k: float(b[k] - a[k]) for k in ("pair", "ndcg", "regret", "ad", "ood", "rho")},
            }
        )
    return res


def lambda_objective(base_scores):
    def objective(residual, dataset):
        y = dataset.get_label().reshape(-1, 25)
        s = (base_scores + residual).reshape(-1, 25)
        grad = np.zeros_like(s)
        hess = np.zeros_like(s)
        ii, jj = np.triu_indices(25, 1)
        for g in range(len(s)):
            dy = y[g, ii] - y[g, jj]
            mask = np.abs(dy) > 0.002
            if not np.any(mask):
                continue
            sign = np.sign(dy[mask])
            weight = np.abs(dy[mask])
            margin = np.clip(sign * (s[g, ii[mask]] - s[g, jj[mask]]), -30.0, 30.0)
            prob = 1.0 / (1.0 + np.exp(margin))
            lam = weight * prob
            hes = weight * prob * (1.0 - prob) * 2.0
            np.add.at(grad[g], ii[mask], -sign * lam)
            np.add.at(grad[g], jj[mask], sign * lam)
            np.add.at(hess[g], ii[mask], hes)
            np.add.at(hess[g], jj[mask], hes)
        return grad.ravel(), np.maximum(hess.ravel(), 1e-5)

    return objective


# Build the exact two conflict probes so we track margin improvement directly!
def conflict_pair(good_kw, bad_kw):
    def row(kw):
        x = np.zeros((1, 30))
        x[0, 0] = kw.get("success", 50)
        x[0, 1] = kw.get("failure", 0)
        conn = kw["conn"]
        rtt = kw["rtt"]
        up_mb = kw.get("up_mb", 0.01)
        dl_mb = kw["dl_mb"]
        rate_kb = kw["rate_kb"]
        hist_kb = kw["hist_kb"]
        age_s = kw["age_s"]
        dur_min = (conn / 1000.0 + (dl_mb * 1024.0) / rate_kb) / 60.0
        x[0, [2, 3, 4, 8, 10, 11, 12, 14, 24]] = np.log1p(
            [conn, rtt, up_mb, dl_mb, rate_kb, hist_kb, dur_min, age_s, (up_mb + dl_mb) / dur_min]
        )
        x[0, 16] = 1.0
        x[0, 23] = -up_mb / dl_mb
        return x

    return row(good_kw), row(bad_kw)


bulk_g, bulk_b = conflict_pair(
    dict(rtt=90, conn=80, dl_mb=2.0, rate_kb=2500, hist_kb=2500, age_s=10),
    dict(rtt=25, conn=25, dl_mb=2.0, rate_kb=64, hist_kb=64, age_s=10),
)
stale_g, stale_b = conflict_pair(
    dict(success=10, rtt=35, conn=30, dl_mb=0.25, rate_kb=1200, hist_kb=0, age_s=5),
    dict(success=100, rtt=35, conn=30, dl_mb=0.25, rate_kb=125, hist_kb=6400, age_s=86400),
)

x, y = bulk_stale_cohort(5312001, 25000)
base_scores = predict(x)
train_x = v.T(x)[:, features]
dset = v.lgb.Dataset(train_x, label=y, free_raw_data=False)

trials = []
candidates = []
for depth in (2, 3, 4):
    learner = v.lgb.train(
        {
            "verbosity": -1,
            "num_threads": 2,
            "max_depth": depth,
            "num_leaves": 2**depth,
            "min_data_in_leaf": 200,
            "learning_rate": 1.0,
            "lambda_l2": 25.0,
            "seed": 5312,
            "feature_pre_filter": False,
            "objective": lambda pred, data: lambda_objective(base_scores)(pred, data),
        },
        dset,
        num_boost_round=1,
    )
    tree = learner.dump_model()["tree_info"][0]["tree_structure"]
    if "split_index" not in tree:
        continue
    for amp in (0.0025, 0.005, 0.0075, 0.01, 0.02, 0.04, 0.08, 0.16):
        def fn(a, learner=learner, amp=amp):
            return eligible(a) * np.clip(learner.predict(v.T(a)[:, features], num_threads=1), -amp, amp)

        val = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (bulk_stale_cohort(s, 12500) for s in (5313001, 5313011, 5313021))]
        lv = legacy(fn, (5314001, 5314011, 5314021))
        bm = float((predict(bulk_g) + fn(bulk_g) - (predict(bulk_b) + fn(bulk_b)))[0])
        sm = float((predict(stale_g) + fn(stale_g) - (predict(stale_b) + fn(stale_b)))[0])
        ok_val = (
            all(acceptable(z) for z in val)
            and sum(z["delta"]["pair"] for z in val) > 0
            and not any(z["veto"] or z["flips"] for z in lv)
        )
        trials.append(
            {
                "depth": depth,
                "amp": amp,
                "bulk_margin": bm,
                "stale_margin": sm,
                "validation": val,
                "legacy_validation": lv,
                "passed": ok_val,
            }
        )
        if ok_val:
            candidates.append((sum(z["delta"]["pair"] for z in val), depth, amp, tree, fn, val, lv, bm, sm))

report = {
    "base_model": base.name,
    "base_trees": base_trees,
    "base_bulk_margin": float((predict(bulk_g) - predict(bulk_b))[0]),
    "base_stale_margin": float((predict(stale_g) - predict(stale_b))[0]),
    "trials": trials,
    "accepted": False,
    "release_eligible": False,
    "method": "exportable bulk-throughput & stale-history pairwise logistic lambda residual",
}

if candidates:
    _, depth, amp, tree, fn, val, lv, bm, sm = max(candidates, key=lambda t: t[0])
    hold = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (bulk_stale_cohort(s, 12500) for s in (5324001, 5324011, 5324021))]
    lh = legacy(fn, (5325001, 5325011, 5325021))
    report.update(
        selected={"depth": depth, "amp": amp, "bulk_margin": bm, "stale_margin": sm, "validation": val, "legacy_validation": lv},
        holdout=hold,
        legacy_holdout=lh,
    )
    if (
        all(acceptable(z) for z in hold)
        and sum(z["delta"]["pair"] for z in hold) > 0
        and not any(z["veto"] or z["flips"] for z in lh)
    ):
        def convert(t):
            if "leaf_value" in t:
                return float(np.clip(t["leaf_value"], -amp, amp))
            return (features[t["split_feature"]], float(t["threshold"]), convert(t["left_child"]), convert(t["right_child"]))

        node = convert(tree)
        for i, c, more in reversed(gates):
            z = np.zeros((1, 30))
            z[0, i] = c
            node = (i, float(v.T(z)[0, i]), 0.0, node) if more else (i, float(v.T(z)[0, i]), node, 0.0)
        block = v.serialize(node, base_trees, scaled=True)
        raw = m.model_to_string()
        raw = re.sub(r"tree_sizes=.*", lambda z: z.group() + " " + str(len(block)), raw)
        candidate = v.lgb.Booster(model_str=raw.replace("end of trees", block + "end of trees", 1))
        tmp = out / "BulkStale-unverified.tmp"
        v.h.save_with_transforms(candidate, str(tmp), v.tf)
        candidate = v.lgb.Booster(model_file=str(tmp))
        assert candidate.num_trees() == base_trees + 1
        assert candidate.dump_model()["tree_info"][:base_trees] == m.dump_model()["tree_info"]
        assert tmp.stat().st_size <= 110 * 1024
        for seed in (5326001, 5326011):
            a, _ = bulk_stale_cohort(seed, 10000)
            np.testing.assert_allclose(candidate.predict(v.T(a), num_threads=1), predict(a) + fn(a), rtol=0, atol=1e-12)
            lx, _ = v.dataset(seed)
            np.testing.assert_allclose(candidate.predict(v.T(lx), num_threads=1), predict(lx) + fn(lx), rtol=0, atol=1e-12)
        target = out / "BulkStale-experimental.bin"
        tmp.rename(target)
        report.update(accepted=True, sha=v.sha(target), bytes=target.stat().st_size, trees=candidate.num_trees())

(out / "bulk-stale-residual.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2, allow_nan=False))
