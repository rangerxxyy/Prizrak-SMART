"""Exportable Idle/ultra-small-transfer pairwise Lambda residual.

Targets healthy low-volume TCP connections (< 4 KiB download: SSH, DNS-over-TCP,
WebSocket keep-alive, telemetry, short headers). Intentionally EXCLUDES peak and
historical throughput slots (6, 7, 10, 11) because throughput over < 4 KiB is
dominated by handshake noise and RTT, not channel capacity.

Strictly disjoint from Candidate (4-64 KiB), PairwiseAligned (> 64 KiB),
UDP (is_udp=1), high-RTT idle, and degraded/lossy routes.
"""

import json
import re
import sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out = Path(sys.argv[1])
if (out / "UDP-experimental.bin").exists():
    base = out / "UDP-experimental.bin"
elif (out / "PairwiseAligned-experimental.bin").exists():
    base = out / "PairwiseAligned-experimental.bin"
else:
    base = out / "PRMC-experimental.bin"

m = v.lgb.Booster(model_file=str(base))
base_trees = m.num_trees()

# Statistically meaningful features for < 4 KiB healthy idle connections:
# 0:success, 1:failure, 2:connect, 3:rtt, 12:duration, 14:last_used,
# 17:loss, 18:cumul_loss, 24:traffic_density (NO throughput slots 6,7,10,11).
features = [0, 1, 2, 3, 12, 14, 17, 18, 24]

# Strictly exportable feature-space gates: healthy TCP, < 4 KiB download.
gates = [
    (16, 0.5, True),
    (15, 0.5, False),
    (1, 0.5, False),
    (0, 7.5, True),
    (17, 0.002, False),
    (18, 0.002, False),
    (2, np.log1p(100.0), False),
    (3, np.log1p(140.0), False),
    (8, np.log1p(4.0 / 1024.0), False),
    (12, 0.0, True),
]


def predict(x):
    return m.predict(v.T(x), num_threads=1)


def eligible(x):
    ok = np.ones(len(x), dtype=bool)
    for i, c, more in gates:
        ok &= (x[:, i] > c) == more
    return ok


def idle_cohort(seed, n=15000):
    """Healthy low-volume TCP connections (< 4 KiB) with matched request size."""
    r = np.random.default_rng(seed)
    x = np.zeros((n, 30))
    x[:, 16] = 1.0
    n_success = r.integers(8, 400, n)
    x[:, 0] = n_success
    size_kb = np.repeat(r.uniform(0.05, 3.8, n // 25), 25)
    rtt = r.uniform(10.0, 138.0, n)
    conn = np.minimum(rtt * r.uniform(0.6, 1.25, n), 99.0)
    rate = np.exp(r.uniform(np.log(12.5), np.log(12500.0), n))
    hist = np.exp(r.uniform(np.log(100.0), np.log(20000.0), n))
    age = np.exp(r.uniform(np.log(1.0), np.log(86400.0), n))
    loss = r.uniform(0.0, 0.002, n)
    up = size_kb * r.uniform(0.02, 0.3, n)
    duration = conn / 1000.0 + size_kb / rate
    x[:, [2, 3, 4, 8, 10, 11, 12, 14, 24]] = np.log1p(
        np.column_stack(
            [
                conn,
                rtt,
                up / 1024.0,
                size_kb / 1024.0,
                rate,
                hist,
                duration / 60.0,
                age,
                (size_kb + up) * 60.0 / 1024.0 / duration,
            ]
        )
    )
    x[:, 17] = loss
    x[:, 18] = np.minimum(loss * r.uniform(0.5, 1.3, n), 0.002)
    x[:, 23] = np.where(up > size_kb, size_kb / up, -up / size_kb)

    # For healthy idle/keep-alive, reliability + low RTT/connect/completion time govern quality.
    rel = (n_success + 3.0) / (n_success + 4.0)
    y = rel * np.exp(-15.0 * loss) / (1.0 + rtt / 90.0 + duration / 0.2)
    return x, y


def metrics(p, q, y):
    a, b = v.ranking(p, y), v.ranking(q, y)
    return {
        "base": {k: float(np.mean(a[k])) for k in a},
        "cand": {k: float(np.mean(b[k])) for k in b},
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


x, y = idle_cohort(4312001, 25000)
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
            "seed": 4312,
            "feature_pre_filter": False,
            "objective": lambda pred, data: lambda_objective(base_scores)(pred, data),
        },
        dset,
        num_boost_round=1,
    )
    tree = learner.dump_model()["tree_info"][0]["tree_structure"]
    if "split_index" not in tree:
        continue
    for amp in (0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02):
        def fn(a, learner=learner, amp=amp):
            return eligible(a) * np.clip(learner.predict(v.T(a)[:, features], num_threads=1), -amp, amp)

        val_idle = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (idle_cohort(s, 12500) for s in (4313001, 4313011, 4313021))]
        val_diag = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (v.cohort(s, "idle", 12500) for s in (4313101, 4313111))]
        lv = legacy(fn, (4314001, 4314011, 4314021))
        ok_val = (
            all(acceptable(z) for z in val_idle + val_diag)
            and sum(z["delta"]["pair"] for z in val_idle) > 0
            and not any(z["veto"] or z["flips"] for z in lv)
        )
        trials.append(
            {
                "depth": depth,
                "amp": amp,
                "val_idle": val_idle,
                "val_diag_idle": val_diag,
                "legacy_validation": lv,
                "passed": ok_val,
            }
        )
        if ok_val:
            score_key = sum(z["delta"]["pair"] for z in val_idle) + sum(z["delta"]["pair"] for z in val_diag)
            candidates.append((score_key, depth, amp, tree, fn, val_idle, val_diag, lv))

report = {
    "base_model": base.name,
    "base_trees": base_trees,
    "trials": trials,
    "accepted": False,
    "release_eligible": False,
    "method": "exportable healthy-idle (<4 KiB TCP) pairwise logistic lambda residual",
}

if candidates:
    _, depth, amp, tree, fn, val_idle, val_diag, lv = max(candidates, key=lambda t: t[0])
    hold_idle = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (idle_cohort(s, 12500) for s in (4324001, 4324011, 4324021))]
    hold_diag = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (v.cohort(s, "idle", 12500) for s in (4324101, 4324111))]
    lh = legacy(fn, (4325001, 4325011, 4325021))
    report.update(
        selected={"depth": depth, "amp": amp, "val_idle": val_idle, "val_diag_idle": val_diag, "legacy_validation": lv},
        holdout_idle=hold_idle,
        holdout_diag_idle=hold_diag,
        legacy_holdout=lh,
    )
    if (
        all(acceptable(z) for z in hold_idle + hold_diag)
        and sum(z["delta"]["pair"] for z in hold_idle) > 0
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
        tmp = out / "Idle-unverified.tmp"
        v.h.save_with_transforms(candidate, str(tmp), v.tf)
        candidate = v.lgb.Booster(model_file=str(tmp))
        assert candidate.num_trees() == base_trees + 1
        assert candidate.dump_model()["tree_info"][:base_trees] == m.dump_model()["tree_info"]
        assert tmp.stat().st_size <= 110 * 1024
        # Verify zero interference on UDP and >4 KiB TCP rows + exact parity on idle & legacy.
        for seed in (4326001, 4326011):
            a, _ = idle_cohort(seed, 10000)
            np.testing.assert_allclose(candidate.predict(v.T(a), num_threads=1), predict(a) + fn(a), rtol=0, atol=1e-12)
            ux, _ = v.cohort(seed, "udp", 5000)
            np.testing.assert_array_equal(candidate.predict(v.T(ux), num_threads=1), predict(ux))
            lx, _ = v.dataset(seed)
            np.testing.assert_allclose(candidate.predict(v.T(lx), num_threads=1), predict(lx) + fn(lx), rtol=0, atol=1e-12)
        target = out / "MultiExpert-experimental.bin"
        tmp.rename(target)
        report.update(accepted=True, sha=v.sha(target), bytes=target.stat().st_size, trees=candidate.num_trees())

(out / "idle-residual.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2, allow_nan=False))
