"""Exportable UDP-only pairwise Lambda residual on top of PairwiseAligned (60 trees).

Strictly disjoint from TCP experts (slot 15 > 0.5, slot 16 <= 0.5).
Does NOT apply TCP bulk-throughput logic or invent a jitter feature (no jitter
slot exists in prepareFeatures()). Uses only production UDP-relevant signals:
success, failure, connect_time, rtt, upload/download volume, duration, recency,
acute/cumulative loss, and traffic density.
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

# Exclude TCP peak/history throughput slots; focus on latency, reliability, loss, duration.
# 0:success, 1:failure, 2:connect, 3:rtt, 4:upload, 8:download, 12:duration, 14:last_used,
# 17:loss, 18:cumul_loss, 24:traffic_density
features = [0, 1, 2, 3, 4, 8, 12, 14, 17, 18, 24]

# Strictly exportable feature-space gates: healthy UDP, adequate sample size,
# bounded latency and loss so degraded/stall/block decisions remain untouched.
gates = [
    (15, 0.5, True),
    (16, 0.5, False),
    (1, 0.5, False),
    (0, 7.5, True),
    (17, 0.005, False),
    (18, 0.005, False),
    (2, np.log1p(100.0), False),
    (3, np.log1p(140.0), False),
]


def predict(x):
    return m.predict(v.T(x), num_threads=1)


def eligible(x):
    ok = np.ones(len(x), dtype=bool)
    for i, c, more in gates:
        ok &= (x[:, i] > c) == more
    return ok


def udp_cohort(seed, n=15000, profile="mixed"):
    """Matched 25-route UDP comparison groups (VoIP/QUIC/DNS/gaming-like)."""
    r = np.random.default_rng(seed)
    x = np.zeros((n, 30))
    x[:, 15] = 1.0  # IsUDP
    x[:, 16] = 0.0  # IsTCP
    n_success = r.integers(8, 300, n)
    x[:, 0] = n_success
    if profile == "dns":
        size = np.repeat(r.uniform(0.5, 4.0, n // 25), 25)
    elif profile == "mixed":
        size = np.repeat(r.uniform(2.0, 256.0, n // 25), 25)
    else:
        size = np.repeat(r.uniform(5.0, 63.0, n // 25), 25)

    rtt = r.uniform(10.0, 138.0, n)
    conn = np.minimum(rtt * r.uniform(0.5, 1.15, n), 99.0)
    rate = np.exp(r.uniform(np.log(20.0), np.log(8000.0), n))
    loss = r.uniform(0.0, 0.005, n)
    cumul = np.minimum(loss * r.uniform(0.5, 1.5, n), 0.005)
    age = np.exp(r.uniform(np.log(1.0), np.log(86400.0), n))
    up = size * r.uniform(0.05, 0.6, n)
    duration = conn / 1000.0 + size / rate
    x[:, [2, 3, 4, 8, 10, 12, 14, 24]] = np.log1p(
        np.column_stack(
            [
                conn,
                rtt,
                up / 1024.0,
                size / 1024.0,
                rate,
                duration / 60.0,
                age,
                (size + up) * 60.0 / 1024.0 / duration,
            ]
        )
    )
    x[:, 17] = loss
    x[:, 18] = cumul
    x[:, 23] = np.where(up > size, size / up, -up / size)

    # Bayesian Beta(3, 1) posterior reliability (0 failures in gate) + latency/loss utility.
    # For UDP, RTT and acute loss dominate; throughput only matters via completion time.
    rel = (n_success + 3.0) / (n_success + 4.0)
    y = rel * np.exp(-20.0 * loss - 5.0 * cumul) / (1.0 + rtt / 80.0 + duration / 0.25)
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


x, y = udp_cohort(3312001, 25000, profile="mixed")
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
            "seed": 3312,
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

        val_mixed = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (udp_cohort(s, 12500, "mixed") for s in (3313001, 3313011, 3313021))]
        val_short = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (v.cohort(s, "udp", 12500) for s in (3313101, 3313111))]
        lv = legacy(fn, (3314001, 3314011, 3314021))
        ok_val = (
            all(acceptable(z) for z in val_mixed + val_short)
            and sum(z["delta"]["pair"] for z in val_mixed) > 0
            and not any(z["veto"] or z["flips"] for z in lv)
        )
        trials.append(
            {
                "depth": depth,
                "amp": amp,
                "val_mixed": val_mixed,
                "val_short_udp": val_short,
                "legacy_validation": lv,
                "passed": ok_val,
            }
        )
        if ok_val:
            score_key = sum(z["delta"]["pair"] for z in val_mixed) + sum(z["delta"]["pair"] for z in val_short)
            candidates.append((score_key, depth, amp, tree, fn, val_mixed, val_short, lv))

report = {
    "base_model": base.name,
    "base_trees": base_trees,
    "trials": trials,
    "accepted": False,
    "release_eligible": False,
    "method": "exportable UDP-only gated pairwise logistic lambda residual (no jitter slot claimed)",
}

if candidates:
    _, depth, amp, tree, fn, val_mixed, val_short, lv = max(candidates, key=lambda t: t[0])
    hold_mixed = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (udp_cohort(s, 12500, "mixed") for s in (3324001, 3324011, 3324021))]
    hold_dns = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (udp_cohort(s, 12500, "dns") for s in (3324201, 3324211))]
    hold_short = [metrics(predict(a), predict(a) + fn(a), b) for a, b in (v.cohort(s, "udp", 12500) for s in (3324101, 3324111))]
    lh = legacy(fn, (3325001, 3325011, 3325021))
    report.update(
        selected={"depth": depth, "amp": amp, "val_mixed": val_mixed, "val_short_udp": val_short, "legacy_validation": lv},
        holdout_mixed=hold_mixed,
        holdout_dns=hold_dns,
        holdout_short_udp=hold_short,
        legacy_holdout=lh,
    )
    if (
        all(acceptable(z) for z in hold_mixed + hold_dns + hold_short)
        and sum(z["delta"]["pair"] for z in hold_mixed) > 0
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
        tmp = out / "UDP-unverified.tmp"
        v.h.save_with_transforms(candidate, str(tmp), v.tf)
        candidate = v.lgb.Booster(model_file=str(tmp))
        assert candidate.num_trees() == base_trees + 1
        assert candidate.dump_model()["tree_info"][:base_trees] == m.dump_model()["tree_info"]
        assert tmp.stat().st_size <= 110 * 1024
        # Verify zero interference on TCP rows + exact parity on UDP & legacy rows.
        for seed in (3326001, 3326011):
            a, _ = udp_cohort(seed, 10000, "mixed")
            np.testing.assert_allclose(candidate.predict(v.T(a), num_threads=1), predict(a) + fn(a), rtol=0, atol=1e-12)
            tx, _ = v.cohort(seed, "short", 5000)
            np.testing.assert_array_equal(candidate.predict(v.T(tx), num_threads=1), predict(tx))
            lx, _ = v.dataset(seed)
            np.testing.assert_allclose(candidate.predict(v.T(lx), num_threads=1), predict(lx) + fn(lx), rtol=0, atol=1e-12)
        target = out / "UDP-experimental.bin"
        tmp.rename(target)
        report.update(accepted=True, sha=v.sha(target), bytes=target.stat().st_size, trees=candidate.num_trees())

(out / "udp-residual.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2, allow_nan=False))
