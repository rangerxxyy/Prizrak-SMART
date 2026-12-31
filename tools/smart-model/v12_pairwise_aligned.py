"""Exportable healthy-regime pairwise Lambda residual on top of frozen PRMC.

Fixes two bugs discovered in the v1.2 audit:
1. No non-exportable runtime base-score gate (|base - 0.4| > amp). Threshold-0.4
   safety is enforced strictly via exportable feature-space gates and verified
   directly on the exported LightGBM Booster.
2. Exact scaled-space thresholds preserved during serialization (no blind expm1).

Also narrows the residual to healthy TCP transfers with low observed loss and
reasonable RTT/connect latency so it does not fight degraded/all-degraded/stall
calibration. Strict multi-seed validation + untouched holdout + legacy guards.
"""

import json
import re
import sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out = Path(sys.argv[1])
base = out / "PRMC-experimental.bin"
m = v.lgb.Booster(model_file=str(base))
assert m.num_trees() == 59

# Feature indices available inside the exportable residual tree.
# 2:connect, 3:rtt, 8:download_mb, 9:hist_vol, 10:peak_speed, 11:hist_speed,
# 12:duration_min, 13:hist_duration_min, 14:last_used_s, 17:loss, 18:cumul_loss,
# 23:traffic_ratio, 24:traffic_density
features = [2, 3, 8, 9, 10, 11, 12, 13, 14, 17, 18, 23, 24]

# Strictly exportable feature-space gate (healthy TCP, adequate evidence,
# low loss, bounded RTT/connect latency) to guarantee zero flips around 0.4.
gates = [
    (16, 0.5, True),
    (15, 0.5, False),
    (1, 0.5, False),
    (0, 7.5, True),
    (17, 0.002, False),
    (18, 0.002, False),
    (2, np.log1p(100.0), False),
    (3, np.log1p(140.0), False),
    (8, np.log1p(0.0625), True),
    (12, 0.0, True),
    (12, np.log1p(10.0 / 60.0), False),
    (23, 0.0, False),
]


def predict(x):
    return m.predict(v.T(x), num_threads=1)


def eligible(x):
    ok = np.ones(len(x), dtype=bool)
    for i, c, more in gates:
        ok &= (x[:, i] > c) == more
    return ok


def cohort(seed, n=15000):
    """Completed healthy TCP transfers (25-route matched groups)."""
    r = np.random.default_rng(seed)
    x = np.zeros((n, 30))
    x[:, 16] = 1.0
    x[:, 0] = r.integers(8, 400, n)
    size = np.repeat(r.uniform(128.0, 4096.0, n // 25), 25)
    rate = np.exp(r.uniform(np.log(64.0), np.log(16000.0), n))
    hist = np.exp(r.uniform(np.log(64.0), np.log(24000.0), n))
    age = np.exp(r.uniform(np.log(1.0), np.log(86400.0), n))
    rtt = r.uniform(10.0, 135.0, n)
    conn = rtt * r.uniform(0.65, 1.25, n)
    conn = np.minimum(conn, 99.0)
    loss = r.uniform(0.0, 0.002, n)
    duration = conn / 1000.0 + size / rate
    up = size * r.uniform(0.01, 0.08, n)
    hvol = r.uniform(4.0, 64.0, n)
    hdur = hvol * 1024.0 / (hist * 0.6) / 60.0
    x[:, [2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 24]] = np.log1p(
        np.column_stack(
            [
                conn,
                rtt,
                up / 1024.0,
                size / 1024.0,
                hvol,
                rate,
                hist,
                duration / 60.0,
                hdur,
                age,
                (size + up) * 60.0 / 1024.0 / duration,
            ]
        )
    )
    x[:, 17] = loss
    x[:, 18] = np.minimum(loss * r.uniform(0.5, 1.2, n), 0.002)
    x[:, 23] = -up / size
    y = np.exp(-12.0 * loss) / (1.0 + duration / 1.5)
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
                "delta": {
                    k: float(b[k] - a[k])
                    for k in ("pair", "ndcg", "regret", "ad", "ood", "rho")
                },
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


x, y = cohort(2312001, 30000)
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
            "min_data_in_leaf": 250,
            "learning_rate": 1.0,
            "lambda_l2": 30.0,
            "seed": 2312,
            "feature_pre_filter": False,
            "objective": lambda pred, data: lambda_objective(base_scores)(pred, data),
        },
        dset,
        num_boost_round=1,
    )
    tree = learner.dump_model()["tree_info"][0]["tree_structure"]
    if "split_index" not in tree:
        continue
    for amp in (0.0025, 0.005, 0.01, 0.02, 0.04):
        def fn(a, learner=learner, amp=amp):
            return eligible(a) * np.clip(
                learner.predict(v.T(a)[:, features], num_threads=1), -amp, amp
            )

        validation = []
        for seed in (2313001, 2313011, 2313021):
            a, b = cohort(seed)
            p = predict(a)
            validation.append(metrics(p, p + fn(a), b))
        lv = legacy(fn, (2314001, 2314011, 2314021))
        ok_val = (
            all(acceptable(z) for z in validation)
            and sum(z["delta"]["pair"] for z in validation) > 0
            and not any(z["veto"] or z["flips"] for z in lv)
        )
        trials.append(
            {
                "depth": depth,
                "amp": amp,
                "validation": validation,
                "legacy_validation": lv,
                "passed": ok_val,
            }
        )
        if ok_val:
            candidates.append(
                (sum(z["delta"]["pair"] for z in validation), depth, amp, tree, fn, validation, lv)
            )

report = {
    "trials": trials,
    "accepted": False,
    "release_eligible": False,
    "method": "exportable healthy-TCP gated pairwise logistic lambda residual",
    "gates": [[i, float(c), bool(more)] for i, c, more in gates],
}

if candidates:
    _, depth, amp, tree, fn, validation, lv = max(candidates, key=lambda t: t[0])
    hold = []
    for seed in (2324001, 2324011, 2324021):
        a, b = cohort(seed)
        p = predict(a)
        hold.append(metrics(p, p + fn(a), b))
    lh = legacy(fn, (2325001, 2325011, 2325021))
    report.update(
        selected={"depth": depth, "amp": amp, "validation": validation, "legacy_validation": lv},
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
            # Learner splits in v.T()-transformed feature space; scaled=True preserves them verbatim.
            return (
                features[t["split_feature"]],
                float(t["threshold"]),
                convert(t["left_child"]),
                convert(t["right_child"]),
            )

        node = convert(tree)
        for i, c, more in reversed(gates):
            z = np.zeros((1, 30))
            z[0, i] = c
            c_scaled = float(v.T(z)[0, i])
            node = (i, c_scaled, 0.0, node) if more else (i, c_scaled, node, 0.0)
        block = v.serialize(node, 59, scaled=True)
        raw = m.model_to_string()
        raw = re.sub(r"tree_sizes=.*", lambda z: z.group() + " " + str(len(block)), raw)
        candidate = v.lgb.Booster(model_str=raw.replace("end of trees", block + "end of trees", 1))
        tmp = out / "PairwiseAligned-unverified.tmp"
        v.h.save_with_transforms(candidate, str(tmp), v.tf)
        candidate = v.lgb.Booster(model_file=str(tmp))
        assert candidate.num_trees() == 60
        assert candidate.dump_model()["tree_info"][:59] == m.dump_model()["tree_info"]
        assert tmp.stat().st_size <= 110 * 1024
        for seed in (2326001, 2326011):
            a, _ = cohort(seed)
            np.testing.assert_allclose(
                candidate.predict(v.T(a), num_threads=1),
                predict(a) + fn(a),
                rtol=0,
                atol=1e-12,
            )
            # Also verify on legacy cohort (including degraded/high-RTT/idle rows).
            lx, _ = v.dataset(seed)
            np.testing.assert_allclose(
                candidate.predict(v.T(lx), num_threads=1),
                predict(lx) + fn(lx),
                rtol=0,
                atol=1e-12,
            )
        target = out / "PairwiseAligned-experimental.bin"
        tmp.rename(target)
        report.update(
            accepted=True,
            sha=v.sha(target),
            bytes=target.stat().st_size,
            trees=candidate.num_trees(),
        )

(out / "pairwise-aligned.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2, allow_nan=False))
