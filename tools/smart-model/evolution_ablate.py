"""Independent ablations, cold-start and reliability stress tests."""

import json
import sys
from pathlib import Path

import numpy as np
from evolution import dataset, fit, gates, guard, mask, score
from scipy.stats import beta

out = Path(sys.argv[1])
r = {}
rng = np.random.default_rng(55021)
# Learn a fleet prior on a disjoint sample by matching factorial moments.
p = rng.beta(5, 2, 10000)
s = rng.binomial(20, p)
mu = s.mean() / 20
v = (s * (s - 1)).mean() / 380 - mu**2
tau = mu * (1 - mu) / v - 1
a, b = mu * tau, (1 - mu) * tau


def reliability(s, n):
    f = s / n
    z = 1.96
    return {
        "raw": f,
        "EB": (s + a) / (n + a + b),
        "beta": (s + 1) / (n + 2),
        "wilson": (
            f + z * z / (2 * n) - z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n))
        )
        / (1 + z * z / n),
        "lower": beta.ppf(0.025, s + 1, n - s + 1),
    }


r["prior"] = [a, b]
r["probes"] = {}
for s, n in ((1, 1), (1, 10), (5, 10), (10, 100), (100, 1000)):
    x = np.zeros((1, 30))
    x[0, [0, 1, 16]] = s, n - s, 1
    r["probes"][f"{s}/{n}"] = {
        **reliability(s, n),
        "CI": beta.ppf([0.025, 0.975], s + 1, n - s + 1).tolist(),
        "productionEligible": n >= 2,
        "rawScore": float(score(x)[0]),
    }
for case, ab in [("fleet", (5, 2)), ("shift", (2, 5))]:
    p = rng.beta(*ab, 20000)
    n = rng.choice([1, 10, 100, 1000], len(p))
    s = rng.binomial(n, p)
    y = rng.binomial(1, p)
    r[case] = {}
    for k, pred in reliability(s, n).items():
        keys = np.minimum(9, (pred * 10).astype(int))
        r[case][k] = {
            "brier": float(np.mean((pred - y) ** 2)),
            "ece": float(
                sum(abs((pred - y)[keys == i].sum()) for i in range(10)) / len(y)
            ),
        }
# Stress the exact baseline on identical inputs. One operator per intervention.
x, fn = dataset(531457)
pred = score(x)
ref, _ = fn(pred)
r["baseline"] = ref
s, f = x[:, 0], x[:, 1]
n = np.maximum(s + f, 1)
u, d, hist, vol, duration, age, rtt, conn = np.expm1(
    x[:, [6, 10, 11, 8, 12, 14, 3, 2]]
).T
loss = x[:, 17]
past = x[:, 18]
speed = np.log1p(d) - np.log1p(hist)
conf = n / (n + 10)
evidence = np.minimum(1, vol / 0.15) * np.minimum(1, duration * 60 / 0.25)
active = (x[:, 16] > 0) & (vol > 0.0625) & (pred > 0.8) & (loss < 0.005) & (rtt < 140)
base = 0.025 * np.tanh((x[:, 10] - 5) / 3)
risk = np.maximum(loss - past, 0) * np.log1p(rtt)
delta = {
    "absolute": base,
    "relative": 0.025 * np.tanh(speed / 3),
    "confidence": base * conf,
    "volume": base * evidence,
    "nonlinear": base / (1 + risk * 12),
    "rtt_connect": base / (1 + np.abs(np.log1p(rtt) - np.log1p(conn))),
    "asymmetric": base * np.minimum(1, (u + 1) / (np.expm1(x[:, 7]) * 0.1 + 1)),
    "age": base * np.exp(-age / 86400),
    "adaptive": 0.025
    * np.tanh(
        (speed - np.median(speed[active]))
        / (np.median(abs(speed[active] - np.median(speed[active]))) + 1e-6)
    ),
    "stability": base * np.exp(-abs(loss - past) * 30),
    "bounded": np.clip(base, -0.008, 0.008),
    "uncertainty": base
    * (1 - (beta.ppf(0.975, s + 1, f + 1) - beta.ppf(0.025, s + 1, f + 1))),
}
for k, v in reliability(s, n).items():
    delta[k] = base * v
edges, w, p, mid = fit(42, 24)
idx = np.searchsorted(edges, x[:, 10])
delta.update(
    counterfactual=w[idx],
    monotonic=np.maximum.accumulate(w)[idx],
    distilled=(np.median(p, axis=0) - p.mean())[idx],
    pairwise=(
        np.r_[
            0, np.cumsum(0.012 * np.diff(mid) - np.median(np.diff(p, axis=1), axis=0))
        ]
    )[idx],
)
r["ablation"] = {}
for k, v in delta.items():
    est = pred + active * np.clip(v, -0.12, 0.12)
    d, _ = fn(est)
    d.update(veto=guard(ref, d), changed=int(sum(est != pred)))
    r["ablation"][k] = d
for label, g in [("exact", gates("Balanced"))] + [
    (f"noSlot{i}", [t for t in gates("Balanced") if t[0] != i])
    for i in sorted({t[0] for t in gates("Balanced")})
]:
    est = pred + mask(x, g) * w[idx]
    d, _ = fn(est)
    d.update(veto=guard(ref, d), changed=int(sum(est != pred)))
    r["ablation"][label] = d
# Matched perturbations, replayed with fixed model and common random numbers.
r["noise"] = {}
for sd in (0.05, 0.2, 0.5):
    q = x.copy()
    q[:, [2, 3, 6, 10]] = np.log1p(
        np.expm1(q[:, [2, 3, 6, 10]]) * rng.lognormal(0, sd, (len(x), 4))
    )
    z = score(q)
    r["noise"][sd] = {}
    for name, prediction in [
        ("base", z),
        (
            "residual",
            z + mask(q, gates("Balanced")) * w[np.searchsorted(edges, q[:, 10])],
        ),
    ]:
        r["noise"][sd][name] = fn(prediction)[0]
with (out / "ablation.json").open("x") as f:
    json.dump(r, f, indent=2, allow_nan=False)
