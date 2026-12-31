"""Exercise the added branch with varied completion times, including bursty peaks."""

import json
import sys
from pathlib import Path

import numpy as np
from evolution import T, lgb, ranking, root, score, sha

out = Path(sys.argv[1])
holdout = "--holdout" in sys.argv
vectors = []
candidate = out / "Balanced.bin"
models = {"baseline": score}
for k, path in [
    ("previous", root / "evolution/final/Balanced.bin"),
    ("new", candidate),
]:
    m = lgb.Booster(model_file=str(path))
    models[k] = lambda x, m=m: m.predict(T(x), num_threads=3)
report = {"sha": sha(candidate), "veto": []}
for j, case in enumerate(
    ["sustained", "variable", "burst", "idle", "highRTT", "degraded"]
):
    rng = np.random.default_rng((777416 if holdout else 413500) + j)
    n = 25000
    x = np.zeros((n, 30))
    x[:, 16] = 1
    x[:, 0] = rng.integers(10, 500, n)
    x[:, 17:19] = rng.uniform(0, 0.002, (n, 2))
    if case == "degraded":
        x[:, 17] = rng.uniform(0.02, 0.15, n)
    rtt = rng.uniform(8, 95, n) if case != "highRTT" else rng.uniform(165, 420, n)
    conn = rtt * rng.uniform(0.6, 1.3, n)
    size = np.repeat(rng.uniform(70, 240, n // 25), 25)
    goodput = np.exp(rng.uniform(np.log(90), np.log(12000), n))
    peak = goodput * rng.uniform(1, 1.45 if case == "sustained" else 3, n)
    if case == "burst":
        peak = goodput * rng.uniform(10, 40, n)
    if case == "idle":
        size *= 0.01
    duration = conn / 1000 + size / goodput
    up = size * rng.uniform(0.01, 0.1, n)
    x[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24]] = np.log1p(
        np.column_stack(
            [
                conn,
                rtt,
                up / 1024,
                np.full(n, 2),
                up / duration * 1.5,
                np.full(n, 1000),
                size / 1024,
                np.full(n, 32),
                peak,
                np.maximum(peak, 8000),
                duration / 60,
                np.full(n, 10),
                np.full(n, 3),
                (up + size) * 60 / 1024 / duration,
            ]
        )
    )
    x[:, 23] = -up / size
    # Utility based on observed completion time, not the peak available to SMART.
    y = 1 / (1 + duration / 0.2)
    scores = {k: f(x) for k, f in models.items()}
    if holdout and j < 4:
        vectors.append(np.column_stack([x, scores["new"]]))
    d = {}
    for k, p in scores.items():
        d[k] = {key: float(v.mean()) for key, v in ranking(p, y).items()}
        d[k]["changed"] = int(sum(p != scores["baseline"]))
        d[k]["blockFlips"] = int(sum((p < 0.4) != (scores["baseline"] < 0.4)))
    if case in ("sustained", "variable"):
        for metric, sign in [("ndcg", 1), ("pair", 1), ("regret", -1)]:
            if sign * (d["new"][metric] - d["baseline"][metric]) < 0:
                report["veto"].append(case + "/" + metric)
        if not d["new"]["changed"]:
            report["veto"].append(case + "/inactive")
    elif d["new"]["changed"]:
        report["veto"].append(case + "/unexpected correction")
    if d["new"]["blockFlips"]:
        report["veto"].append(case + "/block")
    report[case] = d
    print(
        case,
        d["new"]["changed"],
        [round(d["new"][k] - d["baseline"][k], 6) for k in ("ndcg", "pair", "regret")],
    )
print(report["veto"])
if holdout:
    path = out.parent / "active.vec"
    data = np.vstack(vectors).astype("<f8")
    if path.exists():
        np.testing.assert_array_equal(
            np.fromfile(path, dtype="<u8"), data.view("<u8").ravel()
        )
    else:
        with path.open("xb") as f:
            data.tofile(f)
with (out / ("holdout.json" if holdout else "stress.json")).open("x") as f:
    json.dump(report, f, indent=2, allow_nan=False)
