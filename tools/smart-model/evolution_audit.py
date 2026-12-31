"""Evaluate live probe logs and fail closed on missing measurements."""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from evolution import T, guard, inc, model, sha
from scipy.stats import spearmanr

out = Path(sys.argv[1])
if not __debug__:
    raise RuntimeError("guard checks require normal Python mode")
tr = json.loads((out / "trials.json").read_text())
raw = (out / "arm.log").read_text()
paired = "--supported" in sys.argv
if paired and "--continuous" not in sys.argv:
    raise ValueError("supported requires continuous")
names = (
    ["baseline", "Balanced"] if paired else ["baseline", "Lite", "Balanced", "Quality"]
)
r = {"models": {}, "network": {}}
rows = []
for f, n in [("physical", 26), ("bulk", 8), ("fifo", 24)] + (
    [("blind", 7)] if "--continuous" in sys.argv else []
):
    with (
        (out if paired else Path(__file__).parent / "evolution") / (f + ".csv")
    ).open() as fp:
        group = list(csv.DictReader(fp))
    assert len({z["profile"] for z in group}) == n
    assert len(group) == len({(z["profile"], int(z["rep"])) for z in group}) == 30 * n
    assert all(0 <= int(z["rep"]) < 30 for z in group)
    rows.extend(group)
for k in sorted({z["profile"] for z in rows}):
    s = [v for v in rows if v["profile"] == k]
    r["network"][k] = {
        a: statistics.median(float(v[a]) for v in s)
        for a in ("loaded_us", "unloaded_us", "up_us", "down_us", "cap_mbps")
        if s[0][a]
    }
    r["network"][k]["drops"] = sum(int(v["miss"]) for v in s)
    if s[0]["unloaded_us"]:
        r["network"][k]["inflation_us"] = statistics.median(
            float(v["loaded_us"]) - float(v["unloaded_us"]) for v in s
        )
tcp = [v for v in rows if v["proto"] == "tcp"]
# Each direction is observed sequentially. History here is an explicit assumption.
mat = np.zeros((len(tcp), 30))
for i, z in enumerate(tcp):
    size = int(z["bytes"]) * int(z["flows"])
    up, down = float(z["up_us"]) / 1e6, float(z["down_us"]) / 1e6
    mat[i, [0, 16]] = 20, 1
    mat[i, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24]] = np.log1p(
        [
            float(z["unloaded_us"]) / 1000,
            float(z["loaded_us"]) / 1000,
            size / 2**20,
            5,
            size / 1024 / up,
            2000,
            size / 2**20,
            50,
            size / 1024 / down,
            8000,
            (up + down) / 60,
            10,
            5,
            120 * size / 2**20 / (up + down),
        ]
    )
    mat[i, 23] = -1
for name in names:
    f = inc if name == "baseline" else out / (name + ".bin")
    m = model if name == "baseline" else lgb.Booster(model_file=str(f))
    samples = raw.split("\n" + name + "\n")[1:]
    assert len(samples) == (2 if paired else 1)
    parts = [sample.split("\nPASS", 2) for sample in samples]
    if paired:
        assert all("100000 exact" in j[0] and len(j) == 3 for j in parts)
    log = ["\n".join(j[i] for j in parts) for i in range(2)]
    assert "100000 exact" in log[0] and "FAIL" not in raw
    heap, alloc = map(int, re.search(r"heap=(\d+) loadalloc=(\d+)", log[0]).groups())
    rss = list(map(int, re.findall(r"VmRSS:\s+(\d+)", log[0])))
    assert len(rss) == 3 * len(parts)
    heaps = [int(h) for h in re.findall("heap=([0-9]+)", log[0])]
    assert len(heaps) == len(parts)
    heap = max(heaps)
    vals = np.array(
        re.findall(
            r"(\d+) ns/op\s+([\d.]+) CPU%\s+(\d+) B/op\s+(\d+) allocs/op", log[1]
        ),
        float,
    )
    assert vals.shape == (5 * len(parts), 4)
    d = {
        "sha": sha(f),
        "bytes": f.stat().st_size,
        "heap": heap,
        "loadAlloc": alloc,
        "rssKiB": rss,
        "parity": 100000,
        "trees": m.num_trees(),
    }
    d.update(
        zip(("ns", "cpu", "bytesOp", "allocsOp"), np.median(vals, axis=0).tolist())
    )
    for prior in ("default", "cold", "tripledPeak"):
        q = mat.copy()
        if prior == "cold":
            q[:, [0, 5, 7, 9, 11, 13]] = [2, 0, 0, 0, 0, 0]
        if prior == "tripledPeak":
            q[:, [6, 10]] = np.log1p(3 * np.expm1(q[:, [6, 10]]))
        p = m.predict(T(q), num_threads=3)
        scores = {
            k: float(np.mean([v for v, row in zip(p, tcp) if row["profile"] == k]))
            for k in sorted({row["profile"] for row in tcp})
        }
        d[prior] = scores
        for pref in ["fixed", "adaptive", "bulk"] + (
            ["blind"] if "--continuous" in sys.argv else []
        ):
            curve = [
                scores[k]
                for k in sorted(
                    (k for k in scores if k.startswith(pref) and "Rho" not in k),
                    key=lambda a: float(a[len(pref) :]),
                )
            ]
            scores[pref + "Rho"] = (
                float(spearmanr(range(len(curve)), curve).statistic)
                if np.ptp(curve) > 1e-12
                else 0
            )
    d["veto"] = []
    if name != "baseline":
        assert d["sha"] == tr[name]["sha256"]
        for seed in (42, 101, 303, 509, 719):
            tests = tr["trials"][name + str(seed)]
            assert (
                len(tests)
                == len(tr["baseline"])
                == (12 if paired else 7 if "--continuous" in sys.argv else 5)
            )
            for i, (ref, z) in enumerate(zip(tr["baseline"], tests)):
                assert z["veto"] == guard(ref, z)
                d["veto"].extend(f"{seed}/{i}/{k}" for k in z["veto"])
        if heap > 70 * 1024:
            d["veto"].append("heap")
        b = r["models"]["baseline"]
        for metric in ["ns", "allocsOp", "bytesOp"]:
            if d[metric] > b[metric]:
                d["veto"].append(metric)
        for prior in ("default", "cold", "tripledPeak"):
            for pref in ("fixedRho", "adaptiveRho", "bulkRho") + (
                ("blindRho",) if "--continuous" in sys.argv else ()
            ):
                if d[prior][pref] < b[prior][pref]:
                    d["veto"].append(prior + "/" + pref)
        if "--continuous" in sys.argv and d["default"]["blindRho"] <= max(
            0, b["default"]["blindRho"]
        ):
            d["veto"].append("blindRho")
        if d["default"]["bulkRho"] <= b["default"]["bulkRho"]:
            d["veto"].append("no independent throughput gain")
    if paired and name != "baseline":
        stress = json.loads((out / "stress.json").read_text())
        assert stress["sha"] == d["sha"]
        d["veto"].extend(stress["veto"])
        holdout = json.loads((out / "holdout.json").read_text())
        assert holdout["sha"] == d["sha"]
        d["veto"].extend("holdout/" + v for v in holdout["veto"])
        extra = (out / "active.log").read_text()
        assert "100000 exact" in extra and "FAIL" not in extra and "PASS" in extra
        d["activeParity"] = 100000
        if "sourceSha" in tr[name]:
            replay = json.loads((out / "replay.json").read_text())
            assert replay["sha"] == d["sha"] and len(replay["tests"]) == 12
            assert all(
                t["exactSnapshots"] == 19500 and t["ladderChanged"] > 0
                for t in replay["tests"]
            )
            d["replayed"] = len(replay["tests"])
        if any(
            z["changedAboveThreshold"] for tests in tr["trials"].values() for z in tests
        ):
            d["veto"].append("block change")
    r["models"][name] = d
    print(
        name,
        heap,
        rss,
        d["ns"],
        [round(d["default"][k + "Rho"], 4) for k in ("fixed", "adaptive", "bulk")],
        len(d["veto"]),
    )


# Minimize resource and regret coordinates, maximize all quality coordinates.
def objectives(n):
    z = r["models"][n]
    v = tr["baseline"] if n == "baseline" else tr["trials"][n + "42"]
    return np.array(
        [z["heap"], z["ns"], z["bytes"], z["allocsOp"], -z["default"]["bulkRho"]]
        + [
            np.mean([s[k] for s in v]) * sign
            for sign, keys in [
                (1, ["ad", "regret", "idle", "hr", "recovery"]),
                (-1, ["pair", "ndcg", "ood", "stall", "rho"]),
            ]
            for k in keys
        ]
    )


r["pareto"] = [
    n
    for n in names
    if not any(
        (objectives(k) <= objectives(n)).all() and (objectives(k) < objectives(n)).any()
        for k in names
    )
]
r["eligible"] = [n for n in names if not r["models"][n]["veto"]]
with (out / "audit.json").open("x") as f:
    json.dump(r, f, indent=2, allow_nan=False)
