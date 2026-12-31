"""Separate causal simulation, deliberately no extra production inputs."""

import json
import sys
from pathlib import Path

import numpy as np
from evolution import guard

r = {}
for seed in [42, 101, 303, 509, 719]:
    rng = np.random.default_rng(seed)
    for name in [
        "highRTT",
        "transient",
        "queue",
        "down",
        "up",
        "loss",
        "idle",
        "connect",
        "mixed",
    ]:
        # 100 independent paths, 100 time steps. RTT, connect, dl, ul and loss.
        path = rng.lognormal(0, 0.12, (100, 100, 4)) * [
            220 if name == "highRTT" else 35,
            40,
            4000,
            700,
        ]
        loss = rng.uniform(0, 0.002, (100, 100))
        active = np.ones((100, 100), bool)
        truth = np.zeros_like(active)
        if name in ("queue", "down", "up", "loss", "connect", "mixed"):
            truth[:, 35:65] = True
        if name in ("queue", "mixed"):
            path[:, 35:65, 0] *= 4
        if name in ("down", "mixed"):
            path[:, 35:65, 2] *= 0.2
        if name == "up":
            path[:, 35:65, 3] *= 0.12
        if name == "connect":
            path[:, 35:65, 1] *= 5
        if name == "loss":
            loss[:, 35:65] += 0.04
        if name == "transient":
            loss[:, 40] = 0.02
        if name == "idle":
            active[:, 35:65] = False
            path[:, 35:65, 2:] *= 0.001
        for algo in ["absolute", "rolling", "robust", "noActivity", "persistent"]:
            prev = np.zeros(100, bool)
            pred = np.zeros_like(active)
            for t in range(12, 100):
                if algo == "rolling":
                    ref = np.median(path[:, t - 12 : t], axis=1)
                elif algo == "absolute":
                    ref = np.array([35, 40, 4000, 700])
                else:
                    ref = np.median(path[:, :12], axis=1)
                x = path[:, t] / ref
                low = (x[:, 2:].min(1) < 0.35) & (
                    active[:, t] if algo != "noActivity" else True
                )
                now = low | (x[:, :2].max(1) > 2.5) | (loss[:, t] > 0.015)
                pred[:, t] = prev & now if algo == "persistent" else now
                prev = now
            a = r.setdefault(name, {}).setdefault(algo, [])
            a.append(
                [
                    float(
                        (pred[:, 12:] & ~truth[:, 12:]).sum() / (~truth[:, 12:]).sum()
                    ),
                    float((pred & truth).sum() / max(1, truth.sum())),
                    float(pred[:, 65:70].mean()),
                ]
            )
ref = {
    "ndcg": 0.99,
    "pair": 0.98,
    "ood": 0.96,
    "stall": 1.0,
    "rho": 0.5,
    "strict": 4,
    "regret": 0.001,
    "ad": 0.01,
    "idle": 0.0,
    "hr": 0.0,
    "recovery": 0.3,
}
assert not guard(ref, ref)
for k in ref:
    for value in (
        float("nan"),
        ref[k]
        + (-1e-10 if k in ("ndcg", "pair", "ood", "stall", "rho", "strict") else 1e-10),
    ):
        assert guard(ref, {**ref, k: value}) == [k]
with (Path(sys.argv[1]) / "temporal.json").open("x") as f:
    json.dump(r, f, indent=2)
