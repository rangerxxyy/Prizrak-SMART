"""Matched route groups. Units are KiB/s, MiB, milliseconds and minutes."""

import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evolution as e

SOURCES = {
    "large": "832920df1290454710dd04aa4c7d4b5324edfd7816a7c9ad2272708b5d5a13a8",
    "v11": "fb9c206e46cd71e6b7e898f641819b2add7056623af59dbcf1e6fa63ed977ae4",
    "v12": "d6b8dcef03a3cdfb6ce5ccf7b2be1fba4655313a8cd618820a50b01b545e32d9",
    "prmc": "8a5ff7822dd419ec3b74ddf532c88426419e67988ceee71484fde9116026e6f8",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.tolist()),
        encoding="utf8",
    )


class Model:
    def __init__(self, file):
        self.path = Path(file)
        self.tf = e.h.parse_transforms(str(file))
        self.m = lgb.Booster(model_file=str(file))
        assert self.m.num_feature() == 30
        self.trees = self.m.dump_model()["tree_info"]
        self.offset = np.cumsum([0] + [t["num_leaves"] for t in self.trees])

    def predict(self, x, leaf=False):
        out = self.m.predict(
            e.h.apply_transforms(x, self.tf), num_threads=2, pred_leaf=leaf
        )
        assert np.isfinite(out).all()
        return out

    def matrix(self, x):
        ids = self.predict(x, True) + self.offset[:-1]
        n, k = ids.shape
        return sparse.csr_matrix(
            (np.ones(n * k), ids.ravel(), np.arange(n + 1) * k),
            shape=(n, self.offset[-1]),
        )

    def cost(self, x):
        def depth(t, d=0):
            if "leaf_index" in t:
                return {t["leaf_index"]: d}
            return depth(t["left_child"], d + 1) | depth(t["right_child"], d + 1)

        levels = [
            list(dict(sorted(depth(t["tree_structure"]).items())).values())
            for t in self.trees
        ]
        comparisons = self.matrix(x) @ np.concatenate(levels)
        return {
            "sha": sha(self.path),
            "bytes": self.path.stat().st_size,
            "trees": len(levels),
            "leaves": int(self.offset[-1]),
            "mean_comparisons": float(comparisons.mean()),
            "max_path_bound": sum(map(max, levels)),
        }


def source(name):
    p = Path("inputs") / (name + ".bin")
    assert sha(p) == SOURCES[name], name
    return Model(p)


CLOCK_SHA256 = "55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9"
CLOCK = Model(Path("finalists") / "clock.bin")
assert sha(CLOCK.path) == CLOCK_SHA256, "v1.4 Clock baseline SHA-256 mismatch"
assert CLOCK.tf.raw_block == e.tf.raw_block
# Compatibility alias for v13 research modules: BASE now means v1.4 Clock.
# Historical references are opt-in and never required to import or train AEE.
BASE = CLOCK


def legacy_reference(name="v12"):
    path = Path("inputs") / (name + ".bin")
    if not path.is_file():
        return None
    return source(name)
tasks = [
    "short",
    "bulk",
    "udp",
    "idle",
    "cold",
    "stale",
    "reliability",
    "peak",
    "balance",
    "uncertainty",
    "history",
    "loss",
]


def group(seed, name, g=80):
    """Different scenarios have separate targets. No future measurements are inputs."""
    rng = np.random.default_rng(seed)
    n = 25 * g

    def repeated(a, b):
        return np.repeat(np.exp(rng.uniform(np.log(a), np.log(b), g)), 25)

    def logu(a, b):
        return np.exp(rng.uniform(np.log(a), np.log(b), n))

    udp = name == "udp"
    idle = name in ("idle", "udp", "reliability", "uncertainty")
    dl = (
        repeated(0.25, 3.8)
        if idle
        else repeated(5, 63)
        if name == "short"
        else repeated(5, 8000)
        if name == "balance"
        else repeated(256, 8192)
    )
    up = dl * repeated(0.02, 0.24)
    rate = logu(48, 18000)
    rtt = rng.uniform(12, 135, n)
    connect = np.round(rtt * rng.uniform(0.5, 1.15, n))
    success = rng.integers(8, 400, n)
    failure = np.zeros(n)
    loss = rng.uniform(0, 0.0018, n)
    if name == "loss":
        loss = logu(0.0003, 0.10)
    if udp:
        loss.fill(0)  # no manufactured UDP retransmission evidence
    if name in ("uncertainty", "reliability"):
        success = rng.integers(1, 90, n)
        failure = rng.binomial(success, 0.06)
        if name == "uncertainty":
            rtt = np.round(repeated(30, 75) + rng.normal(0, 2, n))
        connect = np.maximum(1, np.round(0.8 * rtt))
    if name == "cold":
        success.fill(1)
    if name == "stale":
        rate = logu(40, 4000)
    age = logu(3600, 172800) if name == "stale" else logu(1, 1800)
    if name == "cold":
        age.fill(0)
    rtt = np.maximum(1, np.round(rtt))
    # Current connection includes handshake and request/response. Minimum resolution 1 ms.
    seconds = np.ceil(connect + rtt + 1000 * dl / rate) / 1000
    if idle:
        seconds += repeated(1, 60) if not udp else repeated(0.02, 0.2)
    past = success > 1
    hist_rate = np.where(past, rate * logu(0.65, 1.8), 0.0)
    if name == "history":
        latent = rate.copy()
        hist_rate = latent * logu(0.95, 1.35)
        rate = latent * logu(0.25, 3)
        seconds = np.ceil(connect + rtt + 1000 * dl / rate) / 1000
    if name == "stale":
        hist_rate = logu(1000, 40000)
    peak = rate * logu(1, 1.8)
    if name == "peak":
        peak *= logu(1, 25)
    prev_dl = np.where(past, logu(50, 300000), 0.0)
    prev_time = prev_dl / np.maximum(hist_rate, 1) * 1.3
    # Core adds current totals and updates max and duration BEFORE prediction.
    x = np.zeros((n, 30))
    x[:, 0] = success
    x[:, 1] = failure
    x[:, 2:15] = np.log1p(
        np.column_stack(
            [
                connect,
                rtt,
                up / 1024,
                (up + prev_dl * 0.06) / 1024,
                np.maximum(1, up / seconds * 2),
                np.maximum(1, np.maximum(up / seconds * 2, hist_rate * 0.06)),
                dl / 1024,
                (dl + prev_dl) / 1024,
                peak,
                np.maximum(peak, hist_rate),
                seconds / 60,
                np.where(past, (seconds + prev_time) / 120, seconds / 60),
                np.where(past, age, 0),
            ]
        )
    )
    x[:, 15] = udp
    x[:, 16] = not udp
    x[:, 17] = loss
    x[:, 18] = np.where(past, loss * rng.uniform(0.5, 1.2, n), loss)
    x[:, 22] = 7 if udp else 0
    x[:, 23] = -up / dl
    x[:, 24] = np.log1p((up + dl) * 60 / 1024 / seconds)
    x[:, 25] = 7 if udp else 0
    assert np.all(x[:, [5, 7, 9, 11]] >= x[:, [4, 6, 8, 10]])
    # Probability of delivery times time-discounted utility. Low-evidence penalty is
    # an explicit preference for a lower confidence bound, not a measured failure.
    reliability = (success + 3) / (success + failure + 4)
    if name == "uncertainty":
        reliability -= np.sqrt(
            reliability * (1 - reliability) / (success + failure + 5)
        )
    if idle:
        cost = (rtt + connect * 0.3) / 90
    else:
        cost = seconds / (0.25 if name == "short" else 1.5)
    if name == "history":
        cost = ((connect + rtt) / 1000 + dl / latent) / 1.5
    y = reliability * np.exp(-12 * loss) / (1 + cost)
    return x, y


def cf(seed, n=200):
    x, _ = group(seed, "bulk", n // 25)
    out = {}

    def vary(name, z):
        out[name] = (x.copy(), z)

    dl = np.expm1(x[:, 8]) * 1024
    up = np.expm1(x[:, 4]) * 1024
    z = x.copy()
    # Faster sustained link, same payload, handshake, prior peaks and loss.
    t = np.expm1(x[:, 12]) * 60
    setup = np.expm1(x[:, 2:4]).sum(axis=1) / 1000
    t2 = (t + setup) / 2
    z[:, 12] = np.log1p(t2 / 60)
    z[:, 13] = np.log1p(np.expm1(x[:, 13]) + (t2 - t) / 120)
    z[:, 24] = np.log1p((dl + up) * 60 / 1024 / t2)
    z[:, 10] = np.log1p(2 * np.expm1(x[:, 10]))
    z[:, 11] = np.maximum(z[:, 11], z[:, 10])
    vary("speed", z)
    z = x.copy()
    z[:, 17] = 0.04
    z[:, 18] = 0.03
    out["loss"] = (z, x.copy())
    z = x.copy()
    z[:, 10] = np.log1p(12 * np.expm1(x[:, 10]))
    z[:, 11] = np.maximum(z[:, 11], z[:, 10])
    vary("peak", z)
    z = x.copy()
    z[:, 14] = np.log1p(86400.0)
    vary("age", z)
    z = x.copy()
    z[:, 0] += 80
    vary("evidence", z)
    return out


def cases(seed, g=80):
    return {name: group(seed + 10 + i, name, g) for i, name in enumerate(tasks)}


def paired(p, y):
    return e.ranking(p, y)
