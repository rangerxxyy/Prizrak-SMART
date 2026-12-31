from cohorts import Model, cf, e, group, np, save
from maximum import O


def extra(s):
    rng = np.random.default_rng(s + 50)
    data = {}
    for i, k in enumerate(
        ["udp", "idle", "uncertainty", "bulk", "cold", "stale", "loss"]
    ):
        x, y = group(s + 51 + i, k, 120)
        n = len(y)
        if k == "udp":
            # real-time traffic without an observed loss window, no fabricated jitter
            x[:, 22] = 1
            x[:, 25] = 3
            data["udp_game"] = x, y
        if k in ("idle", "uncertainty"):
            a = x[:, 0]
            b = x[:, 1]
            if k == "uncertainty":
                # Different reliability prior and stronger aversion to uncertainty
                prior = (a + 1) / (a + b + 2)
                y = (prior - 1.3 * np.sqrt(prior * (1 - prior) / (a + b + 3))) / (
                    1 + np.expm1(x[:, 3]) / 60
                )
                data["alternate_prior"] = x, y
            else:
                # Very sparse or failure-heavy history, kept apart from healthy idle.
                x[:, 1] = rng.integers(1, 180, n)
                data["failures"] = x, None
        if k in ("bulk", "cold", "stale"):
            # new upstream rate, dependent historical peak, no change to volume/duration
            x[:, 6] = np.log1p(np.expm1(x[:, 6]) * rng.lognormal(0.65, 0.5, n))
            x[:, 7] = np.maximum(x[:, 7], x[:, 6])
            x[:, 22] = 100
            x[:, 25] = 1
            if k == "cold":
                x[:, 7] = x[:, 6]
            data[k + "_shift"] = x, y
        if k == "loss":
            x[:, 17] = rng.uniform(0.0001, 0.05, n)
            x[:, 18] = x[:, 17] * rng.uniform(0.6, 1.3, n)
            data["mixed_loss"] = x, None
    x, _ = group(s + 59, "bulk", 120)
    counter = {}
    for i, g in enumerate(
        [
            1 + rng.pareto(1.3, len(x)),
            rng.uniform(1, 3, len(x)),
            rng.lognormal(2, 0.8, len(x)),
            np.full(len(x), 30),
        ]
    ):
        z = x.copy()
        z[:, 10] = np.log1p(np.expm1(x[:, 10]) * np.maximum(g, 1))
        z[:, 11] = np.maximum(z[:, 11], z[:, 10])
        counter[["pareto", "uniform", "lognormal", "x30"][i]] = x, z
    # Speed test with a recalculated upload peak and millisecond resolution
    a, b = cf(s + 61, 3000)["speed"]
    sec = np.ceil(60000 * np.expm1(b[:, 12])) / 1000
    b[:, 13] = np.log1p(np.expm1(a[:, 13]) + (sec / 60 - np.expm1(a[:, 12])) / 2)
    b[:, 12] = np.log1p(sec / 60)
    b[:, 24] = np.log1p(np.expm1(b[:, [4, 8]]).sum(1) * 60 / sec)
    b[:, 6] = np.log1p(np.maximum(1, 2048 * np.expm1(b[:, 4]) / sec))
    b[:, 7] = np.maximum(b[:, 7], b[:, 6])
    counter["speed_sync"] = a, b
    for loss in (0.002, 0.007):
        a = x.copy()
        b = x.copy()
        a[:, 17] = loss - 1e-6
        b[:, 17] = loss + 1e-6
        a[:, 18] = b[:, 18] = loss
        counter[str(loss)] = a, b
    return data, counter


def probe(models, s):
    data, ctr = extra(s)
    z = np.vstack(
        [x for x, y in data.values()] + [x for pair in ctr.values() for x in pair]
    )
    ref = O.predict(z)
    result = {}
    for k, m in models.items():
        p = m.predict(z)
        r = {"flips": int(((p < 0.4) != (ref < 0.4)).sum()), "span": [min(p), max(p)]}
        j = 0
        for name, (x, y) in data.items():
            q = p[j : j + len(x)]
            o = ref[j : j + len(x)]
            j += len(x)
            r[name] = {
                "changed": np.mean(q != o),
                "flips": np.sum((q < 0.4) != (o < 0.4)),
            }
            if y is not None:
                r[name].update({a: v.mean() for a, v in e.ranking(q, y).items()})
        for name, (x, b) in ctr.items():
            n = len(x)
            d = p[j + n : j + 2 * n] - p[j : j + n]
            j += 2 * n
            r[name] = {
                "mae": abs(d).mean(),
                "down": (d < 0).mean(),
                "up": (d > 0).mean(),
                "max": abs(d).max(),
            }
        result[k] = r
    return result


if __name__ == "__main__":
    models = {
        "ordered": O,
        "denoised": Model("finalists/denoised.bin"),
        "wide": Model("out/wide-fit.bin"),
        "prior": Model("finalists/prior.bin"),
    }
    r = probe(models, 153100)
    save("shift-validation.json", r)
    for k, v in r.items():
        print(k, v["flips"], v["failures"], v["speed_sync"], v["0.002"], v["0.007"])
