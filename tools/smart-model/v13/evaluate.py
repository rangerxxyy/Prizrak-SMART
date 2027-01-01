import sys

from cohorts import (
    BASE,
    SOURCES,
    Model,
    Path,
    cases,
    cf,
    e,
    json,
    np,
    save,
    sha,
    source,
)


def stats(delta):
    r = {}
    rng = np.random.default_rng(411)
    for k, d in delta.items():
        bs = np.concatenate(
            [d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(40)]
        )
        # Null centered at the non-inferiority boundary.
        p = (
            (1 + np.sum(bs - d.mean() >= d.mean() + 0.001)) / 4001
            if np.ptp(d) > 0
            else 1.0
        )
        r[k] = {
            "groups": len(d),
            "gain": d.mean(),
            "ci": np.quantile(bs, [0.025, 0.975]),
            "worst": d.min(),
            "fraction_worse": (d < 0).mean(),
            "p": p,
        }
    high = 0
    for i, k in enumerate(sorted(r, key=lambda k: r[k]["p"])):
        high = max(high, min(1.0, (len(r) - i) * r[k]["p"]))
        r[k]["holm"] = high
    return r


def run(models, seeds, details=False, reference="v12", reference_model=None):
    if reference_model is None:
        reference_path = Path("inputs") / (reference + ".bin")
        reference_model = source(reference) if reference_path.is_file() else BASE
    result = {k: {} for k in models}
    arrays = {k: {} for k in models}
    for s in seeds:
        x, calc = e.dataset(s)
        data = cases(s)
        counter = cf(s + 40, 1000)
        z = np.vstack(
            [x]
            + [a for a, y in data.values()]
            + [a for v in counter.values() for a in v]
        )
        if s in (159000, 159100, 159200):
            # Frozen synthetic boundary values only. Keep legacy data untouched.
            rows = z[len(x) :]
            for col, value, indices in json.loads(
                Path("split-inputs.json").read_text()
            )[str(s)]:
                np.testing.assert_allclose(
                    rows[indices, col], value, rtol=0, atol=1e-14
                )
                rows[indices, col] = value
        ref = reference_model.predict(z)
        old = calc(ref[: len(x)])[0]
        for k, m in models.items():
            p = m.predict(z)
            d, per = calc(p[: len(x)])
            row = {
                "legacy": d,
                "veto": e.guard(old, d),
                "flips": [
                    int(((ref < 0.4) & (p >= 0.4)).sum()),
                    int(((ref >= 0.4) & (p < 0.4)).sum()),
                ],
                "span": [p.min(), p.max()],
                "scores": {},
                "counter": {},
            }
            if details and "cost" not in result[k]:
                result[k]["cost"] = m.cost(z)
            per = {"legacy." + a: v for a, v in per.items()}
            j = len(x)
            for name, (a, y) in data.items():
                u = p[j : j + len(y)]
                j += len(y)
                met = e.ranking(u, y)
                # A group with no separated pairs has undefined pair accuracy.
                keep = np.ptp(y.reshape(-1, 25), axis=1) > 0.05
                met["pair"] = met["pair"][keep]
                row["scores"][name] = {
                    a: v.mean() if len(v) else None for a, v in met.items()
                }
                row["scores"][name]["below"] = float((u < 0.4).mean())
                per.update({name + "." + a: v for a, v in met.items() if len(v)})
            for name, (a, b) in counter.items():
                n = len(a)
                change = p[j + n : j + 2 * n] - p[j : j + n]
                j += 2 * n
                row["counter"][name] = {
                    "down": (change < 0).mean(),
                    "up": (change > 0).mean(),
                    "mae": abs(change).mean(),
                    "worst": abs(change).max(),
                }
            assert j == len(z)
            result[k][str(s)] = row
            for a, v in per.items():
                arrays[k].setdefault(a, []).append(v)
            if not details:
                print(
                    k,
                    s,
                    row["veto"],
                    row["flips"],
                    *[
                        round(row["scores"][q]["ndcg"], 4)
                        for q in ["udp", "idle", "bulk", "cold"]
                    ],
                    flush=True,
                )
    if details:
        for k in models:
            if k == reference or (reference == "v12" and k in SOURCES):
                continue
            result[k]["statistics"] = stats(
                {
                    a: np.concatenate(
                        [u - v for u, v in zip(vals, arrays[reference][a], strict=True)]
                    )
                    * (-1 if a.endswith((".regret", ".ad")) else 1)
                    for a, vals in arrays[k].items()
                }
            )
    return result


if __name__ == "__main__":
    models = {k: source(k) for k in SOURCES}
    if "--holdout" in sys.argv:
        for k, h in json.loads(Path("freeze.json").read_text()).items():
            m = Model(Path("finalists") / (k + ".bin"))
            assert sha(m.path) == h
            models[k] = m
        save("holdout.json", run(models, [139000, 139100, 139200], True))
    else:
        models.update({p.stem: Model(p) for p in sorted(Path("out").glob("*.bin"))})
        save("validation.json", run(models, [132000, 132100]))
