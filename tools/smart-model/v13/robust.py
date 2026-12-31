from maximum import Model, O, cases, compact, e, merge, np, summary, train


def recalibrate(model, name="paired"):
    # fit leaf corrections jointly on paired burst errors and matched physical speeds
    x = np.vstack([cases(s, 120)["bulk"][0] for s in (151000, 151100, 151200)])
    rng = np.random.default_rng(151019)

    def design(z):
        return model.matrix(z)[:, O.offset[-1] :]

    A = design(x)
    p = model.predict(x)
    H = (A.T @ A).toarray() * 0.35
    g = np.zeros(A.shape[1])
    for gain in (
        rng.uniform(1, 3, len(x)),
        1 + rng.pareto(0.9, len(x)),
        rng.lognormal(2, 0.8, len(x)),
    ):
        z = x.copy()
        z[:, 10] = np.log1p(np.expm1(x[:, 10]) * np.maximum(1, gain))
        z[:, 11] = np.maximum(z[:, 11], z[:, 10])
        D = design(z) - A
        H += (D.T @ D).toarray()
        g += D.T @ (model.predict(z) - p)
    # Only adjust leaves active on bulk, excluding guard exits
    counts = np.asarray(A.sum(0)).ravel()
    cols = np.where(counts > 10)[0]
    ids = cols + O.offset[-1]
    orig = []
    for i in ids:
        t = int(np.searchsorted(model.offset, i, "right") - 1)
        orig.append(model.m.get_leaf_output(t, int(i - model.offset[t])))
    mask = np.asarray(orig) != 0
    cols = cols[mask]
    d = np.linalg.solve(H[np.ix_(cols, cols)] + 5 * np.eye(len(cols)), -g[cols])
    # raw temporary file has training metadata, repack before loading
    b = e.lgb.Booster(model_file=str(model.path))
    for i, v, a in zip(ids[mask], d, np.array(orig)[mask], strict=True):
        t = int(np.searchsorted(model.offset, i, "right") - 1)
        b.set_leaf_output(
            t, int(i - model.offset[t]), round(a + np.clip(v, -0.035, 0.035), 7)
        )
    e.h.save_with_transforms(b, "out/raw.tmp", O.tf)
    return compact(name, original=Model("out/raw.tmp"))


def fit():
    a = train("tiny", rounds=9, leaves=13)
    b = train("cold", rounds=8, leaves=13)
    c = train("asym", "noise", rounds=18, leaves=19)
    d = train("fast", "noise", rounds=8, leaves=9)
    return compact("noise", merge(a, b, c, d))


if __name__ == "__main__":
    m = fit()
    summary(
        {"blend": Model("finalists/blend.bin"), "noise": m, "paired": recalibrate(m)},
        [153000, 153100],
        "stage3",
    )
