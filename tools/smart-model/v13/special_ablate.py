from special import cold, e, export, gate, group, np, scaled
from special_eval import known, local


def uncertainty(method):
    x, y = group(316200, "uncertainty", 1800)
    a, b = x[:, 0], x[:, 1]
    n = a + b
    prior = a / n
    mu = prior.mean()
    var = max(1e-6, prior.var() - (mu * (1 - mu) / n).mean())
    strength = min(100, mu * (1 - mu) / var - 1)
    eb = (a + mu * strength) / (n + strength)
    wil = (a + 0.5 - np.sqrt(a * b / n + 0.25)) / (n + 1)
    p = local.predict(x)
    score = {"eb": eb, "wil": wil, "target": y}[method]
    # Within-group hard pairs. Penalize changes to small correct margins.
    q = score.reshape(-1, 25)
    d = q[:, :, None] - q[:, None, :]
    z = p.reshape(-1, 25)
    gap = z[:, :, None] - z[:, None, :]
    err = (d * gap <= 0) & (abs(d) > 0.04)
    target = (
        np.where(err, d - gap, 0).sum(2)
        / (1 + err.sum(2) + ((d * gap > 0) & (abs(gap) < 0.04)).sum(2))
    ).ravel()
    g = [
        (8, np.log1p(0.004), False),
        (0, 1.5, True),
        (1, 0.5, False),
        (16, 0.5, True),
        (17, 0.002, False),
    ]
    ok = (a > 1) & (b == 0)
    cuts = np.array([3.5, 7.5, 15.5, 31.5])
    vals = [
        round(float(target[ok & (np.searchsorted(cuts, a) == j)].mean()), 6)
        for j in range(5)
    ]
    print(method, vals)
    node = vals[-1]
    for k, v in reversed(list(zip(cuts, vals))):
        node = (0, scaled(0, k), v, node)
    return gate(node, [(i, scaled(i, v), b) for i, v, b in g])


for method in ["eb", "wil", "target"]:
    m = export(method, [cold(), uncertainty(method)])
    print(m.path.stat().st_size)
    for name, offset in [("uncertainty", 19), ("reliability", 16)]:
        d = []
        for s in known:
            x, y = group(s + offset, name)
            a, b = [e.ranking(t.predict(x), y) for t in (local, m)]
            d.append([b[k].mean() - a[k].mean() for k in a])
        print(name, np.mean(d, 0), (np.array(d) * [1, -1, 1] < 0).sum(0))
