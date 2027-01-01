from cohorts import Model, group, np, save, source
from special_eval import local

models = {
    "local": local,
    "clock": Model("finalists/clock.bin"),
    "v12": source("v12"),
    "large": source("large"),
}
rng = np.random.default_rng(411002)
x, y = group(411001, "bulk", 400)
result = {}
base = {k: m.predict(x) for k, m in models.items()}
for name, noise in [
    ("x2", 2),
    ("x6", 6),
    ("x24", 24),
    ("lognormal", np.maximum(1, rng.lognormal(0, 1, len(x)))),
    ("rare", np.where(rng.random(len(x)) < 0.03, rng.uniform(5, 50, len(x)), 1)),
]:
    z = x.copy()
    z[:, 10] = np.log1p(noise * np.expm1(x[:, 10]))
    z[:, 11] = np.maximum(z[:, 11], z[:, 10])
    result[name] = {}
    for k, m in models.items():
        delta = np.abs(m.predict(z) - base[k])
        result[name][k] = {
            "mae": delta.mean(),
            "p99": np.quantile(delta, 0.99),
            "worst": delta.max(),
        }
    save("special-noise.json", result)
