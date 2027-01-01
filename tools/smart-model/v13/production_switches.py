from cohorts import Model, group, np, save
from special_eval import local

clock = Model("finalists/clock.bin")
rows = []
import sys

base = 610000 if "--fresh" in sys.argv else 510000
for s in range(base, base + 500, 100):
    x, y = group(s, "cold", 400)
    p, q = local.predict(x), clock.predict(x)
    a, b = [t.reshape(-1, 25).argmax(1) + np.arange(400) * 25 for t in (p, q)]
    for j in np.flatnonzero(a != b):
        u, v = a[j], b[j]
        rows.append(
            {
                "seed": s,
                "group": int(j),
                "gain": y[v] - y[u],
                "delta_ms": (np.expm1(x[u, 12]) - np.expm1(x[v, 12])) * 60000,
                "extra_loss": x[v, 17] - x[u, 17],
                "margin": p[u] - p[v],
                "bonus": (q[v] - p[v]) - (q[u] - p[u]),
            }
        )
save(
    "production-independent.json" if base == 610000 else "production-switches.json",
    rows,
)
for case in [True, False]:
    r = [a for a in rows if (a["gain"] < 0) == case]
    print(
        len(r),
        [
            (
                k,
                float(min(t[k] for t in r)),
                float(np.median([t[k] for t in r])),
                float(max(t[k] for t in r)),
            )
            for k in ("delta_ms", "extra_loss", "margin")
        ],
    )
for bad in (True, False):
    r = [a for a in rows if (a["gain"] < 0) == bad]
    print(bad, len(r), sum(a["delta_ms"] <= 25 and a["extra_loss"] > 0 for a in r))
