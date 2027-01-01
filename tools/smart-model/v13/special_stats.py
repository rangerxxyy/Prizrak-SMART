from pathlib import Path

from scipy.stats import binomtest

from cohorts import Model, e, group, np, save, sha
from special_eval import fresh, local

clock = Model("finalists/clock.bin")
x, y = map(np.concatenate, zip(*(group(s + 14, "cold") for s in fresh), strict=True))
a, b = [e.ranking(t.predict(x), y) for t in (local, clock)]
d = {}
for k in a:
    diff = (b[k] - a[k]) * (-1 if k == "regret" else 1)
    w, l = int(sum(diff > 0)), int(sum(diff < 0))
    d[k] = {
        "wins": w,
        "losses": l,
        "ties": len(diff) - w - l,
        "sign_p_bonferroni": min(1, 3 * binomtest(w, w + l).pvalue),
    }
print(d)
save(
    "special-audit.json",
    {
        "cold": d,
        "sha256": {
            k: sha(Path("out/" + k + ".bin"))
            for k in ("eb", "wil", "target", "age", "evidence", "clock")
        },
    },
)
