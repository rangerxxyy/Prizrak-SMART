"""Regression replay for the published v1.0 README benchmark sets."""

import json
import sys
from pathlib import Path

import numpy as np
from evolution import T, h, lgb, root, score, sha
from nextgen_v46_research import generate_adversarial_conflicting

out = Path(sys.argv[1])
f = out / "Balanced.bin"
m = lgb.Booster(model_file=str(f))
x, g, _ = h.generate_v41_groups(1000, 25, 42)
x = x[g >= 800]
noisy = x.copy()
rng = np.random.default_rng(4242)
for i in [2, 3, 10]:
    noisy[:, i] = np.maximum(0, noisy[:, i] + rng.normal(0, 0.1, len(x)))
bad, good = generate_adversarial_conflicting(300, seed=7777)
rows, tc = h.load_tc_netem_csv(str(root / "evolution/ladder.csv"))
cases = {
    "test": x,
    "noise": noisy,
    "ad": h.generate_v41_groups(150, 20, 9090, all_degraded=True)[0],
    "ood": h.generate_v41_groups(150, 20, 8888, ood_shift=True)[0],
    "high": h.generate_high_rtt_healthy_idle(400, seed=6666),
    "bad": bad,
    "good": good,
}
r = {
    "sha": sha(f),
    "trees": m.num_trees(),
    "leaves": sum(t["num_leaves"] for t in m.dump_model()["tree_info"]),
}
for k, v in cases.items():
    a = score(v)
    b = m.predict(T(v), num_threads=3)
    print(k, len(v), sum(a != b))
    np.testing.assert_array_equal(a.view("u8"), b.view("u8"))
    r[k] = len(v)
np.testing.assert_array_equal(score(tc) < 0.4, m.predict(T(tc), num_threads=3) < 0.4)
r["tc"] = len(rows)
print(r)
with (out / "legacy.json").open("x") as file:
    json.dump(r, file, indent=2)
