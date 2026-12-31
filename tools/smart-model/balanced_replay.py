"""Replay every ranking cohort on the final serialized file."""

import json
import sys
from pathlib import Path

import numpy as np
from evolution import T, dataset, guard, lgb, score, sha

out = Path(sys.argv[1])
tr = json.loads((out / "trials.json").read_text())
m = lgb.Booster(model_file=str(out / "Balanced.bin"))
report = {"sha": sha(out / "Balanced.bin"), "tests": []}
for i, seed in enumerate(
    (
        161001,
        96751,
        381105,
        483112,
        776330,
        519031,
        660723,
        910031,
        910041,
        910051,
        910061,
        910071,
    )
):
    x, fn = dataset(seed)
    p = score(x)
    q = m.predict(T(x), num_threads=3)
    z, _ = fn(q)
    r, _ = fn(p)
    assert not guard(r, z)
    assert all(tr["trials"]["Balanced42"][i][k] == v for k, v in z.items())
    assert all(tr["baseline"][i][k] == v for k, v in r.items())
    assert np.array_equal(p[:19500].view("u8"), q[:19500].view("u8"))
    report["tests"].append(
        {
            "seed": seed,
            "exactSnapshots": 19500,
            "ladderChanged": int(sum(p[19500:] != q[19500:])),
        }
    )
with (out / "replay.json").open("x") as f:
    json.dump(report, f, indent=2)
