"""Reorder exact axis-aligned partitions without changing a single leaf value."""

import json
import re
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from evolution import T, groups, h, lgb, serialize, sha, tf

source, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=False)
old = lgb.Booster(model_file=str(source / "Balanced.bin"))
x = T(np.vstack([groups(seed)[0] for seed in (815011, 815021, 815031)]))
ids = old.predict(x, pred_leaf=True, num_threads=3)


def optimize(node, weights):
    regions = []
    cuts = set()

    def descend(t, bounds, depth=0):
        if "leaf_value" in t:
            i = t["leaf_index"]
            regions.append((bounds, t["leaf_value"], weights[i], depth))
            return
        assert (
            t["decision_type"] == "<="
            and t["missing_type"] == "None"
            and t["default_left"]
        )
        i, c = t["split_feature"], t["threshold"]
        cuts.add((i, c))
        lo, hi = bounds.get(i, (-np.inf, np.inf))
        assert lo < c < hi
        descend(t["left_child"], bounds | {i: (lo, c)}, depth + 1)
        descend(t["right_child"], bounds | {i: (c, hi)}, depth + 1)

    descend(node, {})
    splits = []
    for i, c in sorted(cuts):
        left = right = 0
        for j, (box, *_) in enumerate(regions):
            lo, hi = box.get(i, (-np.inf, np.inf))
            if hi <= c:
                left |= 1 << j
            if lo >= c:
                right |= 1 << j
        splits.append((left, right, i, c))

    @lru_cache(None)
    def solve(bits):
        active = [r for j, r in enumerate(regions) if bits >> j & 1]
        if all(r[1] == active[0][1] for r in active):
            return 0.0, float(active[0][1])
        mass = sum(r[2] for r in active)
        best = float("inf")
        for left, right, i, c in splits:
            a, b = bits & left, bits & right
            if not a or not b or (a | b) != bits:
                continue
            u, l = solve(a)
            v, r = solve(b)
            if mass + u + v < best:
                best = mass + u + v
                tree = (i, c, l, r)
        assert np.isfinite(best)
        return best, tree

    cost, new = solve((1 << len(regions)) - 1)
    return sum(r[2] * r[3] for r in regions), cost, new


text = old.model_to_string()
before = after = 0.0
blocks = []
parts = text.split("end of trees", 1)
header = parts[0].split("Tree=0")[0]
original = re.split(r"(?m)(?=^Tree=\d+\n)", parts[0])[1:]
for i, t in enumerate(old.dump_model()["tree_info"]):
    if i == 56:
        blocks.append(original[i])
        continue
    a, b, node = optimize(
        t["tree_structure"], np.bincount(ids[:, i], minlength=t["num_leaves"]) + 1
    )
    before += a
    after += b
    blocks.append(serialize(node, i, scaled=True) if a > b else original[i])
print("Expected comparisons", before / len(x), after / len(x))
header = re.sub(
    "tree_sizes=.*", "tree_sizes=" + " ".join(str(len(s)) for s in blocks), header
)
m = lgb.Booster(model_str=header + "".join(blocks) + "end of trees" + parts[1])
assert m.num_trees() == 57
f = out / "Balanced.bin"
h.save_with_transforms(m, str(f), tf)
m = lgb.Booster(model_file=str(f))
for seed in (381447, 381457, 381467):
    z = T(groups(seed, ood_shift=True)[0])
    np.testing.assert_array_equal(
        old.predict(z, num_threads=3).view("u8"), m.predict(z, num_threads=3).view("u8")
    )
for name in ["baseline", "Balanced", "active"]:
    v = source.parent / (name + ".vec")
    if name != "baseline":
        rows = np.fromfile(v, dtype="<f8").reshape(-1, 31)
        np.testing.assert_array_equal(
            m.predict(T(rows[:, :30]), num_threads=3).view("u8"), rows[:, 30].view("u8")
        )
    shutil.copyfile(v, out.parent / v.name)
tr = json.loads((source / "trials.json").read_text())
tr["Balanced"].update(
    bytes=f.stat().st_size,
    sha256=sha(f),
    sourceSha=sha(source / "Balanced.bin"),
    before=before / len(x),
    after=after / len(x),
)
(out / "trials.json").write_text(json.dumps(tr, indent=2))
