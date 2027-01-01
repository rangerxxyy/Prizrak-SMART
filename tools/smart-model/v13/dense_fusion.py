import re

from cohorts import group, np, save
from prune_max import shrink
from special import Model, Path, e, local, scaled, sha
from special_eval import fresh, known
from v14_leaf import blocks

clock = Model("finalists/clock.bin")
h, b, f = blocks(local.path.read_bytes().decode())
z = scaled(0, 1.5)
assert shrink(local.trees[67]["tree_structure"], {0: (-np.inf, z)}) == 0
assert shrink(clock.trees[-1]["tree_structure"], {0: (z, np.inf)}) == 0
root = (
    0,
    z,
    shrink(clock.trees[-1]["tree_structure"], {0: (-np.inf, z)}),
    shrink(local.trees[67]["tree_structure"], {0: (z, np.inf)}),
)
b[67] = re.sub(
    r"(?m)^(internal_value|internal_weight|internal_count|leaf_count|leaf_weight|split_gain|shrinkage)=.*\n",
    "",
    e.serialize(root, 67, True),
)
p = Path("out/fusion79.bin")
p.write_bytes(
    (
        h
        + "tree_sizes="
        + " ".join(str(len(s)) for s in b)
        + "\n\n"
        + "".join(b)
        + "end of trees"
        + f
    ).encode()
)
m = Model(p)
r = {"bytes": p.stat().st_size, "sha": sha(p), "trees": len(m.trees)}
for label, x in [
    ("cold", group(516001, "cold", 4400)[0]),
    ("known", np.vstack([group(s + 14, "cold")[0] for s in known + fresh])),
    ("shift", group(517000, "cold", 2200)[0]),
]:
    if label == "shift":
        # High-rate uplink and long sessions can also reach the later route experts.
        x[:, 6] = x[:, 7] = np.log1p(500)
        x[:, 4] = x[:, 5] = np.log1p(0.1)
    a = clock.predict(x)
    v = m.predict(x)
    r[label] = {
        "rows": len(x),
        "different": int((v != a).sum()),
        "max": abs(v - a).max(),
        "switches": int(
            (v.reshape(-1, 25).argmax(1) != a.reshape(-1, 25).argmax(1)).sum()
        ),
    }
print(r)
save("dense-fusion.json", r)
assert len(m.trees) == 79 and all(
    r[k]["different"] == 0 for k in ("cold", "known", "shift")
)
