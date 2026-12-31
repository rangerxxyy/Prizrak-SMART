"""Compile the sum of two trees using interval propagation, no runtime gate."""

import re

from cohorts import Model
from optimize import BASE, e, np, out, write


def fuse(model, target):
    def combine(a, b, box):
        if "leaf_value" in a:
            if "leaf_value" in b:
                return float(a["leaf_value"] + b["leaf_value"])
            a, b = b, a
        i = a["split_feature"]
        c = a["threshold"]
        lo, hi = box.get(i, (-np.inf, np.inf))
        if c <= lo:
            return combine(a["right_child"], b, box)
        if c >= hi:
            return combine(a["left_child"], b, box)
        l = combine(a["left_child"], b, box | {i: (lo, c)})
        r = combine(a["right_child"], b, box | {i: (c, hi)})
        if l == r:
            return l
        return i, c, l, r

    a, b = [t["tree_structure"] for t in model.trees[-2:]]
    block = min(
        [e.serialize(combine(i, j, {}), 59, True) for i, j in [(a, b), (b, a)]], key=len
    )
    text = BASE.m.model_to_string()
    text = text[: text.index("Tree=59\n")] + block + text[text.index("end of trees") :]
    text = re.sub(
        "tree_sizes=.*",
        lambda m: m.group().rsplit(" ", 1)[0] + " " + str(len(block)),
        text,
    )
    m = e.lgb.Booster(model_str=text)
    print(target, m.num_trees(), len(block), flush=True)
    assert m.num_trees() == 60
    return write(m, out / (target + ".bin"))


if __name__ == "__main__":
    for tag in ("focused", "small", "joint", "lean", "decay", "trim"):
        model = Model(out / (tag + "-full.bin"))
        f = fuse(model, tag + "-60")
        assert f.trees[:59] == BASE.trees[:59]
