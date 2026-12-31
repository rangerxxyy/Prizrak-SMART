import re

from maximum import Model, O, Path, compact, e, merge, scaled, summary, train
from robust import recalibrate


def fallback():
    # Tree 56: cap reliance on raw peak when payload and duration supply density.
    text = O.path.read_text()
    blocks = text.split("Tree=56\n")
    blocks[1].split("Tree=57\n")[0]

    def node(t):
        if "leaf_value" in t:
            return float(t["leaf_value"])
        return (
            t["split_feature"],
            t["threshold"],
            node(t["left_child"]),
            node(t["right_child"]),
        )

    block = e.serialize(
        (24, scaled(24, 0.0), node(O.trees[56]["tree_structure"]), 0.0), 56, True
    )
    sizes = text.split("tree_sizes=")[1].splitlines()[0].split()
    sizes[56] = str(len(block))
    text = re.sub(
        "tree_sizes=.*",
        "tree_sizes=" + " ".join(sizes),
        blocks[0] + block + "Tree=57\n" + blocks[1].split("Tree=57\n")[1],
    )
    Path("out/density.base").write_bytes(text.encode())
    return Model("out/density.base")


def build(base, small=False):
    a = train("tiny", rounds=8 if small else 9, leaves=13, teacher=base)
    b = train("cold", rounds=7 if small else 8, leaves=13, teacher=base)
    c = train("asym", "noise", rounds=11 if small else 18, leaves=19, teacher=base)
    d = train("fast", "noise", rounds=6 if small else 8, leaves=9, teacher=base)
    return compact("light" if small else "dense", merge(a, b, c, d), base)


if __name__ == "__main__":
    base = fallback()
    m = build(base)
    models = {
        "ordered": O,
        "fallback": base,
        "dense": m,
        "denoised": recalibrate(m, "denoised"),
        "light": build(base, True),
    }
    summary(models, [153000, 153100], "stage4")
