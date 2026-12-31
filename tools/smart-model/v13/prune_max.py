"""Reduce ordered predicates without changing any leaf sum on finite inputs."""

from maximum import Model, Path, cases, compact, e, np, save


def shrink(t, box):
    if "leaf_value" in t:
        return float(t["leaf_value"])
    i = t["split_feature"]
    c = t["threshold"]
    assert t["decision_type"] == "<="
    lo, hi = box.get(i, (-np.inf, np.inf))
    if c <= lo:
        return shrink(t["right_child"], box)
    if c >= hi:
        return shrink(t["left_child"], box)
    l = shrink(t["left_child"], box | {i: (lo, c)})
    r = shrink(t["right_child"], box | {i: (c, hi)})
    if l == r:
        return l
    # If two adjacent bins have identical values, collapse their boundary.
    if isinstance(l, tuple) and l[0] == i and l[3] == r:
        return l
    if isinstance(r, tuple) and r[0] == i and r[2] == l:
        return r
    return (i, c, l, r)


def build(k):
    m = Model("finalists/" + k + ".bin")
    trees = [shrink(t["tree_structure"], {}) for t in m.trees]
    blocks = [e.serialize(n, i, True) for i, n in enumerate(trees)]
    header, tail = m.path.read_text().split("tree_sizes=", 1)
    z = (
        header
        + "tree_sizes="
        + " ".join(str(len(t)) for t in blocks)
        + "\n\n"
        + "".join(blocks)
        + "end of trees"
        + tail.split("end of trees")[1]
    )
    p = Path("out/pruned.tmp")
    p.write_bytes(z.encode())
    return m, compact("prune-" + k, original=Model(p))


if __name__ == "__main__":
    x = np.vstack([e.dataset(161000)[0]] + [a for a, _ in cases(161000, 320).values()])
    data = {}
    for k in ("swift", "ramp"):
        a, b = build(k)
        assert np.array_equal(a.predict(x).view("u8"), b.predict(x).view("u8"))
        data[k] = [a.cost(x), b.cost(x)]
    print(data)
    save("pruning.json", data)
