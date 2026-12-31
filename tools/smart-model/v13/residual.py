import re

from optimize import BASE, e, fit, np, out, write


def levels(i, edges):
    def build(a, b):
        if a == b:
            return 1.0
        k = (a + b) // 2
        return (i, float(np.log1p(edges[k])), build(a, k), build(k + 1, b))

    return build(0, len(edges))


def gate(node, conditions):
    for i, c, more in reversed(conditions):
        node = (i, c, 0.0, node) if more else (i, c, node, 0.0)
    return node


def structures():
    low = [
        (17, 0.002, False),
        (18, 0.003, False),
        (3, np.log1p(150), False),
        (2, np.log1p(160), False),
        (23, -0.001, False),
    ]
    tcp = [(16, 0.5, True), (15, 0.5, False)]
    tiny = [(8, np.log1p(4 / 1024), False)]
    enough = [(0, 7.5, True), (1, 0.5, False)]
    bulk = [(8, np.log1p(0.125), True), (12, np.log1p(180 / 60), False)]

    def time():
        return levels(
            12, [v / 60 for v in (0.18, 0.35, 0.65, 1, 1.5, 2.4, 4, 7, 12, 25, 60)]
        )

    def latency():
        return levels(3, [20, 35, 50, 65, 80, 95, 115, 130])

    return [
        gate(latency(), low + tiny + [(15, 0.5, True), (22, 6.5, True)] + enough),
        gate(latency(), low + tiny + tcp + [(12, np.log1p(0.8 / 60), True)] + enough),
        gate(time(), low + tcp + bulk + enough),
        gate(time(), low + tcp + bulk + [(0, 1.5, False), (1, 0.5, False)]),
        gate(
            levels(24, [2, 6, 12, 25, 50, 100, 200, 400]),
            low + tcp + bulk + enough + [(14, np.log1p(3600), True)],
        ),
        gate(
            (
                1,
                0.5,
                levels(0, np.expm1([2.5, 4.5, 8.5])),
                levels(1, np.expm1([1.5, 3.5, 7.5])),
            ),
            low + tcp + tiny,
        ),
    ]


def assemble(nodes, name):
    text = BASE.m.model_to_string()
    trees = [e.serialize(n, 60 + i) for i, n in enumerate(nodes)]
    text = re.sub(
        "tree_sizes=.*",
        lambda m: m.group() + " " + " ".join(str(len(s)) for s in trees),
        text,
    )
    text = text.replace("end of trees", "".join(trees) + "end of trees", 1)
    m = e.lgb.Booster(model_str=text)
    cols = []
    start = BASE.offset[-1]
    for t in m.dump_model()["tree_info"][60:]:
        i = t["tree_index"]
        for j in range(t["num_leaves"]):
            if m.get_leaf_output(i, j):
                cols.append(start + j)
                m.set_leaf_output(i, j, 0.0)
        start += t["num_leaves"]
    return write(m, out / (name + ".base")), cols


if __name__ == "__main__":
    model, cols = assemble(structures(), "gated")
    print(len(cols), model.path.stat().st_size, flush=True)
    fit(model, "gated", cols)
