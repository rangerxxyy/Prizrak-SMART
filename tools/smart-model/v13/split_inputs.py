"""Preserve original float64 features near learned split thresholds across libm builds."""

from cohorts import cases, cf, e, np, save
from maximum import O
from sealed import finalists, seeds


def boundaries():
    cuts = [set() for _ in range(30)]

    def visit(t):
        if "split_feature" in t:
            cuts[t["split_feature"]].add(t["threshold"])
            visit(t["left_child"])
            visit(t["right_child"])

    for m in [O, *finalists().values()]:
        for t in m.trees:
            visit(t["tree_structure"])
    data = {}
    for s in seeds:
        x = np.vstack(
            [a for a, y in cases(s).values()]
            + [a for pair in cf(s + 40, 1000).values() for a in pair]
        )
        z = e.T(x)
        for i, edges in enumerate(cuts):
            if not edges:
                continue
            b = np.array(sorted(edges))
            j = np.searchsorted(b, z[:, i])
            dist = np.minimum(
                abs(b[np.maximum(j - 1, 0)] - z[:, i]),
                abs(b[np.minimum(j, len(b) - 1)] - z[:, i]),
            )
            for v in np.unique(x[dist < 1e-12, i]):
                if v != 0 and v != 1:
                    data.setdefault(str(s), []).append(
                        [i, v, np.flatnonzero(x[:, i] == v)]
                    )
    save("split-inputs.json", data)


if __name__ == "__main__":
    boundaries()
