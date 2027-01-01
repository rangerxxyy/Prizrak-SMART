"""Bound each residual tree's contribution and scan loss, including new cutoffs."""

import osqp
from scipy import sparse

from cohorts import Model, Path, cases, e, group, np, save
from evaluate import run
from maximum import O, compact
from prune_max import shrink


def retime(t, k):
    if isinstance(t, float):
        return t
    i, c, l, r = t
    # Inner guards with identical cutoffs disable all residuals simultaneously.
    # Outer staggered guards remain and also protect the tiny and cold experts.
    if (i, c) in ((17, 0.002), (18, 0.003)) and r == 0.0:
        return retime(l, k)
    return i, c, retime(l, k), retime(r, k)


def build(k, energy=False, variation=False):
    m = Model("finalists/" + k + ".bin")
    trees = [shrink(t["tree_structure"], {}) for t in m.trees]
    raw = m.path.read_text()
    blocks = [
        e.serialize(n if i < 60 else retime(n, k), i, True) for i, n in enumerate(trees)
    ]
    p = Path("out/spread.tmp")
    p.write_bytes(
        (
            raw.split("tree_sizes=")[0]
            + "tree_sizes="
            + " ".join(str(len(b)) for b in blocks)
            + "\n\n"
            + "".join(blocks)
            + "end of trees"
            + raw.split("end of trees")[1]
        ).encode()
    )
    spread = compact("spread-" + k, original=Model(p))
    x = np.vstack([a for a, y in cases(171000, 160).values()])
    a = spread.matrix(x)[:, spread.offset[60] :]
    weights = np.array(
        [
            spread.m.get_leaf_output(i, j)
            for i in range(60, len(trees))
            for j in range(spread.trees[i]["num_leaves"])
        ]
    )
    cols = np.flatnonzero(weights)
    A = a[:, cols]
    # Preserve the teacher on active rows, and regularize poorly observed leaves.
    H = A.T @ A + 2 * sparse.eye(len(cols))
    limit = 0.105 if k == "swift" else 0.08
    qp = osqp.OSQP()
    if variation:
        # Positive and negative components. Weighted L1 bounds total change
        # when guards turn off, including cancellation across trees.
        Z = sparse.hstack([A, -A], format="csr")
        count = H.diagonal() - 2
        g = H @ weights[cols]
        P = Z.T @ Z + 2 * sparse.eye(2 * len(cols))
        q = np.r_[-g, g] + 0.006 * np.tile(count, 2)
        qp.setup(
            P=sparse.csc_matrix(P),
            q=q,
            A=sparse.eye(len(q), format="csc"),
            l=np.zeros(len(q)),
            u=np.full(len(q), limit),
            eps_abs=1e-7,
            eps_rel=1e-8,
            verbose=False,
            max_iter=30000,
        )
    else:
        qp.setup(
            P=sparse.csc_matrix(
                H + (0.03 * sparse.diags(H.diagonal()) if energy else 0)
            ),
            q=-(H @ weights[cols]),
            A=sparse.eye(len(cols), format="csc"),
            l=np.full(len(cols), -limit),
            u=np.full(len(cols), limit),
            eps_abs=1e-8,
            eps_rel=1e-9,
            verbose=False,
        )
    res = qp.solve(raise_error=True)
    assert res.info.status_val == 1
    xout = res.x[: len(cols)] - res.x[len(cols) :] if variation else res.x
    for col, v in zip(cols, xout, strict=True):
        pos = spread.offset[60] + col
        idx = int(np.searchsorted(spread.offset, pos, "right") - 1)
        spread.m.set_leaf_output(idx, int(pos - spread.offset[idx]), float(round(v, 7)))
    e.h.save_with_transforms(spread.m, str(p), O.tf)
    return compact(
        ("tv-" if variation else "energy-" if energy else "bounded-") + k,
        original=Model(p),
    )


def sweep(models, seed):
    cuts = {0.002, 0.007}

    def visit(t):
        if "split_feature" not in t:
            return
        if t["split_feature"] == 17 and 0 < t["threshold"] < 0.01:
            cuts.add(t["threshold"])
        visit(t["left_child"])
        visit(t["right_child"])

    for m in models.values():
        for t in m.trees:
            visit(t["tree_structure"])
    cuts = sorted(cuts)
    x = np.vstack(
        [
            group(seed + i, n, 6)[0]
            for i, n in enumerate(["bulk", "cold", "idle", "uncertainty"])
        ]
    )
    x[:, 18] = 0.001
    z = np.tile(x, (2 * len(cuts), 1))
    z[:, 17] = np.repeat(
        np.array(cuts).repeat(2) + np.tile([-1e-10, 1e-10], len(cuts)), len(x)
    )
    report = {}
    for k, m in models.items():
        delta = np.diff(m.predict(z).reshape(len(cuts), 2, -1), axis=1)[:, 0]
        report[k] = {
            "cuts": cuts,
            "max_abs": abs(delta).max(1),
            "worst": abs(delta).max(),
            "worst_up": delta.max(),
            "mean_total_variation": abs(delta).sum(0).mean(),
        }
    return report


if __name__ == "__main__":
    models = {"ordered": O}
    for k in ("swift", "ramp"):
        models[k] = Model("finalists/" + k + ".bin")
        models["bounded-" + k] = build(k)
        models["energy-" + k] = build(k, True)
    r = sweep(models, 172050)
    d = run(models, [172000, 172100])
    save("boundary-validation.json", {"sweep": r, "metrics": d})
    for k, v in r.items():
        print(
            k, v["worst"], v["mean_total_variation"], d[k]["172000"]["scores"]["loss"]
        )
