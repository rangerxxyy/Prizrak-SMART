from cohorts import cases
from tail import Model, compact, e, np, train_data, utility, volume


def rankfit():
    m = Model("finalists/tier.bin")
    x = train_data()
    p = m.predict(x)
    u = utility(x)
    z = np.vstack([xx for s in [231000, 231100] for xx, y in cases(s, 220).values()])
    L = m.offset[68]
    A = m.matrix(x)[:, L:]
    B = m.matrix(z)[:, L:]
    weights = np.array(
        [
            m.m.get_leaf_output(i, j)
            for i in range(68, 79)
            for j in range(m.trees[i]["num_leaves"])
        ]
    )
    # Exclude all guard leaves, matched-route support and recovery specialist.
    ids = np.nonzero(
        (weights != 0)
        & (np.asarray(B.sum(0)).ravel() == 0)
        & (np.asarray(A[x[:, 18] > 0.014].sum(0)).ravel() == 0)
    )[0]
    print("free", len(ids))
    A = A[:, ids]
    # Preserve degraded predictions by projecting the ridge solution onto the nullspace
    # of their leaf activations. Objective uses only training-utility deltas.
    ad = np.arange(len(x)) % 18000 // 6000 == 1
    F = A[ad]
    w, V = np.linalg.eigh((F.T @ F).toarray())
    Z = V[:, w < 1e-8]
    print("null", Z.shape)
    g = np.arange(len(x)).reshape(-1, 25)
    top = g[np.arange(len(g)), u[g].argmax(1)]
    i = np.repeat(top, 25)
    j = g.ravel()
    sel = (u[i] - u[j] < 0.11) & (i != j) & ~ad & (u[i] > 0.8)
    i, j = i[sel], j[sel]
    D = A[i] - A[j]
    y = 1.14 * (u[i] - u[j]) - (p[i] - p[j])
    b = np.maximum(0.64, 1.14 * u + 0.157) - p
    H = (D.T @ D + 0.25 * (A.T @ A)).toarray() + 8 * np.eye(len(ids))
    v = D.T @ y + 0.25 * A.T @ b
    d = Z @ np.linalg.solve(Z.T @ H @ Z, Z.T @ v)
    d = np.round(d, 7)
    print(np.max(abs(d)), np.max(abs(F @ d)), np.count_nonzero(d))
    for idx, delta in zip(ids, d):
        t = int(np.searchsorted(m.offset, L + idx, "right") - 1)
        m.m.set_leaf_output(
            t, int(L + idx - m.offset[t]), round(weights[idx] + delta, 7)
        )
    e.h.save_with_transforms(m.m, "out/top.tmp", m.tf)
    mm = compact("top", original=Model("out/top.tmp"))
    # Strip unused training parameters restored by LightGBM.
    s = mm.path.read_text()
    mm.path.write_bytes(
        (
            s.split("end of trees")[0]
            + "end of trees\n\n[transforms]"
            + s.split("[transforms]")[1]
        ).encode()
    )
    return Model(mm.path)


if __name__ == "__main__":
    m = rankfit()
    print(m.path.stat().st_size)
    for s in [229000, 229300, 229400, 249300, 259100, 259200, 259300, 259400]:
        x, calc = e.dataset(s)
        a, b = [calc(t.predict(x))[0] for t in (volume, m)]
        print(s, b["pair"], b["regret"], e.guard(a, b), flush=True)
