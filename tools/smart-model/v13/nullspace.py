from scipy import sparse

from cohorts import BASE, cases, e, np, save
from optimize import export, pairs


def rank():
    x = np.vstack([e.dataset(s)[0] for s in (131000, 131100, 131200)])
    A = BASE.matrix(x)
    w, V = np.linalg.eigh((A.T @ A).toarray())
    Z = V[:, w < 1e-7]
    assert np.max(abs(A @ Z)) < 1e-7
    P = [pairs(a, b, BASE) for a, b in cases(131000, 48).values()]
    D = sparse.vstack([d / np.sqrt(len(b)) for d, b in P])
    y = np.concatenate([b / np.sqrt(len(b)) for d, b in P])
    M = D @ Z
    theta = np.linalg.solve(M.T @ M + 0.036 * np.eye(Z.shape[1]), M.T @ y)
    d = Z @ theta
    d *= min(1, 0.045 / max(np.max(abs(d)), 1e-12))
    d[abs(d) < 1e-10] = 0
    m = export(BASE, np.arange(len(d)), d, "nullspace")
    r = {
        "rank": int((w >= 1e-7).sum()),
        "unused": int((A.sum(axis=0) == 0).sum()),
        "free": Z.shape[1],
        "effective_rank": np.linalg.matrix_rank(M, tol=1e-7),
        "changed": int(np.count_nonzero(d)),
        "train_max_error": abs(m.predict(x) - BASE.predict(x)).max(),
        "train_objective_before": y @ y,
        "train_objective_after": np.linalg.norm(y - D @ d) ** 2,
    }
    print(r)
    from evaluate import run

    r["validation"] = run({"nullspace": m}, [132000, 132100])
    save("nullspace.json", r)


if __name__ == "__main__":
    rank()
