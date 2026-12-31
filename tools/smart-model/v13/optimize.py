"""One-shot squared hinge active set and constrained alternatives."""

from pathlib import Path

import numpy as np
import osqp
from scipy import sparse as sp
from scipy.optimize import linprog, minimize

from cohorts import BASE, Model, cases, e, save, sha, tasks

out = Path("out")
out.mkdir(exist_ok=True)


def write(m, p):
    e.h.save_with_transforms(m, str(p), BASE.tf)
    assert p.stat().st_size <= 112640
    return Model(p)


def export(model, cols, d, name):
    m = e.lgb.Booster(model_file=str(model.path))
    for i, v in zip(cols, d):
        t = int(np.searchsorted(model.offset, i, "right") - 1)
        j = int(i - model.offset[t])
        m.set_leaf_output(t, j, m.get_leaf_output(t, j) + float(v))
    return write(m, out / (name + ".bin"))


def directions(G):
    unit = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-14)
    avg = unit.mean(0)
    pc = unit.copy()
    for i, v in enumerate(pc):
        for j, u in enumerate(unit):
            if i != j:
                v -= min(0, v @ u) * u
    w = np.ones(len(G)) / len(G)

    def simple(f):
        r = minimize(
            lambda a: f(a @ unit),
            w,
            bounds=[(0, 1)] * len(w),
            constraints={"type": "eq", "fun": lambda a: a.sum() - 1},
            method="SLSQP",
            tol=1e-10,
        )
        assert r.success, r.message
        return r.x @ unit

    mg = simple(lambda v: v @ v)
    ca = simple(lambda v: avg @ v + 0.5 * np.linalg.norm(avg) * np.linalg.norm(v))
    ca = avg + 0.5 * np.linalg.norm(avg) * ca / max(np.linalg.norm(ca), 1e-12)
    return unit, {"mean": avg, "pcgrad": pc.mean(0), "mgda": mg, "cagrad": ca}


def pairs(x, y, model):
    i = np.arange(len(y))
    j = i // 25 * 25 + (i + 7) % 25
    i = i[y[i] - y[j] > 0.04]
    j = j[i]
    p = BASE.predict(x)
    b = 0.35 * (y[i] - y[j]) - (p[i] - p[j])
    a = model.matrix(x)
    D = (a[i] - a[j])[b > 0]
    return D, b[b > 0]


def constraints(model, cols, train, legacy, cap=1.0):
    x = np.vstack([train, legacy])
    a = model.matrix(x)[:, cols]
    p = BASE.predict(x)
    # Never expand reference range outside [0,1], reserve half of threshold distance.
    hi = np.minimum(np.maximum(cap - p, 0), np.where(p < 0.4, (0.4 - p) * 0.5, np.inf))
    lo = np.minimum(np.maximum(p, 0), np.where(p >= 0.4, (p - 0.4) * 0.5, np.inf))
    ids = np.arange(len(train), len(x)).reshape(3, -1)[:, :18000].reshape(-1, 25)
    ids = np.take_along_axis(ids, np.argsort(p[ids]), axis=1)
    i, j = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    C = sp.vstack([a, -a, a[i] - a[j]], format="csr")
    h = np.r_[hi, lo, 0.8 * (p[j] - p[i])]
    mask = np.diff(C.indptr) > 0
    return C[mask], h[mask], a[len(train) :]


def solve(H, g, C, h, mode="qp", limit=0.045):
    n = len(g)
    l1 = mode in ("lp", "l1")
    I = np.eye(n)
    A = np.vstack([I, -I])
    b = np.full(2 * n, limit)
    if l1:
        A = np.block([[A, np.zeros_like(A)], [I, -I], [-I, -I]])
        b = np.r_[b, np.zeros(2 * n)]
        H = sp.block_diag([H, np.zeros_like(H)]).toarray()
        g = np.r_[g, np.full(n, 1e-5)]
    for step in range(60):
        if mode == "lp":
            r = linprog(g, A, b, bounds=(None, None))
            assert r.success
            d = r.x[:n]
        else:
            s = osqp.OSQP()
            s.setup(
                P=sp.csc_matrix(H),
                q=g,
                A=sp.csc_matrix(A),
                l=None,
                u=b,
                verbose=False,
                eps_abs=1e-9,
                eps_rel=1e-8,
                max_iter=30000,
            )
            r = s.solve(raise_error=False)
            if r.info.status_val not in (1, 2):
                r = minimize(
                    lambda z: 0.5 * z @ H @ z + z @ g,
                    np.zeros(len(g)),
                    jac=lambda z: H @ z + g,
                    method="SLSQP",
                    constraints={
                        "type": "ineq",
                        "fun": lambda z, b=b, A=A: b - A @ z,
                        "jac": lambda z, A=A: -A,
                    },
                    tol=1e-11,
                )
                assert r.success, r.message
            d = r.x[:n]
        violation = C @ d - h
        idx = np.flatnonzero(violation > 2e-8)
        if not len(idx):
            d[abs(d) < 3e-8] = 0
            return d
        idx = idx[np.argsort(-violation[idx])[:256]]
        rows = np.unique(np.column_stack([C[idx].toarray(), h[idx]]), axis=0)
        A = np.vstack([A, np.pad(rows[:, :n], ((0, 0), (0, len(g) - n)))])
        b = np.r_[b, rows[:, n]]
    raise RuntimeError("active set failed")


def fit(model, tag, eligible=None):
    data = cases(131000, 48)
    pair = [pairs(x, y, model) for x, y in data.values()]
    allG = np.array([-D.T @ b / len(b) for D, b in pair])
    if eligible is None:
        eligible = np.argsort(np.linalg.norm(allG, axis=0))[-48:]
    cols = np.asarray(eligible)
    G = allG[:, cols]
    Q = np.array([(D[:, cols].T @ D[:, cols]).toarray() / len(b) for D, b in pair])
    train = np.vstack(
        [x for x, y in data.values()]
        + [x for s in (131100, 131200) for x, y in cases(s, 20).values()]
    )
    legacy = np.vstack([e.dataset(s)[0] for s in (131000, 131100, 131200)])
    C, h, L = constraints(model, cols, train, legacy)
    n = len(cols)
    I = np.eye(n)
    U, dirs = directions(G)
    H = Q.mean(0) + 0.003 * I
    g = G.mean(0)
    report = {
        "tasks": tasks,
        "cols": cols,
        "cosine": U @ U.T,
        "legacy_rank": np.linalg.matrix_rank((L.T @ L).toarray()),
        "counts": [len(b) for D, b in pair],
        "methods": {},
    }

    def trial(name, d):
        m = export(model, cols, d, tag + "-" + name)
        assert (
            np.max(
                abs(
                    m.predict(train)
                    - BASE.predict(train)
                    - model.matrix(train)[:, cols] @ d
                )
            )
            < 1e-10
        )
        report["methods"][name] = {
            "sha": sha(m.path),
            "norm": np.linalg.norm(d),
            "changed": np.count_nonzero(d),
            "max_violation": max(0.0, np.max(C @ d - h, initial=0)),
            "gain": -G @ d - 0.5 * np.einsum("i,kij,j->k", d, Q, d),
        }
        print(tag, name, round(np.linalg.norm(d), 6), flush=True)

    for mode in ("qp", "lp", "l1"):
        trial(mode, solve(H, g, C, h, mode))
    trial(
        "pareto",
        solve(H, g, sp.vstack([C, U], format="csr"), np.r_[h, np.zeros(len(G))]),
    )
    for name, v in dirs.items():
        trial(name, solve(I, 0.08 * v, C, h))
    if tag == "leaf":
        trial(
            "strict",
            solve(
                H,
                g,
                sp.vstack([C, L, -L], format="csr"),
                np.r_[h, np.zeros(2 * L.shape[0])],
            ),
        )
    else:
        for aug in (0, 1):
            d = np.zeros(n)
            lam = np.zeros(len(h))
            for k in range(25):
                r = C @ d - h
                d = np.clip(
                    d - 0.2 * (H @ d + g + C.T @ np.maximum(0, lam + aug * 0.02 * r)),
                    -0.045,
                    0.045,
                )
                lam = np.maximum(0, lam + 0.01 * (C @ d - h))
            trial("augmented" if aug else "lagrange", solve(I, -d, C, h))
        trial(
            "adaptive",
            solve(H + 0.002 * np.diag(1 / np.sqrt(0.01 + H.diagonal())), g, C, h),
        )
        for i, name in enumerate(tasks):
            trial("without_" + name, solve(H - Q[i] / len(G), g - G[i] / len(G), C, h))
    save(tag + ".json", report)


if __name__ == "__main__":
    fit(BASE, "leaf")
