import itertools

from optimize import (
    BASE,
    cases,
    constraints,
    e,
    export,
    np,
    pairs,
    save,
    sha,
    solve,
    sp,
    tasks,
)
from residual import assemble, gate, levels


def focused(prune=False, volume=0.125):
    def latency():
        return levels(
            3, [25, 45, 65, 90, 115] if prune else [20, 35, 50, 65, 80, 95, 115, 130]
        )

    def time():
        return levels(
            12,
            [
                v / 60
                for v in (
                    [0.35, 1, 2.4, 4]
                    if prune
                    else [0.18, 0.35, 0.65, 1, 1.5, 2.4, 3.5, 5]
                )
            ],
        )

    tcp = (
        8,
        np.log1p(4 / 1024),
        gate(latency(), [(12, np.log1p(0.8 / 60), True), (0, 7.5, True)]),
        gate(
            (
                0,
                1.5,
                gate(time(), [(14, 0.0, False)]),
                gate((14, np.log1p(3600), time(), time()), [(0, 7.5, True)]),
            ),
            [(8, np.log1p(volume), True), (12, np.log1p(6 / 60), False)],
        ),
    )
    udp = gate(
        latency(), [(8, np.log1p(4 / 1024), False), (22, 6.5, True), (0, 7.5, True)]
    )
    return gate(
        (15, 0.5, gate(tcp, [(16, 0.5, True)]), udp),
        [
            (1, 0.5, False),
            (17, 0.002, False),
            (18, 0.003, False),
            (3, np.log1p(150), False),
            (2, np.log1p(160), False),
            (23, -0.25, True),
            (23, -0.01, False),
        ],
    )


def experiment(prune, joint=False, decay=False):
    tag = ("lean" if prune else "joint") if joint else ("small" if prune else "focused")
    if decay:
        tag = "decay" if not prune else "trim"
    m, cols = assemble([focused(prune, 0.25 if joint else 0.125)], tag)
    data = cases(131000, 48)
    pair = [pairs(x, y, m) for x, y in data.values()]
    G = np.array([-D[:, cols].T @ b / len(b) for D, b in pair])
    Q = np.array([(D[:, cols].T @ D[:, cols]).toarray() / len(b) for D, b in pair])
    train = np.vstack(
        [x for x, y in data.values()]
        + [x for s in (131100, 131200) for x, y in cases(s, 20).values()]
    )
    legacy = np.vstack([e.dataset(s)[0] for s in (131000, 131100, 131200)])
    n = len(cols)
    C, h, L = constraints(m, cols, train, legacy, BASE.predict(train).max())
    # Ordered contiguous active leaves per context. Zero at time cutoff.
    print(tag, n, L.nnz, flush=True)
    a, b = (6, 5) if prune else (9, 9)
    assert n == 2 * a + 3 * b
    edges = np.cumsum([0, a, b, b, b, a])
    I = np.eye(n)
    B = np.vstack([np.diff(I[l:r], axis=0) for l, r in itertools.pairwise(edges)])
    end = I[edges[2:5] - 1]
    C = sp.vstack([C, B, -B, end, -end], format="csr")
    h = np.r_[h, np.zeros(len(B)), np.full(len(B), 0.025), np.zeros(6)]
    if decay:
        diff = I[edges[3] : edges[4]] - I[edges[2] : edges[3]]
        C = sp.vstack([C, diff, -diff], format="csr")
        h = np.r_[h, np.zeros(b), np.full(b, 0.012)]
    result = {}
    for idx, name in enumerate(["full"] if prune else ["full"] + tasks):
        keep = np.arange(len(tasks)) != idx - 1
        d = solve(
            Q[keep].sum(0) / len(tasks) + 0.002 * I,
            G[keep].sum(0) / len(tasks),
            C,
            h,
            limit=0.085,
        )
        model = export(m, cols, d, tag + "-" + name)
        assert (
            np.max(
                abs(
                    model.predict(train)
                    - BASE.predict(train)
                    - m.matrix(train)[:, cols] @ d
                )
            )
            < 1e-10
        )
        result[name] = {
            "weights": d,
            "sha": sha(model.path),
            "violation": np.max(C @ d - h),
        }
    save(tag + ".json", result)


if __name__ == "__main__":
    import sys

    for p in (False, True):
        experiment(
            p, "--joint" in sys.argv or "--decay" in sys.argv, "--decay" in sys.argv
        )
