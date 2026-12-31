"""Additional replay, diagnostic only. Never feed these rows back into fit."""

import ast

from cohorts import BASE, Model, Path, e, group, json, np, save


def definitions(file, names):
    tree = ast.parse(Path("..", file).read_text(encoding="utf-8-sig"))
    tree.body = [
        v
        for v in tree.body
        if isinstance(v, ast.FunctionDef)
        and v.name in names
        or isinstance(v, ast.Assign)
        and isinstance(v.targets[0], ast.Name)
        and v.targets[0].id in names
    ]
    ns = {"np": np}
    exec(compile(tree, file, "exec"), ns)  # noqa: S102 - local tracked definitions only
    return ns


def stress():
    old = definitions("v12_conflict_audit.py", ["make_row", "cases"])["cases"]
    matched = definitions("v12_pairwise_aligned.py", ["cohort"])["cohort"]
    split = np.zeros(30, dtype=int)

    def count(node):
        if "split_feature" in node:
            split[node["split_feature"]] += 1
            count(node["left_child"])
            count(node["right_child"])

    for tree in BASE.trees:
        count(tree["tree_structure"])
    assert split.sum() == BASE.offset[-1] - len(BASE.trees)
    result = {"split_count": split}
    rng = np.random.default_rng(140031)
    # Broader route mixtures, including TCP and UDP other than DNS.
    batches = []
    for i, task in enumerate(("udp", "idle", "cold", "bulk", "stale", "loss")):
        x, _ = group(140100 + i, task, 400)
        x[:, 19:22] = rng.integers(0, 100, (len(x), 3))
        x[:, 26:30] = rng.integers(1, [501, 1001, 10001, 201], (len(x), 4))
        if task == "udp":
            x[:5000, 22] = 1
            x[:5000, 25] = 3
        batches.append(x)
    z = np.vstack(batches)
    p = BASE.predict(z)
    for k in json.loads(Path("freeze.json").read_text()) | json.loads(
        Path("ordered-freeze.json").read_text()
    ):
        m = Model("finalists/" + k + ".bin")
        q = m.predict(z)
        r = {
            "stress_flips": int(((p < 0.4) != (q < 0.4)).sum()),
            "stress_rows": len(p),
            "non_dns_udp_changed": int((p[:5000] != q[:5000]).sum()),
            "replay": {},
            "boundary": {},
        }
        for name, (a, b, _) in old.items():
            r[name] = [
                float(-np.diff(t.predict(np.vstack([a, b])))[0]) for t in (BASE, m)
            ]
        for s in (2324001, 2324011, 2324021):
            x, y = matched(s)
            a, b = [t.predict(x) for t in (BASE, m)]
            ra, rb = e.ranking(a, y), e.ranking(b, y)
            l, fn = e.dataset(s + 1000)
            v = BASE.predict(l)
            w = m.predict(l)
            r["replay"][s] = {
                "delta": {j: np.mean(rb[j] - ra[j]) for j in ra},
                "flips": np.sum((a < 0.4) != (b < 0.4)),
                "legacy_veto": e.guard(fn(v)[0], fn(w)[0]),
                "legacy_flips": np.sum((v < 0.4) != (w < 0.4)),
            }
        for name, i, c in [
            ("age", 14, np.log1p(3600)),
            ("loss", 17, 0.002),
            ("success", 0, 7.5),
            ("failure", 1, 0.5),
        ]:
            x = batches[3].copy()
            x[:, i] = c - (0.5 if i < 2 else 1e-8)
            y = x.copy()
            y[:, i] = c + (0.5 if i < 2 else 1e-8)
            a, b = [t.predict(y) - t.predict(x) for t in (BASE, m)]
            r["boundary"][name] = {
                "max_added": abs(b - a).max(),
                "base_max": abs(a).max(),
                "candidate_max": abs(b).max(),
            }
        result[k] = r
    save("audit.json", result)


if __name__ == "__main__":
    stress()
