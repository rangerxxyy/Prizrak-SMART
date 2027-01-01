from cohorts import Model, e, group, np, save
from maximum import scaled
from prune_max import shrink
from special_eval import local

clock = Model("finalists/clock.bin")
assert shrink(local.trees[67]["tree_structure"], {0: (-np.inf, scaled(0, 1.5))}) == 0
result = {}
for s in range(510000, 510500, 100):
    x, y = group(s, "cold", 400)
    p, q = local.predict(x), clock.predict(x)
    a, b = [e.ranking(u, y) for u in (p, q)]
    i, j = [u.reshape(-1, 25).argmax(1) + np.arange(400) * 25 for u in (p, q)]
    change = i != j
    t = np.expm1(x[:, 12]) * 60
    # Move last contribution to the mutually exclusive branch at tree 67 in memory.
    transformed = e.h.apply_transforms(x, clock.tf)
    prefix = clock.m.predict(transformed, num_iteration=67, num_threads=2)
    fused = prefix + clock.m.predict(
        transformed, start_iteration=79, num_iteration=1, num_threads=2
    )
    for k in range(68, 79):
        fused += clock.m.predict(
            transformed, start_iteration=k, num_iteration=1, num_threads=2
        )
    result[s] = {
        "active": int((p != q).sum()),
        "switches": change.sum(),
        "shorter": (t[j] < t[i]).sum(),
        "wins": (y[j] > y[i]).sum(),
        "losses": (y[j] < y[i]).sum(),
        "delta": {k: (b[k] - a[k]).mean() for k in a},
        "reordered_bits": (q.view("uint64") != fused.view("uint64")).sum(),
        "max_error": abs(q - fused).max(),
        "changed_winners": (fused.reshape(-1, 25).argmax(1) != j % 25).sum(),
    }
save("dense-cold.json", result)
print(result[510000])
