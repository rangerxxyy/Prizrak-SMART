from density import fallback
from maximum import compact, gate, merge, np, scaled, summary, train
from robust import recalibrate
from shift import probe, save


def fit(fast=False):
    base = fallback()
    a = train("tiny", rounds=7 if fast else 8, leaves=18 if fast else 13, teacher=base)
    b = train("cold", rounds=6 if fast else 7, leaves=17 if fast else 13, teacher=base)
    c = train(
        "ramp",
        "noise",
        rounds=8 if fast else 15,
        leaves=30 if fast else 20,
        teacher=base,
    )
    d = train("fast", "noise", rounds=6, leaves=9, teacher=base)
    # The common gate must only relax for asymmetric bulk traffic.
    trees = merge(a, b, c, d)

    def adjust(n, k):
        if isinstance(n, float):
            return n
        i, c, l, r = n
        if i == 8 and c == scaled(8, np.log1p(4 / 1024)):
            limits = [(17, 0.002, False), (18, 0.003, False)]
            l = gate(l, limits + [(1, scaled(1, 12.5), False)]) if l != 0.0 else l

            def inner(t):
                if isinstance(t, float):
                    return t
                j, w, u, v = t
                if j == 0 and w == scaled(0, 1.5):
                    return j, w, gate(u, limits) if u != 0.0 else u, inner(v)
                if j == 6:
                    return j, w, u, gate(v, limits) if v != 0.0 else v
                return j, w, inner(u), inner(v)

            return i, c, l, inner(r)
        bound = 0.003 + 0.005 * ((k * 7) % len(trees)) / (len(trees) - 1)
        if i in (17, 18):
            c = bound if i == 17 else bound * 1.2
        return i, c, adjust(l, k), adjust(r, k)

    trees = [adjust(t, k) for k, t in enumerate(trees)]
    return recalibrate(compact("ramp-raw", trees, base), "swift" if fast else "ramp")


if __name__ == "__main__":
    m = fit(True)
    summary({"swift": m}, [153000, 153100], "stage7")
    r = probe({"swift": m}, 153100)
    save("swift-shift.json", r)
    print(r["swift"])
