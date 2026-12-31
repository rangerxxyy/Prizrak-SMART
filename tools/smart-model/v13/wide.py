from density import fallback
from maximum import Model, compact, merge, summary, train
from robust import recalibrate


def build():
    base = fallback()
    a = train("tiny", rounds=8, leaves=13, teacher=base)
    b = train("cold", rounds=7, leaves=13, teacher=base)
    c = train("asym", "noise", rounds=12, leaves=19, teacher=base)
    d = train("fast", "noise", rounds=6, leaves=9, teacher=base)
    trees = merge(a, b, c, d)
    # Extra specialist for nonzero loss. Exclude high loss to protect safety decisions.
    more = train("moderate", rounds=7, leaves=12, teacher=base)
    m = compact("wide", trees + more, base)
    return recalibrate(m, "wide-fit")


if __name__ == "__main__":
    summary(
        {"wide": build(), "light": Model("finalists/light.bin")},
        [153000, 153100],
        "stage5",
    )
