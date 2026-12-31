import json

from evaluate import run
from maximum import O, Path, e, np
from sealed import finalists, seeds
from shift import probe


def verify():
    models = finalists()
    expected = json.loads(Path("maximum-results.json").read_text())
    observed = run({"ordered": O, **models}, seeds)
    for s in seeds:
        shift = probe(models, s)
        for k in models:
            row = observed[k][str(s)]
            assert not any(row["flips"]) and not row["veto"] and not shift[k]["flips"]
            assert not e.guard(observed["ordered"][str(s)]["legacy"], row["legacy"])
            for task, values in row["scores"].items():
                for metric, v in values.items():
                    np.testing.assert_allclose(
                        v,
                        expected[k][str(s)]["scores"][task][metric],
                        rtol=0,
                        atol=1e-10,
                    )
            if k in ("ramp", "swift"):
                assert (
                    row["counter"]["speed"]["down"]
                    < observed["ordered"][str(s)]["counter"]["speed"]["down"]
                )
                assert row["scores"]["cold"]["ndcg"] > 0.93
                assert row["scores"]["uncertainty"]["regret"] < 0.015


if __name__ == "__main__":
    verify()
