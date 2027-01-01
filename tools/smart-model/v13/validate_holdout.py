"""Independent, non-training validation for AEE candidates.

Run from tools/smart-model/v13:
  python validate_holdout.py --model aee-state/Model-experimental.bin
This module is deliberately not imported by auto_evolve.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cohorts import CLOCK, Model, cases, cf, e, group, save, sha
from evaluate import run

# Fixed seeds disjoint from AEE's training, development and rotating challenge ranges.
# This is a reproducible holdout, not a cryptographically secret benchmark.
HOLDOUT_SEEDS = (991001, 991101, 991201, 991301, 991401, 991501, 991601, 991701)
CLOCK_SHA256 = "55bd5b50941e0cc9714714bbcca1e86b7d8a971aca030fefd0046400bdba18a9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", default="aee-state/holdout-report.json")
    args = ap.parse_args()
    candidate = Model(args.model)
    if sha(CLOCK.path) != CLOCK_SHA256:
        raise SystemExit("Clock SHA-256 mismatch")
    if candidate.tf.raw_block != CLOCK.tf.raw_block:
        raise SystemExit("transform block differs from frozen Clock")
    if candidate.path.stat().st_size > 131072 or len(candidate.trees) > 96:
        raise SystemExit("resource budget exceeded")
    # Ensure immutable prefix at the serialized-tree level.
    from v14_leaf import blocks
    clock_trees = blocks(CLOCK.path.read_text())[1]
    candidate_trees = blocks(candidate.path.read_text())[1]
    if candidate_trees[:80] != clock_trees[:80]:
        raise SystemExit("first 80 Clock trees were modified")

    report = run({"clock": CLOCK, "candidate": candidate}, list(HOLDOUT_SEEDS),
                 False, reference_model=CLOCK)
    failures = []
    for seed in HOLDOUT_SEEDS:
        row = report["candidate"][str(seed)]
        base = report["clock"][str(seed)]
        if e.guard(base["legacy"], row["legacy"]):
            failures.append({"seed": seed, "guard": e.guard(base["legacy"], row["legacy"])})
        if row["veto"] or row["flips"] != base["flips"] or row["counter"] != base["counter"]:
            failures.append({"seed": seed, "reason": "veto/flips/counter regression"})
        for task, metrics in base["scores"].items():
            for metric, old in metrics.items():
                new = row["scores"][task][metric]
                if old is None or new is None:
                    if old != new:
                        failures.append({"seed": seed, "reason": f"undefined {task}.{metric}"})
                elif (new > old if metric in ("regret", "below") else new < old):
                    failures.append({"seed": seed, "reason": f"{task}.{metric} regression"})

    # Structural inference-cost comparison on the same independent feature rows.
    x = np.vstack([group(seed, "bulk", 40)[0] for seed in HOLDOUT_SEEDS])
    base_cost, candidate_cost = CLOCK.cost(x), candidate.cost(x)
    cost_ok = (
        candidate_cost["mean_comparisons"] <= base_cost["mean_comparisons"] * 1.15
        and candidate_cost["max_path_bound"] <= base_cost["max_path_bound"] + 6
    )
    if not cost_ok:
        failures.append({"reason": "inference structural budget", "clock": base_cost,
                         "candidate": candidate_cost})
    result = {
        "holdout_seeds": list(HOLDOUT_SEEDS),
        "clock_sha256": CLOCK_SHA256,
        "candidate_sha256": sha(candidate.path),
        "candidate_bytes": candidate.path.stat().st_size,
        "candidate_trees": len(candidate.trees),
        "passed": not failures,
        "failures": failures,
        "inference_cost": {"clock": base_cost, "candidate": candidate_cost,
                           "passed": cost_ok},
        "metrics": report,
        "note": "Reproducible independent synthetic holdout; not real-world proof."
    }
    save(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "metrics"},
                     indent=2, allow_nan=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
