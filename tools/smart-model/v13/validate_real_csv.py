"""Validate SMART models against real, labelled route telemetry CSV.

Required columns: f0..f29 (the exact 30 raw prepareFeatures slots).
Optional columns: group_id and utility. For ranking metrics each group_id must
contain exactly 25 routes and utility must be a comparable per-route outcome.
Without labels, this tool reports drift and inference diagnostics only.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from cohorts import CLOCK, Model, group, save, sha


def psi(reference, actual, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(reference, edges)[0] / max(1, len(reference))
    b = np.histogram(actual, edges)[0] / max(1, len(actual))
    a = np.clip(a, 1e-6, None)
    b = np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


def ranking_metrics(pred, utility):
    p, y = pred.reshape(-1, 25), utility.reshape(-1, 25)
    top = np.argsort(-p, axis=1)[:, :5]
    ideal = np.argsort(-y, axis=1)[:, :5]
    discounts = 1 / np.log2(np.arange(2, 7))
    dcg = (np.take_along_axis(y, top, 1) * discounts).sum(1)
    idcg = (np.take_along_axis(y, ideal, 1) * discounts).sum(1)
    regret = y.max(1) - y[np.arange(len(y)), p.argmax(1)]
    i, j = np.triu_indices(25, 1)
    delta = y[:, i] - y[:, j]
    mask = np.abs(delta) > 0.05
    pair = 1 - (mask & ((p[:, i] - p[:, j]) * delta <= 0)).sum(1) / np.maximum(mask.sum(1), 1)
    return {"groups": int(len(y)), "ndcg_mean": float(np.mean(dcg / np.maximum(idcg, 1e-12))),
            "regret_mean": float(regret.mean()), "pair_accuracy_mean": float(pair.mean())}


def latency(model, x, repeats=30):
    samples = []
    # Warm up model/runtime before measuring complete groups (25 routes).
    model.predict(x[:25])
    for _ in range(repeats):
        start = time.perf_counter_ns()
        model.predict(x[:25])
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"p50_ms_per_25": float(np.percentile(samples, 50)),
            "p95_ms_per_25": float(np.percentile(samples, 95)),
            "p99_ms_per_25": float(np.percentile(samples, 99))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", default="real-telemetry-report.json")
    args = ap.parse_args()
    cols = [f"f{i}" for i in range(30)]
    with Path(args.csv).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise SystemExit("CSV has no header")
        missing = [c for c in cols if c not in reader.fieldnames]
        if missing:
            raise SystemExit("CSV missing required feature columns: " + ", ".join(missing))
        rows = list(reader)
    if len(rows) < 25:
        raise SystemExit("Need at least 25 rows")
    try:
        x = np.asarray([[float(row[c]) for c in cols] for row in rows], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Feature columns must be numeric: {exc}")
    if not np.isfinite(x).all():
        raise SystemExit("Feature columns contain non-finite values")
    candidate = Model(args.model)
    if candidate.tf.raw_block != CLOCK.tf.raw_block:
        raise SystemExit("model transform block differs from Clock")
    pred, base_pred = candidate.predict(x), CLOCK.predict(x)
    # A generated reference cohort is used only as a drift reference, not as ground truth.
    reference = np.vstack([group(992001 + i, "bulk", 40)[0] for i in range(8)])
    drift = {}
    for i, col in enumerate(cols):
        drift[col] = {"psi": psi(reference[:, i], x[:, i]),
                      "ks_pvalue": float(ks_2samp(reference[:, i], x[:, i]).pvalue)}
    labeled = all(c in rows[0] for c in ("utility", "group_id"))
    metrics = None
    if labeled:
        if any(not row["group_id"] or not row["utility"] for row in rows):
            raise SystemExit("group_id and utility cannot contain missing values")
        sizes = Counter(row["group_id"] for row in rows)
        if any(size != 25 for size in sizes.values()):
            raise SystemExit("Every labelled group_id must contain exactly 25 rows")
        try:
            utility = np.asarray([float(row["utility"]) for row in rows], dtype=np.float64)
        except ValueError as exc:
            raise SystemExit(f"utility must be numeric: {exc}")
        if not np.isfinite(utility).all():
            raise SystemExit("utility contains non-finite values")
        # CSV rows need not be contiguous by group_id. Reorder both predictions
        # and labels into stable 25-row groups before calculating ranking metrics.
        grouped_indices = {}
        for index, row in enumerate(rows):
            grouped_indices.setdefault(row["group_id"], []).append(index)
        order = np.asarray([i for indices in grouped_indices.values() for i in indices], dtype=np.int64)
        utility = utility[order]
        pred = pred[order]
        base_pred = base_pred[order]
        metrics = {"clock": ranking_metrics(base_pred, utility),
                   "candidate": ranking_metrics(pred, utility)}
    result = {
        "csv": str(Path(args.csv)),
        "rows": int(len(rows)),
        "candidate_sha256": sha(candidate.path),
        "candidate_bytes": candidate.path.stat().st_size,
        "labelled_ranking_available": labeled,
        "ranking": metrics,
        "feature_drift": drift,
        "drift_warning_features": [k for k, v in drift.items() if v["psi"] >= 0.2],
        "latency_host_ms_per_25": {"clock": latency(CLOCK, x),
                                   "candidate": latency(candidate, x)},
        "interpretation": "PSI >= 0.2 is a review flag, not proof of failure. Host latency is not Keenetic latency. Unlabelled CSV cannot establish model quality."
    }
    save(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "feature_drift"},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
