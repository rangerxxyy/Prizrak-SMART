# AEE v2.1 validation protocol

This adds independent evaluation tools; it does not change the v1.4 Clock release or make AEE candidates production-ready.

## Independent synthetic holdout

From this directory:

```powershell
python validate_holdout.py --model aee-state/Model-experimental.bin
```

The fixed seed set in `validate_holdout.py` is disjoint from the AEE training seeds and rotating development challenge. The validator is not imported by `auto_evolve.py`; it compares the candidate against the frozen Clock, checks the immutable 80-tree prefix and transform block, resource limits, all available guard metrics, and structural inference cost. This is a reproducible independent synthetic holdout, **not** a secret benchmark or proof of field performance.

## Real telemetry CSV

CSV must contain `f0` through `f29`, exactly matching the 30 raw feature slots consumed by the model. Optional labels require both `group_id` and `utility`; every group must have exactly 25 routes.

```powershell
python validate_real_csv.py --csv path\to\telemetry.csv --model aee-state\Model-experimental.bin
```

Without labels, the report is limited to feature drift and host-side inference timing. It cannot say whether route ranking improved. PSI >= 0.2 is a review flag, not an automatic rejection. The synthetic cohort is only a rough distribution reference; replace it with a versioned, representative historical training reference before using drift alerts operationally.

## Important limits

- Never feed holdout rows or real validation labels into AEE's candidate-training loop.
- Real-world ranking claims require trustworthy outcome labels or controlled paired route experiments.
- Host-side Python timing is not a Keenetic CPU/RAM benchmark.
- Keep the Clock baseline and published releases unchanged. Promotion requires a separate router soak test.
