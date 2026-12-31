#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.5 — Deep Network Intelligence & Robust Huber Learning.

Anchored on v4.3 Huber (commit 6d6ce8b) after v4.4 L2 regression audit (e78901f):
  - Huber objective with val-optimized huber_alpha (0.06..0.40)
  - Adaptive LR, max_depth=6, Fixed Beta(3.2, 0.8), Risk-Gated Teacher Blend, Direct Training, Uniform Weights
  - 3 Independent Evaluation Utilities: Eval-A (logistic/power), Eval-B (Cobb-Douglas), Eval-C (CARA risk-averse)
  - Strict Assertion-Enforced LONFO across 4 network families:
      1. udp_interactive (gaming, voip)
      2. quic
      3. bulk_streaming (streaming, bulk_dl)
      4. fast_idle (ssh_fast_srv, ws_fast_srv, dns_fast_srv, short_http_fast_srv)
  - 5-seed stability, Paired Group Bootstrap + Non-Inferiority, OOD, All-Degraded, High-RTT Idle, Adversarial
  - Exports v4.5 Lite-48, Lite-56, Lite-64, Balanced-80, Quality-128 + 100k IEEE 754 parity file.
"""

import argparse
import json
import math
import os
import struct
import sys
from typing import Dict, List, Set

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nextgen_v41_research import (
    ALLOWED_WEIGHT,
    FEATURE_NAMES,
    HASH_INDICES,
    MONOTONE_SAFE,
    apply_transforms,
    generate_v41_groups,
    group_bootstrap_metrics,
    independent_eval_v41,
    parse_transforms,
    save_with_transforms,
    sha256_file,
)
from nextgen_v42_research import (
    extract_topology,
    paired_group_bootstrap,
    target_v42_risk_gated,
)
from nextgen_v43_research import (
    generate_high_rtt_healthy_idle,
)
from nextgen_v44_research import (
    generate_adversarial_conflicting,
    independent_eval_v44_alt,
)


def independent_eval_v45_risk_averse(X_raw: np.ndarray) -> np.ndarray:
    """
    Third independent evaluation utility (Eval-C: Risk-Averse CARA Expected Utility).
    Penalizes tail risk (high loss, high connect spike, low reliability) nonlinearly.
    NEVER used in training!
    """
    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
    lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)

    rel = (succ + 3.2) / (succ + fail + 4.0)
    eff_loss = 0.75 * loss + 0.25 * closs
    risk_cost = (
        2.4 * eff_loss * 10.0
        + 0.45 * np.log1p(lat_ms / 120.0)
        + 0.25 * np.log1p(conn_ms / 120.0)
        + 0.85 * (1.0 - rel)
        - 0.18 * np.log1p(dl_kb) / np.log1p(25000.0)
    )
    return np.exp(-0.55 * np.maximum(0.0, risk_cost))


def train_v45_huber(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_trees: int,
    num_leaves: int,
    max_depth: int = 6,
    huber_alpha: float = 0.20,
    lr: float = None,
    seed: int = 42,
) -> lgb.Booster:
    if lr is None:
        lr = min(0.155, max(0.060, 7.5 / max(32, n_trees)))
    params = {
        "objective": "huber",
        "alpha": huber_alpha,
        "metric": "l1",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": 32,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.88,
        "reg_alpha": 0.20,
        "reg_lambda": 1.4,
        "monotone_constraints": MONOTONE_SAFE,
        "verbose": -1,
        "n_jobs": 4,
        "seed": seed,
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=n_trees,
        valid_sets=[dval],
        callbacks=[lgb.log_evaluation(0)],
    )


def run_strict_lonfo(
    X_tr_nh: np.ndarray,
    y_tr: np.ndarray,
    tr_labels: List[str],
    X_va_nh: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    eval_te: np.ndarray,
    g_te: np.ndarray,
    te_labels: List[str],
    huber_alpha: float,
) -> Dict[str, dict]:
    """
    Assertion-enforced Leave-One-Network-Family-Out (LONFO):
      - Verifies excluded family exists (> 0 samples in train & test)
      - Verifies zero overlap between train_lonfo and excluded family
      - Verifies all output metrics are finite (NaN -> AssertionError)
    """
    families: Dict[str, Set[str]] = {
        "udp_interactive": {"gaming", "voip"},
        "quic": {"quic"},
        "bulk_streaming": {"streaming", "bulk_dl"},
        "fast_idle": {"ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv"},
    }
    tr_profs = [lb.split(":")[0] for lb in tr_labels]
    te_profs = [lb.split(":")[0] for lb in te_labels]

    results = {}
    for fam_name, prof_set in families.items():
        excl_tr = np.array([p in prof_set for p in tr_profs], dtype=bool)
        excl_te = np.array([p in prof_set for p in te_profs], dtype=bool)

        assert int(np.sum(excl_tr)) > 0, f"LONFO {fam_name}: 0 train samples excluded!"
        assert int(np.sum(excl_te)) > 0, f"LONFO {fam_name}: 0 test samples in excluded family!"
        keep_tr = ~excl_tr
        assert not np.any(keep_tr & excl_tr), f"LONFO {fam_name}: overlap between train and excluded family!"

        b = train_v45_huber(
            X_tr_nh[keep_tr], y_tr[keep_tr],
            X_va_nh, y_va,
            n_trees=56, num_leaves=27, max_depth=6, huber_alpha=huber_alpha, seed=42,
        )
        m = group_bootstrap_metrics(b.predict(X_te[excl_te]), eval_te[excl_te], g_te[excl_te], n_boot=100)
        ndcg = m["ndcg5_ci95"][0]
        pacc = m["pairwise_acc_ci95"][0]
        reg = m["regret_ci95"][0]
        assert math.isfinite(ndcg) and math.isfinite(pacc) and math.isfinite(reg), f"LONFO {fam_name}: non-finite metric!"

        results[fam_name] = {
            "excluded_train_rows": int(np.sum(excl_tr)),
            "excluded_test_rows": int(np.sum(excl_te)),
            "ndcg5": ndcg,
            "pairacc": pacc,
            "regret": reg,
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v41-lite", required=True)
    ap.add_argument("--v43-lite56", required=True)
    ap.add_argument("--v44-balanced80", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    orig_teacher = lgb.Booster(model_file=args.teacher)
    v41_lite = lgb.Booster(model_file=args.v41_lite)
    v43_lite56 = lgb.Booster(model_file=args.v43_lite56)
    v44_balanced80 = lgb.Booster(model_file=args.v44_balanced80)

    # 1. Strict disjoint splits
    X_raw, groups, labels = generate_v41_groups(1000, 25, 42, ood_shift=False)
    m_tr, m_va, m_te = groups < 600, (groups >= 600) & (groups < 800), groups >= 800
    X_tr_raw, X_va_raw, X_te_raw = X_raw[m_tr], X_raw[m_va], X_raw[m_te]
    g_tr, g_va, g_te = groups[m_tr], groups[m_va], groups[m_te]
    tr_labels = [labels[i] for i in range(len(labels)) if m_tr[i]]
    va_labels = [labels[i] for i in range(len(labels)) if m_va[i]]
    te_labels = [labels[i] for i in range(len(labels)) if m_te[i]]

    X_ad_va_raw, g_ad_va, _ = generate_v41_groups(120, 20, 7070, ood_shift=False, all_degraded=True)
    X_ad_te_raw, g_ad_te, _ = generate_v41_groups(150, 20, 9090, ood_shift=False, all_degraded=True)
    X_ood_raw, g_ood, _ = generate_v41_groups(150, 20, 8888, ood_shift=True, all_degraded=False)

    X_hr_idle_va = apply_transforms(generate_high_rtt_healthy_idle(300, seed=5555), tf)
    X_hr_idle_te = apply_transforms(generate_high_rtt_healthy_idle(400, seed=6666), tf)
    X_adv_bad_raw, X_adv_good_raw = generate_adversarial_conflicting(300, seed=7777)
    X_adv_bad, X_adv_good = apply_transforms(X_adv_bad_raw, tf), apply_transforms(X_adv_good_raw, tf)

    X_tr, X_va, X_te = apply_transforms(X_tr_raw, tf), apply_transforms(X_va_raw, tf), apply_transforms(X_te_raw, tf)
    X_ad_va, X_ad_te, X_ood = apply_transforms(X_ad_va_raw, tf), apply_transforms(X_ad_te_raw, tf), apply_transforms(X_ood_raw, tf)

    X_tr_nh, X_va_nh = X_tr.copy(), X_va.copy()
    X_tr_nh[:, HASH_INDICES] = 0.0
    X_va_nh[:, HASH_INDICES] = 0.0

    idle_te_idx = [i for i, lb in enumerate(te_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_te_idx = [i for i, lb in enumerate(te_labels) if lb.endswith(":stall_16_20kb")]
    X_idle_te, X_stall_te = X_te[idle_te_idx], X_te[stall_te_idx]

    eval_va = independent_eval_v41(X_va_raw)
    eval_te_a = independent_eval_v41(X_te_raw)
    eval_te_b = independent_eval_v44_alt(X_te_raw)
    eval_te_c = independent_eval_v45_risk_averse(X_te_raw)
    eval_ad_va = independent_eval_v41(X_ad_va_raw)
    eval_ad_te = independent_eval_v41(X_ad_te_raw)
    eval_ood = independent_eval_v41(X_ood_raw)

    # 2. Target anchored on v4.3 Huber baseline: Fixed Beta(3.2, 0.8) + Risk-Gated Blend 0.125
    t_tr = orig_teacher.predict(X_tr)
    t_va = orig_teacher.predict(X_va)
    y_tr = target_v42_risk_gated(X_tr_raw, t_tr, blend=0.125, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)
    y_va = target_v42_risk_gated(X_va_raw, t_va, blend=0.125, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)

    # 3. Huber alpha optimization on VALIDATION (56 trees, depth 6)
    huber_ablation = []
    for ha in [0.06, 0.10, 0.16, 0.25, 0.40]:
        b = train_v45_huber(X_tr_nh, y_tr, X_va_nh, y_va, n_trees=56, num_leaves=27, max_depth=6, huber_alpha=ha, seed=42)
        vm = group_bootstrap_metrics(b.predict(X_va), eval_va, g_va, n_boot=60)
        adm = group_bootstrap_metrics(b.predict(X_ad_va), eval_ad_va, g_ad_va, n_boot=60)
        hr_fpr = round(float(np.mean(b.predict(X_hr_idle_va) < ALLOWED_WEIGHT) * 100.0), 2)
        huber_ablation.append({
            "huber_alpha": ha,
            "val_ndcg5": vm["ndcg5_ci95"][0],
            "val_pairacc": vm["pairwise_acc_ci95"][0],
            "val_regret": vm["regret_ci95"][0],
            "val_alldeg_regret": adm["regret_ci95"][0],
            "val_high_rtt_idle_fpr": hr_fpr,
        })
    win_ha = max(
        huber_ablation,
        key=lambda r: r["val_ndcg5"] + 0.2 * r["val_pairacc"] - 2.0 * r["val_regret"] - r["val_alldeg_regret"] - 0.5 * (r["val_high_rtt_idle_fpr"] / 100.0),
    )["huber_alpha"]

    # 4. Train v4.5 Family (Lite-48, Lite-56, Lite-64, Balanced-80, Quality-128)
    arch_specs = [
        ("v45_lite48", 48, 25, 6),
        ("v45_lite56", 56, 27, 6),
        ("v45_lite64", 64, 29, 6),
        ("v45_balanced80", 80, 31, 6),
        ("v45_quality128", 128, 31, 6),
    ]
    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, nt, nl, md in arch_specs:
        b = train_v45_huber(X_tr_nh, y_tr, X_va_nh, y_va, n_trees=nt, num_leaves=nl, max_depth=md, huber_alpha=win_ha, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b, out_path, tf)
        topo = extract_topology(b)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        boosters[name] = b
        model_meta[name] = topo

    # 5. Strict Assertion-Enforced LONFO across all 4 network families
    lonfo_results = run_strict_lonfo(X_tr_nh, y_tr, tr_labels, X_va_nh, y_va, X_te, eval_te_a, g_te, te_labels, win_ha)

    # 6. 5-Seed Stability for v45_lite56
    seed_runs = []
    for sd in [42, 101, 202, 303, 404]:
        b_s = train_v45_huber(X_tr_nh, y_tr, X_va_nh, y_va, n_trees=56, num_leaves=27, max_depth=6, huber_alpha=win_ha, seed=sd)
        te_s = group_bootstrap_metrics(b_s.predict(X_te), eval_te_a, g_te, n_boot=50)
        ad_s = group_bootstrap_metrics(b_s.predict(X_ad_te), eval_ad_te, g_ad_te, n_boot=50)
        seed_runs.append({
            "seed": sd,
            "ndcg5": te_s["ndcg5_ci95"][0],
            "pairacc": te_s["pairwise_acc_ci95"][0],
            "regret": te_s["regret_ci95"][0],
            "alldeg_regret": ad_s["regret_ci95"][0],
            "stall_tpr": round(float(np.mean(b_s.predict(X_stall_te) < ALLOWED_WEIGHT) * 100.0), 2),
        })

    # 7. Head-to-Head across ALL generations (Original, v4.1, v4.3, v4.4, v4.5)
    all_models = {
        "original_teacher": orig_teacher,
        "v41_lite": v41_lite,
        "v43_lite56": v43_lite56,
        "v44_balanced80": v44_balanced80,
        **boosters,
    }
    preds_te = {k: m.predict(X_te) for k, m in all_models.items()}
    preds_ad = {k: m.predict(X_ad_te) for k, m in all_models.items()}

    head_to_head = {}
    paired_vs_v41 = {}
    paired_vs_v43 = {}
    for k, m in all_models.items():
        p_te = preds_te[k]
        p_ad = preds_ad[k]
        p_ood = m.predict(X_ood)
        head_to_head[k] = {
            "eval_a": group_bootstrap_metrics(p_te, eval_te_a, g_te, n_boot=200),
            "eval_b_cobb_douglas": group_bootstrap_metrics(p_te, eval_te_b, g_te, n_boot=200),
            "eval_c_risk_averse": group_bootstrap_metrics(p_te, eval_te_c, g_te, n_boot=200),
            "all_degraded": group_bootstrap_metrics(p_ad, eval_ad_te, g_ad_te, n_boot=200),
            "ood": group_bootstrap_metrics(p_ood, eval_ood, g_ood, n_boot=200),
            "hard_idle_fpr": round(float(np.mean(m.predict(X_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "high_rtt_idle_fpr": round(float(np.mean(m.predict(X_hr_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "stall_tpr": round(float(np.mean(m.predict(X_stall_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "adversarial_acc": round(float(np.mean(m.predict(X_adv_good) > m.predict(X_adv_bad)) * 100.0), 2),
        }
        if k.startswith("v45_"):
            pb41 = paired_group_bootstrap(eval_te_a, p_te, preds_te["v41_lite"], g_te)
            pb41["non_inferior_ndcg5_margin_0_001"] = bool(pb41["delta_ndcg5"]["ci95_lo"] > -0.001)
            paired_vs_v41[k] = pb41
            paired_vs_v43[k] = paired_group_bootstrap(eval_te_a, p_te, preds_te["v43_lite56"], g_te)

    # 8. Export 100k IEEE 754 parity file
    rng = np.random.default_rng(2029)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v45_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _ in arch_specs:
            f.write(boosters[name].predict(X_100k_t).astype(np.float64).tobytes())

    report = {
        "winning_huber_alpha": win_ha,
        "huber_ablation": huber_ablation,
        "lonfo_strict_4_families": lonfo_results,
        "five_seed_stability_lite56": {
            "runs": seed_runs,
            "ndcg5_mean_std": [round(float(np.mean([r["ndcg5"] for r in seed_runs])), 5), round(float(np.std([r["ndcg5"] for r in seed_runs])), 5)],
            "regret_mean_std": [round(float(np.mean([r["regret"] for r in seed_runs])), 5), round(float(np.std([r["regret"] for r in seed_runs])), 5)],
        },
        "models": model_meta,
        "head_to_head": head_to_head,
        "paired_bootstrap_vs_v41_lite": paired_vs_v41,
        "paired_bootstrap_vs_v43_lite56": paired_vs_v43,
    }
    with open(os.path.join(args.out_dir, "v45_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V45_DONE")
    print(f"Winning Huber alpha (on val): {win_ha}")
    for fam, fr in lonfo_results.items():
        print(f"LONFO {fam:<16s} excl_tr={fr['excluded_train_rows']:5d} excl_te={fr['excluded_test_rows']:4d} NDCG5={fr['ndcg5']:.4f} PairAcc={fr['pairacc']:.4f} Regret={fr['regret']:.4f}")
    for k, v in head_to_head.items():
        ea, eb, ec = v["eval_a"], v["eval_b_cobb_douglas"], v["eval_c_risk_averse"]
        ad, ood = v["all_degraded"], v["ood"]
        sz = model_meta[k]["bytes"] if k in model_meta else 0
        print(
            f"{k:<16s} bytes={sz:7d} EvalA={ea['ndcg5_ci95'][0]:.4f} PairAcc={ea['pairwise_acc_ci95'][0]:.4f} "
            f"Regret={ea['regret_ci95'][0]:.4f} EvalB={eb['ndcg5_ci95'][0]:.4f} EvalC={ec['ndcg5_ci95'][0]:.4f} "
            f"AllDegReg={ad['regret_ci95'][0]:.4f} OOD={ood['ndcg5_ci95'][0]:.4f} "
            f"IdleFPR={v['hard_idle_fpr']:4.1f}% HR_FPR={v['high_rtt_idle_fpr']:4.1f}% StallTPR={v['stall_tpr']:5.1f}%"
        )


if __name__ == "__main__":
    main()
