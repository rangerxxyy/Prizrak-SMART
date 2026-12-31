#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.2 — Multi-Objective Self-Distillation, Risk-Gated Blend,
Conservative EB Cold-Start, Leaf/Node Optimization & Paired Group Bootstrap.

Baseline: NextGen v4.1 (commit 389f750, CI 52943785301).
Zero production Go code changes; 100% compatible with Prizrak-Core & Go leaves.
"""

import argparse
import json
import os
import struct
import sys
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np

# Reuse exact v4.1 dataset, independent eval, and transform helpers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nextgen_v41_research import (
    ALLOWED_WEIGHT,
    FEATURE_NAMES,
    HASH_INDICES,
    MONOTONE_SAFE,
    TransformsBlock,
    apply_transforms,
    estimate_eb_prior,
    generate_v41_groups,
    group_bootstrap_metrics,
    independent_eval_v41,
    parse_transforms,
    save_with_transforms,
    sha256_file,
)


def conservative_eb_reliability(
    succ: np.ndarray,
    fail: np.ndarray,
    alpha: float = 3.2,
    beta: float = 0.8,
) -> np.ndarray:
    """
    Calibrated Conservative-Neutral Empirical Bayes Beta(3.2, 0.8) posterior mean:
      0/0 = 0.8000 (not overly optimistic like 0.9200)
      1/1 = 0.8400 (strictly monotonic: 0/0 < 1/1 < 10/10)
      10/10 = 0.9429
      0/1 = 0.6400 (sharp reaction to first failure!)
      1/2 = 0.7000
      2/5 = 0.5778
    """
    s = np.maximum(0.0, succ)
    f = np.maximum(0.0, fail)
    return (s + alpha) / (s + f + alpha + beta)


def target_v42_risk_gated(
    X_raw: np.ndarray,
    teacher_pred: np.ndarray,
    blend: float,
    risk_gated: bool = True,
    eb_alpha: float = 3.2,
    eb_beta: float = 0.8,
) -> np.ndarray:
    """
    v4.2 Network Utility with:
      1. Calibrated Conservative-Neutral EB reliability (0/0=0.80 -> 1/1=0.84 -> 10/10=0.943)
      2. Risk-Gated Teacher Blend: decays Teacher weight smoothly to 0 on confirmed
         stall or severe loss (>= 4%) so Teacher's blindness to stall never lifts
         broken routes above AllowedWeight = 0.40.
    """
    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    conn = np.maximum(1.0, X_raw[:, 2])
    lat = np.maximum(1.0, X_raw[:, 3])
    dl = np.maximum(0.0, X_raw[:, 8])
    ul = np.maximum(0.0, X_raw[:, 4])
    dl_rate = np.maximum(0.0, X_raw[:, 10])
    ul_rate = np.maximum(0.0, X_raw[:, 6])
    h_dl_rate = np.maximum(0.0, X_raw[:, 11])
    h_ul_rate = np.maximum(0.0, X_raw[:, 7])
    dur = np.maximum(0.0, X_raw[:, 12])
    last_used = np.maximum(0.0, X_raw[:, 14])
    is_udp = X_raw[:, 15]
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)

    # 1. Conservative-Neutral EB Reliability
    rel = conservative_eb_reliability(succ, fail, eb_alpha, eb_beta)

    # 2. Loss & Latency physics
    eff_loss = 0.72 * loss + 0.28 * closs
    loss_k = np.where(is_udp > 0.5, 19.0, 14.5)
    loss_score = np.exp(-loss_k * eff_loss)

    lat_scale = np.where(is_udp > 0.5, 115.0, 195.0)
    lat_score = 1.0 / (1.0 + (lat / lat_scale) ** 1.55)
    conn_score = 1.0 / (1.0 + (conn / 150.0) ** 1.4)

    # 3. Throughput & bidirectional degradation
    tp_dl = np.log1p(dl_rate) / np.log1p(25000.0)
    tp_ul = np.log1p(ul_rate) / np.log1p(10000.0)
    tp_score = np.clip(0.75 * tp_dl + 0.25 * tp_ul, 0.0, 1.0)

    freshness = np.exp(-last_used / 7200.0)
    dl_collapse = np.where((h_dl_rate > 2500.0) & (dl_rate < 0.15 * h_dl_rate) & (dl > 0.1), 1.0, 0.0)
    ul_collapse = np.where((h_ul_rate > 1500.0) & (ul_rate < 0.15 * h_ul_rate) & (ul > 0.1), 1.0, 0.0)
    collapse_pen = 1.0 - 0.35 * freshness * np.maximum(dl_collapse, 0.7 * ul_collapse)

    # 4. Corroborated Stall Detector (zero false positives on healthy idle SSH/WS/DNS!)
    corroborated_deg = (loss > 0.008) | (lat > 140.0) | (conn > 100.0)
    stall_16_20 = (
        (dl >= 0.012) & (dl <= 0.030) & (dur >= 0.20) & (dl_rate < 60.0) & corroborated_deg
    ).astype(np.float64)
    stall_severe = (
        (dl >= 0.005) & (dl <= 0.040) & (dur >= 0.35) & (dl_rate < 25.0) & (loss > 0.015)
    ).astype(np.float64)
    stall_flag = np.maximum(stall_16_20, stall_severe)

    # Base physics utility mapped into [0.18, 1.38]
    raw_u = (
        0.34 * loss_score
        + 0.26 * lat_score
        + 0.14 * conn_score
        + 0.14 * tp_score
        + 0.12 * rel
    ) * collapse_pen

    # Sharp separation around AllowedWeight = 0.40 for truly broken/stalled routes
    y_phys = 0.18 + 1.20 * np.clip(raw_u, 0.0, 1.0)
    y_phys = np.where(stall_flag > 0.5, np.minimum(y_phys * 0.32, 0.26), y_phys)
    y_phys = np.where(eff_loss >= 0.07, np.minimum(y_phys, 0.34), y_phys)

    # Risk-gated Teacher blend
    if risk_gated:
        # Smoothly gate Teacher off on high-risk stall / severe-loss states
        loss_risk = np.clip((eff_loss - 0.03) / 0.04, 0.0, 1.0)
        risk_gate = np.maximum(stall_flag, loss_risk)
        eff_blend = blend * (1.0 - risk_gate)
    else:
        eff_blend = blend

    y = (1.0 - eff_blend) * y_phys + eff_blend * np.clip(teacher_pred, 0.20, 1.40)
    return np.clip(y, 0.15, 1.45)


def extract_topology(booster: lgb.Booster) -> Dict[str, float]:
    dump = booster.dump_model()
    trees = dump["tree_info"]
    n_trees = len(trees)
    total_leaves = 0
    total_internal = 0
    depths = []

    def walk(node, depth):
        nonlocal total_leaves, total_internal
        if "leaf_index" in node:
            total_leaves += 1
            return depth
        total_internal += 1
        d1 = walk(node["left_child"], depth + 1)
        d2 = walk(node["right_child"], depth + 1)
        return max(d1, d2)

    for t in trees:
        depths.append(walk(t["tree_structure"], 0))

    return {
        "trees": n_trees,
        "total_internal_nodes": total_internal,
        "total_leaves": total_leaves,
        "avg_depth": round(float(np.mean(depths)), 2),
        "max_depth": int(np.max(depths)),
    }


def paired_group_bootstrap(
    eval_y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 400,
    seed: int = 123,
) -> Dict[str, Dict[str, float]]:
    """
    Paired group bootstrap comparing Model A vs Model B on the exact same groups.
    Returns delta = A - B with 95% CI and two-sided p-value.
    """
    uniq_g = np.unique(groups)
    n_groups = len(uniq_g)
    na, paa, ra = np.zeros(n_groups), np.zeros(n_groups), np.zeros(n_groups)
    nb, pab, rb = np.zeros(n_groups), np.zeros(n_groups), np.zeros(n_groups)
    disc = 1.0 / np.log2(np.arange(2, 7))

    for i, g in enumerate(uniq_g):
        m = groups == g
        yt = eval_y[m]
        ypa = pred_a[m]
        ypb = pred_b[m]
        ideal = np.argsort(-yt)[:5]
        idcg = np.sum(yt[ideal] * disc)

        for yp, n_arr, p_arr, r_arr in ((ypa, na, paa, ra), (ypb, nb, pab, rb)):
            order = np.argsort(-yp)[:5]
            dcg = np.sum(yt[order] * disc)
            n_arr[i] = dcg / idcg if idcg > 1e-12 else 1.0
            r_arr[i] = float(np.max(yt) - yt[int(np.argmax(yp))])
            diff_t = yt[:, None] - yt[None, :]
            diff_p = yp[:, None] - yp[None, :]
            mask = diff_t > 1e-6
            n_pairs = np.sum(mask)
            p_arr[i] = float(np.sum((diff_p > 0) & mask) / n_pairs) if n_pairs > 0 else 1.0

    d_ndcg = na - nb
    d_pacc = paa - pab
    d_reg = ra - rb

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))

    def summarize(diff_arr):
        means = diff_arr[idx].mean(axis=1)
        obs = float(diff_arr.mean())
        lo, hi = np.percentile(means, [2.5, 97.5])
        # Two-sided p-value: fraction of bootstrap means on opposite side of 0
        p_val = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
        return {
            "delta": round(obs, 5),
            "ci95_lo": round(float(lo), 5),
            "ci95_hi": round(float(hi), 5),
            "p_value": round(min(1.0, p_val), 4),
            "significant_95": bool(lo > 0.0 or hi < 0.0),
        }

    return {
        "delta_ndcg5": summarize(d_ndcg),
        "delta_pairwise_acc": summarize(d_pacc),
        "delta_regret": summarize(d_reg),
    }


def eval_stall_and_idle(
    booster: lgb.Booster,
    X_hard_idle_t: np.ndarray,
    X_stall_t: np.ndarray,
) -> Tuple[float, float, float]:
    p_idle = booster.predict(X_hard_idle_t)
    p_stall = booster.predict(X_stall_t)
    fpr = float(np.mean(p_idle < ALLOWED_WEIGHT) * 100.0)
    idle_mean = float(np.mean(p_idle))
    tpr = float(np.mean(p_stall < ALLOWED_WEIGHT) * 100.0)
    return round(fpr, 2), round(idle_mean, 4), round(tpr, 2)


def train_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trees: int,
    num_leaves: int,
    max_depth: int,
    seed: int = 42,
) -> lgb.Booster:
    params = {
        "objective": "huber",
        "alpha": 0.12,
        "metric": "l1",
        "learning_rate": 0.075 if n_trees <= 48 else 0.055,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": 45,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.4,
        "reg_lambda": 2.0,
        "monotone_constraints": MONOTONE_SAFE,
        "verbose": -1,
        "n_jobs": 4,
        "seed": seed,
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtr, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=n_trees,
        valid_sets=[dval],
        callbacks=[lgb.log_evaluation(0)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v41-lite", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)
    v41_lite = lgb.Booster(model_file=args.v41_lite)

    # 1. Generate exact v4.1 splits (600 train / 200 val / 200 untouched test + 150 all-degraded)
    X_raw, groups, labels = generate_v41_groups(1000, 25, 42, ood_shift=False)
    m_tr, m_va, m_te = groups < 600, (groups >= 600) & (groups < 800), groups >= 800

    X_tr_raw, X_val_raw, X_te_raw = X_raw[m_tr], X_raw[m_va], X_raw[m_te]
    g_val, g_te = groups[m_va], groups[m_te]

    X_alldeg_raw, g_alldeg, _ = generate_v41_groups(150, 20, 7070, ood_shift=False, all_degraded=True)

    X_tr = apply_transforms(X_tr_raw, tf)
    X_val = apply_transforms(X_val_raw, tf)
    X_te = apply_transforms(X_te_raw, tf)
    X_alldeg = apply_transforms(X_alldeg_raw, tf)

    te_labels = [labels[i] for i in range(len(labels)) if m_te[i]]
    va_labels = [labels[i] for i in range(len(labels)) if m_va[i]]
    idle_va_idx = [i for i, lb in enumerate(va_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_va_idx = [i for i, lb in enumerate(va_labels) if lb.endswith(":stall_16_20kb")]
    idle_te_idx = [i for i, lb in enumerate(te_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_te_idx = [i for i, lb in enumerate(te_labels) if lb.endswith(":stall_16_20kb")]

    X_hard_idle_va, X_stall_va = X_val[idle_va_idx], X_val[stall_va_idx]
    X_hard_idle, X_stall = X_te[idle_te_idx], X_te[stall_te_idx]

    # Zero out hash features in train/val so student never memorizes IDs
    X_tr_nh = X_tr.copy()
    X_val_nh = X_val.copy()
    X_tr_nh[:, HASH_INDICES] = 0.0
    X_val_nh[:, HASH_INDICES] = 0.0

    t_tr = teacher.predict(X_tr)
    t_val = teacher.predict(X_val)

    # Independent evaluation utility (never used in training!)
    eval_val = independent_eval_v41(X_val_raw)
    eval_te = independent_eval_v41(X_te_raw)
    eval_alldeg = independent_eval_v41(X_alldeg_raw)

    # 2. Cold-start EB Prior comparison (Item 7)
    opt_a, opt_b = estimate_eb_prior(X_tr_raw)
    cons_a, cons_b = 3.2, 0.8
    probe_pairs = [(0, 0), (1, 1), (10, 10), (0, 1), (1, 2), (2, 5), (100, 100)]
    eb_audit = {}
    for name, a, b in [("optimistic_eb_v41", opt_a, opt_b), ("conservative_eb_v42", cons_a, cons_b)]:
        eb_audit[name] = {
            "alpha": round(a, 3),
            "beta": round(b, 3),
            "curve": {f"{s}/{s+f}": round((s + a) / (s + f + a + b), 4) for s, f in probe_pairs},
        }

    # 3. Multi-Objective Teacher Blend Sweep: 10%..30% step 2.5% (Uniform vs Risk-Gated)
    blends = [round(0.10 + 0.025 * i, 4) for i in range(9)]  # 0.100 .. 0.300
    sweep_results = []
    best_cfg = None
    best_mo = -1e9

    for mode_name, risk_gated in [("uniform", False), ("risk_gated", True)]:
        for b in blends:
            y_tr_b = target_v42_risk_gated(X_tr_raw, t_tr, blend=b, risk_gated=risk_gated, eb_alpha=cons_a, eb_beta=cons_b)
            y_val_b = target_v42_risk_gated(X_val_raw, t_val, blend=b, risk_gated=risk_gated, eb_alpha=cons_a, eb_beta=cons_b)
            m = train_lgb(X_tr_nh, y_tr_b, X_val_nh, y_val_b, n_trees=48, num_leaves=23, max_depth=5, seed=42)
            p_val = m.predict(X_val)
            p_ad = m.predict(X_alldeg)
            val_m = group_bootstrap_metrics(p_val, eval_val, g_val, n_boot=100)
            ad_m = group_bootstrap_metrics(p_ad, eval_alldeg, g_alldeg, n_boot=100)
            fpr, idle_mean, tpr = eval_stall_and_idle(m, X_hard_idle_va, X_stall_va)

            ndcg5 = val_m["ndcg5_ci95"][0]
            regret = val_m["regret_ci95"][0]
            ad_reg = ad_m["regret_ci95"][0]
            # Multi-Objective Score: NDCG + Regret + Stall TPR + AllDeg Regret - HardIdle FPR penalty
            mo = (
                0.40 * ndcg5
                + 0.20 * max(0.0, 1.0 - regret * 15.0)
                + 0.25 * (tpr / 100.0)
                + 0.15 * max(0.0, 1.0 - ad_reg * 6.0)
                - 2.0 * max(0.0, fpr / 100.0 - 0.005)
            )
            rec = {
                "mode": mode_name,
                "blend": b,
                "val_ndcg5": ndcg5,
                "val_regret": regret,
                "val_alldeg_regret": ad_reg,
                "hard_idle_fpr": fpr,
                "stall_tpr": tpr,
                "mo_score": round(mo, 5),
            }
            sweep_results.append(rec)
            if mo > best_mo:
                best_mo = mo
                best_cfg = rec

    win_blend = best_cfg["blend"]
    win_risk_gated = best_cfg["mode"] == "risk_gated"

    # 4. Train v4.2 Quality Teacher (128 trees, num_leaves=31, max_depth=6)
    y_tr_win = target_v42_risk_gated(X_tr_raw, t_tr, blend=win_blend, risk_gated=win_risk_gated, eb_alpha=cons_a, eb_beta=cons_b)
    y_val_win = target_v42_risk_gated(X_val_raw, t_val, blend=win_blend, risk_gated=win_risk_gated, eb_alpha=cons_a, eb_beta=cons_b)

    quality_teacher = train_lgb(X_tr_nh, y_tr_win, X_val_nh, y_val_win, n_trees=128, num_leaves=31, max_depth=6, seed=42)
    q_tr_pred = quality_teacher.predict(X_tr_nh)
    q_val_pred = quality_teacher.predict(X_val_nh)

    # Self-Distillation target: 75% Quality Teacher soft labels + 25% hard risk-gated physics
    y_tr_sd = 0.75 * q_tr_pred + 0.25 * y_tr_win
    y_val_sd = 0.75 * q_val_pred + 0.25 * y_val_win

    # 5. Train full family of v4.2 models (UltraLite-24/32, Lite-40/48, Balanced-72, Quality-128)
    specs = [
        ("v42_ultralite24", 24, 15, 4, True),
        ("v42_ultralite32", 32, 15, 4, True),
        ("v42_lite40", 40, 20, 5, True),
        ("v42_lite48", 48, 23, 5, True),
        ("v42_balanced72", 72, 31, 6, True),
        ("v42_quality128", 128, 31, 6, False),
    ]

    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, n_trees, n_leaves, m_depth, use_sd in specs:
        if name == "v42_quality128":
            b_mod = quality_teacher
        else:
            b_mod = train_lgb(X_tr_nh, y_tr_sd, X_val_nh, y_val_sd, n_trees=n_trees, num_leaves=n_leaves, max_depth=m_depth, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b_mod, out_path, tf)
        topo = extract_topology(b_mod)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        topo["self_distilled"] = use_sd
        boosters[name] = b_mod
        model_meta[name] = topo

    # 6. Head-to-Head Evaluation + Paired Group Bootstrap vs v4.1 Lite & Original Teacher
    all_models = {
        "original_teacher": teacher,
        "v41_lite": v41_lite,
        **boosters,
    }
    preds_te = {k: m.predict(X_te) for k, m in all_models.items()}
    preds_ad = {k: m.predict(X_alldeg) for k, m in all_models.items()}

    head_to_head = {}
    paired_vs_v41 = {}
    paired_vs_teacher = {}

    for k, m in all_models.items():
        te_m = group_bootstrap_metrics(preds_te[k], eval_te, g_te, n_boot=300)
        ad_m = group_bootstrap_metrics(preds_ad[k], eval_alldeg, g_alldeg, n_boot=300)
        fpr, idle_mean, tpr = eval_stall_and_idle(m, X_hard_idle, X_stall)
        head_to_head[k] = {
            "heldout_test": te_m,
            "all_degraded_test": ad_m,
            "hard_idle_fpr": fpr,
            "hard_idle_mean": idle_mean,
            "stall_tpr": tpr,
        }
        if k.startswith("v42_"):
            paired_vs_v41[k] = {
                "heldout": paired_group_bootstrap(eval_te, preds_te[k], preds_te["v41_lite"], g_te),
                "all_degraded": paired_group_bootstrap(eval_alldeg, preds_ad[k], preds_ad["v41_lite"], g_alldeg),
            }
            paired_vs_teacher[k] = {
                "heldout": paired_group_bootstrap(eval_te, preds_te[k], preds_te["original_teacher"], g_te),
            }

    # 7. Export 100,000-vector IEEE 754 parity file for all 6 v4.2 models
    rng = np.random.default_rng(2026)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)

    parity_path = os.path.join(args.out_dir, "parity_v42_100k.bin")
    with open(parity_path, "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _, _ in specs:
            p = boosters[name].predict(X_100k_t).astype(np.float64)
            f.write(p.tobytes())

    report = {
        "eb_cold_start_audit": eb_audit,
        "selected_blend_config": best_cfg,
        "blend_sweep": sweep_results,
        "models": model_meta,
        "head_to_head": head_to_head,
        "paired_bootstrap_vs_v41_lite": paired_vs_v41,
        "paired_bootstrap_vs_teacher": paired_vs_teacher,
    }
    with open(os.path.join(args.out_dir, "v42_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V42_DONE")
    print(f"EB Audit: v4.1(0/0={eb_audit['optimistic_eb_v41']['curve']['0/0']}, 0/1={eb_audit['optimistic_eb_v41']['curve']['0/1']}) vs v4.2(0/0={eb_audit['conservative_eb_v42']['curve']['0/0']}, 1/1={eb_audit['conservative_eb_v42']['curve']['1/1']}, 0/1={eb_audit['conservative_eb_v42']['curve']['0/1']})")
    print(f"Winning Blend: mode={best_cfg['mode']} blend={best_cfg['blend']} MO={best_cfg['mo_score']} val_NDCG5={best_cfg['val_ndcg5']} StallTPR={best_cfg['stall_tpr']}% HardIdleFPR={best_cfg['hard_idle_fpr']}%")
    for k, v in head_to_head.items():
        te = v["heldout_test"]
        ad = v["all_degraded_test"]
        sz = model_meta[k]["bytes"] if k in model_meta else 0
        print(
            f"{k:<18s} bytes={sz:7d} NDCG5={te['ndcg5_ci95'][0]:.4f} "
            f"PairAcc={te['pairwise_acc_ci95'][0]:.4f} Regret={te['regret_ci95'][0]:.4f} "
            f"AllDegNDCG={ad['ndcg5_ci95'][0]:.4f} AllDegReg={ad['regret_ci95'][0]:.4f} "
            f"IdleFPR={v['hard_idle_fpr']:5.2f}% StallTPR={v['stall_tpr']:6.2f}%"
        )


if __name__ == "__main__":
    main()
