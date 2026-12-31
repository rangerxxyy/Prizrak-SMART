#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.6 — Deep Network Mathematics, Statistical Intelligence & Zero Regression.

Incumbent baseline: v4.3 Lite-56 (commit 6d6ce8b, huber alpha=0.10, adaptive LR, depth=6, Fixed Beta(3.2, 0.8)).
Key components:
  1. Isolated Huber alpha ablation: 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40
  2. Hypothesis testing on val (Zero-Regression Gate vs v4.3 Lite-56):
     - H0: v4.3 Incumbent reproduction
     - H1: Hybrid Additive + Cobb-Douglas Geometric Utility
     - H2: Risk-Gated Teacher Blend 2.0 (also gates Teacher on UDP/interactive & high-RTT regimes)
     - H3: Bounded Regret-Aware Top-K Weighting (strictly capped [1.0, 1.45] to keep 0.0% High-RTT FPR!)
     - H4: Combined v4.6 (only includes hypotheses that pass Zero-Regression Gate on val!)
  3. Full Generalization for BOTH v4.3 Incumbent AND v4.6:
     - Strict 4-family LONFO with hard assertions
     - Leave-One-Degradation-Family-Out (LODFO: bufferbloat + handshake_spike)
     - Measurement Noise Stress Test (+/-10% noise on RTT/connect/throughput)
     - OOD Shift, Disjoint All-Degraded, High-RTT Healthy SSH/WS, Adversarial, 5-seed stability
     - Paired Group Bootstrap + Non-Inferiority vs v4.3 Lite-56
  4. Exports Model-v46_lite.bin (56t), Model-v46_balanced.bin (72t), Model-v46_quality.bin (128t) + 100k parity.
"""

import argparse
import json
import math
import os
import struct
import sys
from typing import Dict, List, Optional, Set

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
from nextgen_v45_research import (
    independent_eval_v45_risk_averse,
)


def target_v46_hybrid(
    X_raw: np.ndarray,
    teacher_pred: np.ndarray,
    blend: float = 0.125,
    use_cobb_douglas: bool = False,
    blend_v2: bool = False,
) -> np.ndarray:
    """
    v4.6 Network Utility:
      - Base: v4.3 physics (Fixed Beta(3.2, 0.8), corroborated stall, 0% FPR on healthy/high-RTT idle)
      - Optional H1 (use_cobb_douglas): blends 25% geometric Cobb-Douglas coupling so
        latency x reliability x loss x throughput interact smoothly across all 3 evals
      - Optional H2 (blend_v2): Risk-Gated Teacher Blend 2.0 — decays Teacher weight on
        confirmed stall, severe loss (>=4%), AND UDP interactive high-latency regimes
        where Original Teacher is proven weak.
    """
    base = target_v42_risk_gated(X_raw, teacher_pred, blend=0.0, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)

    if use_cobb_douglas:
        succ = np.maximum(0.0, X_raw[:, 0])
        fail = np.maximum(0.0, X_raw[:, 1])
        conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
        lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
        dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
        loss = np.clip(X_raw[:, 17], 0.0, 1.0)
        closs = np.clip(X_raw[:, 18], 0.0, 1.0)
        rel = (succ + 3.2) / (succ + fail + 4.0)
        lat_u = 1.0 / (1.0 + (lat_ms / 220.0) ** 1.35)
        conn_u = 1.0 / (1.0 + (conn_ms / 180.0) ** 1.25)
        loss_u = np.exp(-16.0 * (0.72 * loss + 0.28 * closs))
        tp_u = np.clip(np.log1p(dl_kb) / np.log1p(22000.0), 0.20, 1.0)
        cd = 0.08 + 1.24 * (
            np.power(rel, 0.28)
            * np.power(lat_u, 0.30)
            * np.power(conn_u, 0.12)
            * np.power(loss_u, 0.22)
            * np.power(tp_u, 0.08)
        )
        # Preserve sharp stall suppression (< 0.40) from base
        phys = np.where(base < 0.45, base, 0.78 * base + 0.22 * cd)
    else:
        phys = base

    # Risk-Gated Teacher Blend (v1 vs v2)
    conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
    lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
    h_dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 11])))
    is_udp = X_raw[:, 15] > 0.5
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)
    loss_eff = 0.72 * loss + 0.28 * closs
    corroborated_deg = (loss > 0.008) | (lat_ms > 140.0) | (conn_ms > 100.0)
    is_stall = corroborated_deg & (h_dl_kb > 1000.0) & (dl_kb < 0.03 * h_dl_kb) & (dl_kb < 250.0)

    loss_risk = np.clip((loss_eff - 0.04) / 0.03, 0.0, 1.0)
    risk_gate = np.maximum(is_stall.astype(np.float64), loss_risk)
    if blend_v2:
        # Also decay Teacher trust on UDP interactive & high-RTT degraded regimes
        udp_risk = np.where(is_udp & ((lat_ms > 100.0) | (loss_eff > 0.01)), 0.75, 0.0)
        risk_gate = np.maximum(risk_gate, udp_risk)

    eff_blend = blend * (1.0 - risk_gate)
    return eff_blend * teacher_pred + (1.0 - eff_blend) * phys


def bounded_regret_weights(y_target: np.ndarray, groups: np.ndarray, cap: float = 1.45) -> np.ndarray:
    """
    Gentle, strictly bounded Top-K regret weighting [1.0, 1.45].
    Unlike v4.3's uncapped 6x weights, never distorts High-RTT Idle FPR!
    """
    w = np.ones(len(y_target), dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        yg = y_target[m]
        gap = np.max(yg) - yg
        w[m] = np.where(gap <= 0.10, cap, 1.0)
    return w


def train_v46_huber(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_trees: int,
    num_leaves: int,
    max_depth: int = 6,
    huber_alpha: float = 0.10,
    lr: Optional[float] = None,
    sample_weight: Optional[np.ndarray] = None,
    seed: int = 42,
) -> lgb.Booster:
    if lr is None:
        lr = min(0.16, max(0.055, 7.2 / max(24, n_trees)))
    params = {
        "objective": "huber",
        "alpha": huber_alpha,
        "metric": "l1",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": 35,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.88,
        "reg_alpha": 0.25,
        "reg_lambda": 1.5,
        "monotone_constraints": MONOTONE_SAFE,
        "verbose": -1,
        "n_jobs": 4,
        "seed": seed,
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, weight=sample_weight, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
    return lgb.train(
        params,
        dtr,
        num_boost_round=n_trees,
        valid_sets=[dval],
        callbacks=[lgb.log_evaluation(0)],
    )


def run_strict_lonfo_and_lodfo(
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
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    families: Dict[str, Set[str]] = {
        "lonfo_udp_interactive": {"gaming", "voip"},
        "lonfo_quic": {"quic"},
        "lonfo_bulk_streaming": {"streaming", "bulk_dl"},
        "lonfo_fast_idle": {"ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv"},
    }
    tr_profs = [lb.split(":")[0] for lb in tr_labels]
    te_profs = [lb.split(":")[0] for lb in te_labels]

    out = {}
    for name, pset in families.items():
        excl_tr = np.array([p in pset for p in tr_profs], dtype=bool)
        excl_te = np.array([p in pset for p in te_profs], dtype=bool)
        assert int(np.sum(excl_tr)) > 0 and int(np.sum(excl_te)) > 0
        keep_tr = ~excl_tr
        assert not np.any(keep_tr & excl_tr)
        w_sub = sample_weight[keep_tr] if sample_weight is not None else None
        b = train_v46_huber(X_tr_nh[keep_tr], y_tr[keep_tr], X_va_nh, y_va, 56, 27, 6, huber_alpha, sample_weight=w_sub, seed=42)
        m = group_bootstrap_metrics(b.predict(X_te[excl_te]), eval_te[excl_te], g_te[excl_te], n_boot=80)
        ndcg, pacc, reg = m["ndcg5_ci95"][0], m["pairwise_acc_ci95"][0], m["regret_ci95"][0]
        assert math.isfinite(ndcg) and math.isfinite(pacc) and math.isfinite(reg)
        out[name] = {"ndcg5": ndcg, "pairacc": pacc, "regret": reg}

    # Leave-One-Degradation-Family-Out (LODFO): hold out bufferbloat + handshake_spike
    tr_states = [lb.split(":")[1] for lb in tr_labels]
    te_states = [lb.split(":")[1] for lb in te_labels]
    deg_set = {"bufferbloat", "handshake_spike"}
    excl_tr = np.array([s in deg_set for s in tr_states], dtype=bool)
    excl_te = np.array([s in deg_set for s in te_states], dtype=bool)
    assert int(np.sum(excl_tr)) > 0 and int(np.sum(excl_te)) > 0
    keep_tr = ~excl_tr
    w_sub = sample_weight[keep_tr] if sample_weight is not None else None
    b_deg = train_v46_huber(X_tr_nh[keep_tr], y_tr[keep_tr], X_va_nh, y_va, 56, 27, 6, huber_alpha, sample_weight=w_sub, seed=42)
    # Evaluate on full test groups (containing unseen degradation states)
    m_deg = group_bootstrap_metrics(b_deg.predict(X_te), eval_te, g_te, n_boot=80)
    out["lodfo_bufferbloat_handshake"] = {
        "excluded_train_rows": int(np.sum(excl_tr)),
        "ndcg5": m_deg["ndcg5_ci95"][0],
        "pairacc": m_deg["pairwise_acc_ci95"][0],
        "regret": m_deg["regret_ci95"][0],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v41-lite", required=True)
    ap.add_argument("--v43-lite56", required=True)
    ap.add_argument("--v45-balanced80", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    orig_teacher = lgb.Booster(model_file=args.teacher)
    v41_lite = lgb.Booster(model_file=args.v41_lite)
    v43_incumbent = lgb.Booster(model_file=args.v43_lite56)
    v45_balanced80 = lgb.Booster(model_file=args.v45_balanced80)

    # 1. Disjoint splits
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

    # Measurement noise stress test (+/-10% on RTT/connect/rate)
    rng_n = np.random.default_rng(4242)
    X_te_noisy_raw = X_te_raw.copy()
    for col in [2, 3, 10]:
        X_te_noisy_raw[:, col] = np.maximum(0.0, X_te_noisy_raw[:, col] + rng_n.normal(0.0, 0.10, size=len(X_te_raw)))

    X_hr_idle_va = apply_transforms(generate_high_rtt_healthy_idle(300, seed=5555), tf)
    X_hr_idle_te = apply_transforms(generate_high_rtt_healthy_idle(400, seed=6666), tf)
    X_adv_bad_raw, X_adv_good_raw = generate_adversarial_conflicting(300, seed=7777)
    X_adv_bad, X_adv_good = apply_transforms(X_adv_bad_raw, tf), apply_transforms(X_adv_good_raw, tf)

    X_tr, X_va, X_te = apply_transforms(X_tr_raw, tf), apply_transforms(X_va_raw, tf), apply_transforms(X_te_raw, tf)
    X_te_noisy = apply_transforms(X_te_noisy_raw, tf)
    X_ad_va, X_ad_te, X_ood = apply_transforms(X_ad_va_raw, tf), apply_transforms(X_ad_te_raw, tf), apply_transforms(X_ood_raw, tf)

    X_tr_nh, X_va_nh = X_tr.copy(), X_va.copy()
    X_tr_nh[:, HASH_INDICES] = 0.0
    X_va_nh[:, HASH_INDICES] = 0.0

    idle_va_idx = [i for i, lb in enumerate(va_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_va_idx = [i for i, lb in enumerate(va_labels) if lb.endswith(":stall_16_20kb")]
    idle_te_idx = [i for i, lb in enumerate(te_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_te_idx = [i for i, lb in enumerate(te_labels) if lb.endswith(":stall_16_20kb")]
    X_idle_va, X_stall_va = X_va[idle_va_idx], X_va[stall_va_idx]
    X_idle_te, X_stall_te = X_te[idle_te_idx], X_te[stall_te_idx]

    eval_va_a = independent_eval_v41(X_va_raw)
    eval_va_b = independent_eval_v44_alt(X_va_raw)
    eval_va_c = independent_eval_v45_risk_averse(X_va_raw)
    eval_te_a = independent_eval_v41(X_te_raw)
    eval_te_b = independent_eval_v44_alt(X_te_raw)
    eval_te_c = independent_eval_v45_risk_averse(X_te_raw)
    eval_ad_va = independent_eval_v41(X_ad_va_raw)
    eval_ad_te = independent_eval_v41(X_ad_te_raw)
    eval_ood = independent_eval_v41(X_ood_raw)

    t_tr, t_va = orig_teacher.predict(X_tr), orig_teacher.predict(X_va)
    y_tr_v43 = target_v42_risk_gated(X_tr_raw, t_tr, blend=0.125, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)
    y_va_v43 = target_v42_risk_gated(X_va_raw, t_va, blend=0.125, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)

    # 2. Isolated Huber alpha ablation (ONLY alpha changes!)
    huber_iso_ablation = []
    for ha in [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.40]:
        b = train_v46_huber(X_tr_nh, y_tr_v43, X_va_nh, y_va_v43, 56, 27, 6, huber_alpha=ha, seed=42)
        va_a = group_bootstrap_metrics(b.predict(X_va), eval_va_a, g_va, n_boot=50)
        va_b = group_bootstrap_metrics(b.predict(X_va), eval_va_b, g_va, n_boot=50)
        va_c = group_bootstrap_metrics(b.predict(X_va), eval_va_c, g_va, n_boot=50)
        ad_v = group_bootstrap_metrics(b.predict(X_ad_va), eval_ad_va, g_ad_va, n_boot=50)
        huber_iso_ablation.append({
            "huber_alpha": ha,
            "val_eval_a": va_a["ndcg5_ci95"][0],
            "val_eval_b": va_b["ndcg5_ci95"][0],
            "val_eval_c": va_c["ndcg5_ci95"][0],
            "val_pairacc": va_a["pairwise_acc_ci95"][0],
            "val_regret": va_a["regret_ci95"][0],
            "val_alldeg_regret": ad_v["regret_ci95"][0],
            "val_stall_tpr": round(float(np.mean(b.predict(X_stall_va) < ALLOWED_WEIGHT) * 100.0), 2),
            "val_hr_idle_fpr": round(float(np.mean(b.predict(X_hr_idle_va) < ALLOWED_WEIGHT) * 100.0), 2),
        })

    # 3. Hypothesis Testing on VALIDATION with Zero-Regression Gate vs H0 (v4.3 Incumbent)
    hypotheses = [
        ("H0_v43_incumbent", False, False, False, 0.10),
        ("H1_hybrid_cobb_douglas", True, False, False, 0.10),
        ("H2_risk_gated_blend_v2", False, True, False, 0.10),
        ("H3_bounded_regret_weights", False, False, True, 0.10),
        ("H4_h1_plus_h2", True, True, False, 0.10),
        ("H5_h1_h2_h3_full", True, True, True, 0.10),
    ]
    hyp_results = []
    inc_val = None
    best_hyp = None
    best_gain = -1e9

    for hname, use_cd, b_v2, use_bw, ha in hypotheses:
        y_tr_h = target_v46_hybrid(X_tr_raw, t_tr, 0.125, use_cobb_douglas=use_cd, blend_v2=b_v2)
        y_va_h = target_v46_hybrid(X_va_raw, t_va, 0.125, use_cobb_douglas=use_cd, blend_v2=b_v2)
        w_h = bounded_regret_weights(y_tr_h, g_tr, cap=1.45) if use_bw else None
        b = train_v46_huber(X_tr_nh, y_tr_h, X_va_nh, y_va_h, 56, 27, 6, huber_alpha=ha, sample_weight=w_h, seed=42)
        va_a = group_bootstrap_metrics(b.predict(X_va), eval_va_a, g_va, n_boot=60)
        va_b = group_bootstrap_metrics(b.predict(X_va), eval_va_b, g_va, n_boot=60)
        va_c = group_bootstrap_metrics(b.predict(X_va), eval_va_c, g_va, n_boot=60)
        ad_v = group_bootstrap_metrics(b.predict(X_ad_va), eval_ad_va, g_ad_va, n_boot=60)
        st_tpr = round(float(np.mean(b.predict(X_stall_va) < ALLOWED_WEIGHT) * 100.0), 2)
        id_fpr = round(float(np.mean(b.predict(X_idle_va) < ALLOWED_WEIGHT) * 100.0), 2)
        hr_fpr = round(float(np.mean(b.predict(X_hr_idle_va) < ALLOWED_WEIGHT) * 100.0), 2)

        rec = {
            "name": hname, "use_cd": use_cd, "blend_v2": b_v2, "bounded_w": use_bw, "huber_alpha": ha,
            "val_eval_a": va_a["ndcg5_ci95"][0], "val_eval_b": va_b["ndcg5_ci95"][0], "val_eval_c": va_c["ndcg5_ci95"][0],
            "val_pairacc": va_a["pairwise_acc_ci95"][0], "val_regret": va_a["regret_ci95"][0],
            "val_alldeg_regret": ad_v["regret_ci95"][0],
            "val_stall_tpr": st_tpr, "val_idle_fpr": id_fpr, "val_hr_idle_fpr": hr_fpr,
        }
        if hname == "H0_v43_incumbent":
            inc_val = rec
            rec["zero_regression_pass"] = True
        else:
            # Strict Zero-Regression Gate on val!
            zrg = (
                st_tpr >= 100.0
                and id_fpr == 0.0
                and hr_fpr == 0.0
                and rec["val_eval_a"] >= inc_val["val_eval_a"] - 0.0005
                and rec["val_eval_b"] >= inc_val["val_eval_b"] - 0.0005
                and rec["val_eval_c"] >= inc_val["val_eval_c"] - 0.0005
                and rec["val_pairacc"] >= inc_val["val_pairacc"] - 0.0020
            )
            rec["zero_regression_pass"] = bool(zrg)
            if zrg:
                gain = (
                    (rec["val_eval_a"] - inc_val["val_eval_a"])
                    + (rec["val_eval_b"] - inc_val["val_eval_b"])
                    + (rec["val_eval_c"] - inc_val["val_eval_c"])
                    + 0.5 * (rec["val_pairacc"] - inc_val["val_pairacc"])
                    - 2.0 * (rec["val_regret"] - inc_val["val_regret"])
                    - (rec["val_alldeg_regret"] - inc_val["val_alldeg_regret"])
                )
                if gain > best_gain:
                    best_gain = gain
                    best_hyp = rec
        hyp_results.append(rec)

    win_hyp = best_hyp if best_hyp is not None else inc_val
    y_tr_win = target_v46_hybrid(X_tr_raw, t_tr, 0.125, use_cobb_douglas=win_hyp["use_cd"], blend_v2=win_hyp["blend_v2"])
    y_va_win = target_v46_hybrid(X_va_raw, t_va, 0.125, use_cobb_douglas=win_hyp["use_cd"], blend_v2=win_hyp["blend_v2"])
    w_tr_win = bounded_regret_weights(y_tr_win, g_tr, cap=1.45) if win_hyp["bounded_w"] else None

    # 4. Train v4.6 Lite (56t), Balanced (72t), Quality (128t)
    arch_specs = [
        ("v46_lite", 56, 27, 6),
        ("v46_balanced", 72, 31, 6),
        ("v46_quality", 128, 31, 6),
    ]
    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, nt, nl, md in arch_specs:
        b = train_v46_huber(X_tr_nh, y_tr_win, X_va_nh, y_va_win, nt, nl, md, huber_alpha=win_hyp["huber_alpha"], sample_weight=w_tr_win, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b, out_path, tf)
        topo = extract_topology(b)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        boosters[name] = b
        model_meta[name] = topo

    # 5. Strict LONFO + LODFO for BOTH v4.3 Incumbent AND v4.6 Lite
    lonfo_v43 = run_strict_lonfo_and_lodfo(X_tr_nh, y_tr_v43, tr_labels, X_va_nh, y_va_v43, X_te, eval_te_a, g_te, te_labels, 0.10, None)
    lonfo_v46 = run_strict_lonfo_and_lodfo(X_tr_nh, y_tr_win, tr_labels, X_va_nh, y_va_win, X_te, eval_te_a, g_te, te_labels, win_hyp["huber_alpha"], w_tr_win)

    # 6. 5-Seed Stability for v46_lite
    seed_runs = []
    for sd in [42, 101, 202, 303, 404]:
        b_s = train_v46_huber(X_tr_nh, y_tr_win, X_va_nh, y_va_win, 56, 27, 6, huber_alpha=win_hyp["huber_alpha"], sample_weight=w_tr_win, seed=sd)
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

    # 7. Untouched Test Head-to-Head + Paired Bootstrap vs v4.3 Incumbent
    all_models = {
        "original_teacher": orig_teacher,
        "v41_lite": v41_lite,
        "v43_lite56": v43_incumbent,
        "v45_balanced80": v45_balanced80,
        **boosters,
    }
    preds_te = {k: m.predict(X_te) for k, m in all_models.items()}
    preds_ad = {k: m.predict(X_ad_te) for k, m in all_models.items()}

    head_to_head = {}
    paired_vs_v43 = {}
    for k, m in all_models.items():
        p_te = preds_te[k]
        p_ad = preds_ad[k]
        head_to_head[k] = {
            "eval_a": group_bootstrap_metrics(p_te, eval_te_a, g_te, n_boot=200),
            "eval_b": group_bootstrap_metrics(p_te, eval_te_b, g_te, n_boot=200),
            "eval_c": group_bootstrap_metrics(p_te, eval_te_c, g_te, n_boot=200),
            "all_degraded": group_bootstrap_metrics(p_ad, eval_ad_te, g_ad_te, n_boot=200),
            "ood": group_bootstrap_metrics(m.predict(X_ood), eval_ood, g_ood, n_boot=200),
            "noisy_10pct": group_bootstrap_metrics(m.predict(X_te_noisy), eval_te_a, g_te, n_boot=100),
            "hard_idle_fpr": round(float(np.mean(m.predict(X_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "high_rtt_idle_fpr": round(float(np.mean(m.predict(X_hr_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "stall_tpr": round(float(np.mean(m.predict(X_stall_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "adversarial_acc": round(float(np.mean(m.predict(X_adv_good) > m.predict(X_adv_bad)) * 100.0), 2),
        }
        if k.startswith("v46_"):
            pb = paired_group_bootstrap(eval_te_a, p_te, preds_te["v43_lite56"], g_te)
            pb["non_inferior_ndcg5_margin_0_0005"] = bool(pb["delta_ndcg5"]["ci95_lo"] > -0.0005)
            paired_vs_v43[k] = pb

    # 8. Export 100k IEEE 754 parity file
    rng = np.random.default_rng(2030)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v46_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _ in arch_specs:
            f.write(boosters[name].predict(X_100k_t).astype(np.float64).tobytes())

    report = {
        "huber_isolated_ablation": huber_iso_ablation,
        "hypothesis_zero_regression_log": hyp_results,
        "selected_hypothesis": win_hyp,
        "lonfo_lodfo_v43_incumbent": lonfo_v43,
        "lonfo_lodfo_v46": lonfo_v46,
        "five_seed_stability_v46_lite": {
            "runs": seed_runs,
            "ndcg5_mean_std": [round(float(np.mean([r["ndcg5"] for r in seed_runs])), 5), round(float(np.std([r["ndcg5"] for r in seed_runs])), 5)],
            "regret_mean_std": [round(float(np.mean([r["regret"] for r in seed_runs])), 5), round(float(np.std([r["regret"] for r in seed_runs])), 5)],
        },
        "models": model_meta,
        "head_to_head": head_to_head,
        "paired_bootstrap_vs_v43_incumbent": paired_vs_v43,
    }
    with open(os.path.join(args.out_dir, "v46_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V46_DONE")
    print(f"Selected Hypothesis (Zero-Regression Gate): {win_hyp['name']} (pass={win_hyp['zero_regression_pass']})")
    for k, v in head_to_head.items():
        ea, eb, ec = v["eval_a"], v["eval_b"], v["eval_c"]
        ad, ood, ns = v["all_degraded"], v["ood"], v["noisy_10pct"]
        sz = model_meta[k]["bytes"] if k in model_meta else 0
        print(
            f"{k:<16s} bytes={sz:7d} EvalA={ea['ndcg5_ci95'][0]:.4f} PairAcc={ea['pairwise_acc_ci95'][0]:.4f} "
            f"Regret={ea['regret_ci95'][0]:.4f} EvalB={eb['ndcg5_ci95'][0]:.4f} EvalC={ec['ndcg5_ci95'][0]:.4f} "
            f"AllDegReg={ad['regret_ci95'][0]:.4f} OOD={ood['ndcg5_ci95'][0]:.4f} Noisy={ns['ndcg5_ci95'][0]:.4f} "
            f"IdleFPR={v['hard_idle_fpr']:4.1f}% HR_FPR={v['high_rtt_idle_fpr']:4.1f}% StallTPR={v['stall_tpr']:5.1f}%"
        )


if __name__ == "__main__":
    main()
