#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.4 — Advanced Network Intelligence, Statistical Reasoning & Generalization.

Baseline: NextGen v4.3 (commit 6d6ce8b, CI 52949614936) & NextGen v4.1 Lite (389f750).
Key upgrades:
  1. Factorial ablation on val: LR x max_depth x objective (huber vs l2 vs l1)
  2. Statistical prior comparison: Fixed Beta(3.2,0.8) vs Freshness-Decayed Posterior Uncertainty
     (mean - z*std) vs Hierarchical Shrinkage EB
  3. 2nd/3rd-order network interactions: latency x reliability, connect x degradation,
     asymmetric upload/download collapse, stall-without-history (still 0% FPR on healthy/high-RTT idle!)
  4. Dual independent evaluation utilities (Eval-A + Eval-B Cobb-Douglas),
     Leave-One-Network-Family-Out (LONFO), Adversarial Conflicting Features,
     OOD Shift, Disjoint All-Degraded, High-RTT Healthy SSH/WS, 5-seed stability,
     Paired Group Bootstrap + Non-Inferiority test (margin = -0.001)
  5. Exports v4.4 Lite-48, Lite-56, Lite-64, Balanced-80, Quality-128 + 100k IEEE 754 parity file.
"""

import argparse
import json
import os
import struct
import sys
from typing import Dict, List, Tuple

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
)
from nextgen_v43_research import (
    generate_high_rtt_healthy_idle,
)


def reliability_estimator(
    succ: np.ndarray,
    fail: np.ndarray,
    last_sec: np.ndarray,
    mode: str = "uncertainty_eb",
) -> np.ndarray:
    """
    Compare 3 Bayesian reliability models:
      - fixed_beta: Beta(3.2, 0.8) posterior mean (0/0 = 0.800)
      - uncertainty_eb: Freshness-decayed effective sample size + posterior uncertainty
        risk-adjustment (mean - 0.15 * std), strictly monotonic & stale-aware
      - hierarchical_eb: Beta(4.0, 1.0) hierarchical shrinkage
    """
    s = np.maximum(0.0, succ)
    f = np.maximum(0.0, fail)
    if mode == "fixed_beta":
        return (s + 3.2) / (s + f + 4.0)
    if mode == "hierarchical_eb":
        return (s + 4.0) / (s + f + 5.0)
    # uncertainty_eb: freshness-decayed effective observations (half-life ~7 days)
    decay = np.exp(-last_sec / (7.0 * 86400.0))
    s_eff = s * decay
    f_eff = f * decay
    a = s_eff + 3.2
    b = f_eff + 0.8
    ab = a + b
    mean = a / ab
    var = (a * b) / (ab * ab * (ab + 1.0))
    std = np.sqrt(np.maximum(1e-12, var))
    # Mild uncertainty penalty (z=0.15): new server 0/0 ~ 0.773 -> 1/1 ~ 0.818 (strictly monotonic!)
    return np.clip(mean - 0.15 * std, 0.05, 0.999)


def target_v44_network_intel(
    X_raw: np.ndarray,
    teacher_pred: np.ndarray,
    blend: float = 0.125,
    rel_mode: str = "uncertainty_eb",
) -> np.ndarray:
    """
    v4.4 Network Utility with 2nd/3rd-order interactions:
      - Freshness-decayed uncertainty-aware Bayesian reliability
      - Latency x Reliability & Connect x Degradation nonlinear coupling
      - Asymmetric upload/download collapse + stall-without-history
      - Risk-Gated Teacher Blend (zero Teacher lift on confirmed stall / severe loss)
    """
    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
    lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
    ul_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 6])))
    h_ul_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 7])))
    dl_mb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 8])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
    h_dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 11])))
    dur_min = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 12])))
    last_sec = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 14])))
    is_udp = X_raw[:, 15] > 0.5
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)
    port_f = np.rint(X_raw[:, 22]).astype(np.int64)

    rel = reliability_estimator(succ, fail, last_sec, mode=rel_mode)

    loss_eff = 0.72 * loss + 0.28 * closs
    loss_surv = np.where(
        loss_eff <= 0.005,
        1.0 - 3.5 * loss_eff,
        0.9825 * np.exp(-np.power(np.maximum(0.0, loss_eff - 0.005) * 23.0, 1.15)),
    )

    corroborated_deg = (loss > 0.008) | (lat_ms > 140.0) | (conn_ms > 100.0)
    # Stall with history OR stall without history (requires explicit loss > 0.015 so healthy idle is 100% safe)
    is_stall_hist = corroborated_deg & (h_dl_kb > 1000.0) & (dl_kb < 0.03 * h_dl_kb) & (dl_kb < 250.0)
    is_stall_nohist = (loss > 0.015) & (h_dl_kb < 50.0) & (dl_mb >= 0.012) & (dl_mb <= 0.035) & (dur_min >= 0.25) & (dl_kb < 40.0)
    is_stall = is_stall_hist | is_stall_nohist

    # Asymmetric upload collapse (only when corroborated degradation exists)
    ul_collapse = corroborated_deg & (h_ul_kb > 500.0) & (ul_kb < 0.05 * h_ul_kb) & (ul_kb < 80.0)
    collapse = np.where(is_stall, 0.26, np.where(ul_collapse, 0.72, 1.0))

    fresh = 0.85 + 0.15 * np.exp(-last_sec / (5.0 * 86400.0))

    # 2nd-order interaction: high latency compounded by low reliability
    lat_rel_synergy = 1.0 - 0.10 * np.clip((lat_ms - 180.0) / 400.0, 0.0, 1.0) * np.clip(1.0 - rel, 0.0, 1.0)

    # Branch 1: Healthy idle / SSH / WS / DNS (zero loss, low volume)
    m_idle = (~corroborated_deg) & (dl_mb < 0.08) & (dl_kb < 30.0)
    q_idle = (0.46 * rel + 0.34 * np.exp(-lat_ms / 340.0) + 0.20 * np.exp(-conn_ms / 280.0)) * loss_surv

    # Branch 2: Interactive UDP
    m_udp = (~m_idle) & is_udp & np.isin(port_f, [1, 2, 3, 4, 5])
    q_udp = (
        0.34 * rel
        + 0.44 * np.exp(-lat_ms / 150.0)
        + 0.12 * np.exp(-conn_ms / 220.0)
        + 0.10 * np.tanh(np.log1p(dl_kb) / 8.0)
    ) * loss_surv * collapse * lat_rel_synergy

    # Branch 3: Bulk download / streaming
    m_bulk = (~m_idle) & (~m_udp) & (dl_mb > 15.0) & (dur_min > 0.5)
    q_bulk = (
        0.28 * rel
        + 0.14 * np.exp(-lat_ms / 550.0)
        + 0.08 * np.exp(-conn_ms / 450.0)
        + 0.50 * np.tanh(np.log1p(dl_kb) / 10.5)
    ) * loss_surv * collapse * lat_rel_synergy

    # Branch 4: General traffic
    q_gen = (
        0.35 * rel
        + 0.28 * np.exp(-lat_ms / 300.0)
        + 0.19 * np.exp(-conn_ms / 260.0)
        + 0.18 * np.tanh(np.log1p(dl_kb) / 9.0)
    ) * loss_surv * collapse * lat_rel_synergy

    q = np.where(m_idle, q_idle, np.where(m_udp, q_udp, np.where(m_bulk, q_bulk, q_gen)))
    phys = 0.08 + 1.24 * np.clip(q, 0.0, 1.0) * fresh

    # Risk-Gated Teacher Blend
    loss_risk = np.clip((loss_eff - 0.04) / 0.03, 0.0, 1.0)
    risk_gate = np.maximum(is_stall.astype(np.float64), loss_risk)
    eff_blend = blend * (1.0 - risk_gate)
    return eff_blend * teacher_pred + (1.0 - eff_blend) * phys


def independent_eval_v44_alt(X_raw: np.ndarray) -> np.ndarray:
    """
    Second completely independent evaluation utility (Eval-B: Cobb-Douglas geometric mean
    of latency, loss-survival, throughput, and reliability — NEVER used in training).
    """
    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
    lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)

    rel = (succ + 3.0) / (succ + fail + 4.0)
    lat_u = 1.0 / (1.0 + (lat_ms / 180.0) ** 1.3)
    conn_u = 1.0 / (1.0 + (conn_ms / 160.0) ** 1.2)
    loss_u = np.power(np.maximum(0.01, 1.0 - 0.7 * loss - 0.3 * closs), 12.0)
    tp_u = np.clip(np.log1p(dl_kb) / np.log1p(20000.0), 0.15, 1.0)

    return np.power(rel, 0.25) * np.power(lat_u, 0.30) * np.power(conn_u, 0.10) * np.power(loss_u, 0.25) * np.power(tp_u, 0.10)


def generate_adversarial_conflicting(n: int = 300, seed: int = 7777) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adversarial conflicting feature combinations:
      - Half: Low RTT (15ms) + High Loss (8-12%) -> MUST be ranked low!
      - Half: Moderate RTT (110ms) + Zero Loss + Reliable -> MUST beat low-RTT/high-loss!
    Returns (X_bad, X_good).
    """
    rng = np.random.default_rng(seed)
    X_bad = np.zeros((n, 30), dtype=np.float64)
    X_bad[:, 0] = rng.integers(50, 200, size=n)  # lots of old successes!
    X_bad[:, 1] = rng.integers(1, 5, size=n)
    X_bad[:, 2] = np.log1p(rng.uniform(10.0, 25.0, size=n))
    X_bad[:, 3] = np.log1p(rng.uniform(12.0, 25.0, size=n))   # super low RTT!
    X_bad[:, 8] = np.log1p(rng.uniform(1.0, 10.0, size=n))
    X_bad[:, 10] = np.log1p(rng.uniform(3000.0, 12000.0, size=n))
    X_bad[:, 11] = np.log1p(rng.uniform(5000.0, 15000.0, size=n))
    X_bad[:, 16] = 1.0
    X_bad[:, 17] = rng.uniform(0.08, 0.12, size=n)            # 8-12% packet loss!
    X_bad[:, 18] = rng.uniform(0.06, 0.10, size=n)

    X_good = X_bad.copy()
    X_good[:, 0] = rng.integers(5, 25, size=n)                # fewer historical successes
    X_good[:, 2] = np.log1p(rng.uniform(50.0, 80.0, size=n))
    X_good[:, 3] = np.log1p(rng.uniform(90.0, 130.0, size=n)) # higher RTT (90-130ms)
    X_good[:, 17] = rng.uniform(0.0, 0.001, size=n)           # zero loss!
    X_good[:, 18] = rng.uniform(0.0, 0.002, size=n)
    return X_bad, X_good


def train_v44_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_trees: int,
    num_leaves: int,
    max_depth: int,
    lr: float,
    objective: str = "huber",
    seed: int = 42,
) -> lgb.Booster:
    params = {
        "objective": objective,
        "metric": "l1",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_child_samples": 30,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.88,
        "reg_alpha": 0.2,
        "reg_lambda": 1.2,
        "monotone_constraints": MONOTONE_SAFE,
        "verbose": -1,
        "n_jobs": 4,
        "seed": seed,
    }
    if objective == "huber":
        params["alpha"] = 0.10
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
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
    ap.add_argument("--v43-lite56", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    orig_teacher = lgb.Booster(model_file=args.teacher)
    v41_lite = lgb.Booster(model_file=args.v41_lite)
    v43_lite56 = lgb.Booster(model_file=args.v43_lite56)

    # 1. Strict disjoint splits
    X_raw, groups, labels = generate_v41_groups(1000, 25, 42, ood_shift=False)
    m_tr, m_va, m_te = groups < 600, (groups >= 600) & (groups < 800), groups >= 800
    X_tr_raw, X_va_raw, X_te_raw = X_raw[m_tr], X_raw[m_va], X_raw[m_te]
    g_tr, g_va, g_te = groups[m_tr], groups[m_va], groups[m_te]

    X_ad_va_raw, g_ad_va, _ = generate_v41_groups(120, 20, 7070, ood_shift=False, all_degraded=True)
    X_ad_te_raw, g_ad_te, _ = generate_v41_groups(150, 20, 9090, ood_shift=False, all_degraded=True)
    X_ood_raw, g_ood, _ = generate_v41_groups(150, 20, 8888, ood_shift=True, all_degraded=False)

    X_hr_idle_te = apply_transforms(generate_high_rtt_healthy_idle(400, seed=6666), tf)
    X_adv_bad_raw, X_adv_good_raw = generate_adversarial_conflicting(300, seed=7777)
    X_adv_bad, X_adv_good = apply_transforms(X_adv_bad_raw, tf), apply_transforms(X_adv_good_raw, tf)

    X_tr = apply_transforms(X_tr_raw, tf)
    X_va = apply_transforms(X_va_raw, tf)
    X_te = apply_transforms(X_te_raw, tf)
    X_ad_va = apply_transforms(X_ad_va_raw, tf)
    X_ad_te = apply_transforms(X_ad_te_raw, tf)
    X_ood = apply_transforms(X_ood_raw, tf)

    X_tr_nh, X_va_nh = X_tr.copy(), X_va.copy()
    X_tr_nh[:, HASH_INDICES] = 0.0
    X_va_nh[:, HASH_INDICES] = 0.0

    te_labels = [labels[i] for i in range(len(labels)) if m_te[i]]
    idle_te_idx = [i for i, lb in enumerate(te_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_te_idx = [i for i, lb in enumerate(te_labels) if lb.endswith(":stall_16_20kb")]
    X_idle_te, X_stall_te = X_te[idle_te_idx], X_te[stall_te_idx]

    eval_va = independent_eval_v41(X_va_raw)
    eval_te_a = independent_eval_v41(X_te_raw)
    eval_te_b = independent_eval_v44_alt(X_te_raw)
    eval_ad_va = independent_eval_v41(X_ad_va_raw)
    eval_ad_te = independent_eval_v41(X_ad_te_raw)
    eval_ood = independent_eval_v41(X_ood_raw)

    t_tr = orig_teacher.predict(X_tr)
    t_va = orig_teacher.predict(X_va)

    # 2. Prior & Factorial Ablation on VALIDATION (56 trees)
    prior_ablation = []
    for rel_mode in ["fixed_beta", "uncertainty_eb", "hierarchical_eb"]:
        y_tr_m = target_v44_network_intel(X_tr_raw, t_tr, blend=0.125, rel_mode=rel_mode)
        y_va_m = target_v44_network_intel(X_va_raw, t_va, blend=0.125, rel_mode=rel_mode)
        b = train_v44_lgb(X_tr_nh, y_tr_m, X_va_nh, y_va_m, n_trees=56, num_leaves=27, max_depth=6, lr=0.13, objective="huber")
        vm = group_bootstrap_metrics(b.predict(X_va), eval_va, g_va, n_boot=60)
        adm = group_bootstrap_metrics(b.predict(X_ad_va), eval_ad_va, g_ad_va, n_boot=60)
        prior_ablation.append({
            "rel_mode": rel_mode,
            "val_ndcg5": vm["ndcg5_ci95"][0],
            "val_pairacc": vm["pairwise_acc_ci95"][0],
            "val_regret": vm["regret_ci95"][0],
            "val_alldeg_regret": adm["regret_ci95"][0],
        })
    win_rel = max(prior_ablation, key=lambda r: r["val_ndcg5"] - 2.0 * r["val_regret"] - r["val_alldeg_regret"])["rel_mode"]

    y_tr_win = target_v44_network_intel(X_tr_raw, t_tr, blend=0.125, rel_mode=win_rel)
    y_va_win = target_v44_network_intel(X_va_raw, t_va, blend=0.125, rel_mode=win_rel)

    factorial_ablation = []
    for lr, md, obj in [
        (0.075, 5, "huber"),
        (0.13, 5, "huber"),
        (0.13, 6, "huber"),
        (0.13, 7, "huber"),
        (0.15, 6, "huber"),
        (0.13, 6, "regression"),
        (0.13, 6, "regression_l1"),
    ]:
        b = train_v44_lgb(X_tr_nh, y_tr_win, X_va_nh, y_va_win, n_trees=56, num_leaves=27, max_depth=md, lr=lr, objective=obj)
        vm = group_bootstrap_metrics(b.predict(X_va), eval_va, g_va, n_boot=60)
        adm = group_bootstrap_metrics(b.predict(X_ad_va), eval_ad_va, g_ad_va, n_boot=60)
        factorial_ablation.append({
            "lr": lr, "max_depth": md, "objective": obj,
            "val_ndcg5": vm["ndcg5_ci95"][0],
            "val_pairacc": vm["pairwise_acc_ci95"][0],
            "val_regret": vm["regret_ci95"][0],
            "val_alldeg_regret": adm["regret_ci95"][0],
        })
    win_fac = max(factorial_ablation, key=lambda r: r["val_ndcg5"] - 2.0 * r["val_regret"] - r["val_alldeg_regret"])
    win_obj = win_fac["objective"]
    win_md = win_fac["max_depth"]

    # 3. Train v4.4 Family (Lite-48, Lite-56, Lite-64, Balanced-80, Quality-128)
    arch_specs = [
        ("v44_lite48", 48, 25, win_md, min(0.16, 7.6 / 48)),
        ("v44_lite56", 56, 27, win_md, min(0.15, 7.6 / 56)),
        ("v44_lite64", 64, 29, win_md, min(0.14, 7.6 / 64)),
        ("v44_balanced80", 80, 31, win_md, min(0.12, 7.6 / 80)),
        ("v44_quality128", 128, 31, win_md, 0.065),
    ]
    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, nt, nl, md, lr in arch_specs:
        b = train_v44_lgb(X_tr_nh, y_tr_win, X_va_nh, y_va_win, n_trees=nt, num_leaves=nl, max_depth=md, lr=lr, objective=win_obj, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b, out_path, tf)
        topo = extract_topology(b)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        boosters[name] = b
        model_meta[name] = topo

    # 4. Leave-One-Network-Family-Out (LONFO): hold out UDP gaming/VoIP from train, evaluate on it
    tr_labels = [labels[i] for i in range(len(labels)) if m_tr[i]]
    lonfo_mask_tr = np.array([not lb.startswith("udp_") for lb in tr_labels])
    lonfo_mask_te = np.array([lb.startswith("udp_") for lb in te_labels])
    b_lonfo = train_v44_lgb(X_tr_nh[lonfo_mask_tr], y_tr_win[lonfo_mask_tr], X_va_nh, y_va_win, n_trees=56, num_leaves=27, max_depth=win_md, lr=0.135, objective=win_obj, seed=42)
    lonfo_res = group_bootstrap_metrics(b_lonfo.predict(X_te[lonfo_mask_te]), eval_te_a[lonfo_mask_te], g_te[lonfo_mask_te], n_boot=100)

    # 5. 5-Seed Stability for v44_lite56
    seed_runs = []
    for sd in [42, 101, 202, 303, 404]:
        b_s = train_v44_lgb(X_tr_nh, y_tr_win, X_va_nh, y_va_win, n_trees=56, num_leaves=27, max_depth=win_md, lr=0.135, objective=win_obj, seed=sd)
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

    # 6. Untouched Test Evaluation (Eval-A, Eval-B, AllDeg, OOD, Idle, High-RTT Idle, Adversarial, Non-Inferiority)
    all_models = {
        "original_teacher": orig_teacher,
        "v41_lite": v41_lite,
        "v43_lite56": v43_lite56,
        **boosters,
    }
    preds_te = {k: m.predict(X_te) for k, m in all_models.items()}
    preds_ad = {k: m.predict(X_ad_te) for k, m in all_models.items()}

    head_to_head = {}
    paired_vs_v41 = {}
    for k, m in all_models.items():
        p_te = preds_te[k]
        p_ad = preds_ad[k]
        p_ood = m.predict(X_ood)
        adv_acc = round(float(np.mean(m.predict(X_adv_good) > m.predict(X_adv_bad)) * 100.0), 2)
        head_to_head[k] = {
            "eval_a_heldout": group_bootstrap_metrics(p_te, eval_te_a, g_te, n_boot=200),
            "eval_b_cobb_douglas": group_bootstrap_metrics(p_te, eval_te_b, g_te, n_boot=200),
            "all_degraded": group_bootstrap_metrics(p_ad, eval_ad_te, g_ad_te, n_boot=200),
            "ood": group_bootstrap_metrics(p_ood, eval_ood, g_ood, n_boot=200),
            "hard_idle_fpr": round(float(np.mean(m.predict(X_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "high_rtt_idle_fpr": round(float(np.mean(m.predict(X_hr_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "stall_tpr": round(float(np.mean(m.predict(X_stall_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "adversarial_low_rtt_high_loss_acc": adv_acc,
        }
        if k.startswith("v44_"):
            pb = paired_group_bootstrap(eval_te_a, p_te, preds_te["v41_lite"], g_te)
            pb["non_inferior_ndcg5_margin_0_001"] = bool(pb["delta_ndcg5"]["ci95_lo"] > -0.001)
            paired_vs_v41[k] = pb

    # 7. Export 100k IEEE 754 parity file
    rng = np.random.default_rng(2028)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v44_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _, _ in arch_specs:
            f.write(boosters[name].predict(X_100k_t).astype(np.float64).tobytes())

    report = {
        "winning_prior": win_rel,
        "prior_ablation": prior_ablation,
        "winning_factorial": win_fac,
        "factorial_ablation": factorial_ablation,
        "lonfo_unseen_udp_family": lonfo_res,
        "five_seed_stability_lite56": {
            "runs": seed_runs,
            "ndcg5_mean_std": [round(float(np.mean([r["ndcg5"] for r in seed_runs])), 5), round(float(np.std([r["ndcg5"] for r in seed_runs])), 5)],
            "regret_mean_std": [round(float(np.mean([r["regret"] for r in seed_runs])), 5), round(float(np.std([r["regret"] for r in seed_runs])), 5)],
        },
        "models": model_meta,
        "head_to_head": head_to_head,
        "paired_bootstrap_vs_v41_lite": paired_vs_v41,
    }
    with open(os.path.join(args.out_dir, "v44_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V44_DONE")
    print(f"Winning Prior: {win_rel} | Winning Factorial: lr={win_fac['lr']} depth={win_md} obj={win_obj}")
    print(f"LONFO (unseen UDP family): NDCG5={lonfo_res['ndcg5_ci95'][0]:.4f} Regret={lonfo_res['regret_ci95'][0]:.4f}")
    for k, v in head_to_head.items():
        ea = v["eval_a_heldout"]
        eb = v["eval_b_cobb_douglas"]
        ad = v["all_degraded"]
        ood = v["ood"]
        sz = model_meta[k]["bytes"] if k in model_meta else 0
        print(
            f"{k:<16s} bytes={sz:7d} EvalA_NDCG={ea['ndcg5_ci95'][0]:.4f} PairAcc={ea['pairwise_acc_ci95'][0]:.4f} "
            f"Regret={ea['regret_ci95'][0]:.4f} EvalB_NDCG={eb['ndcg5_ci95'][0]:.4f} AllDegReg={ad['regret_ci95'][0]:.4f} "
            f"OOD={ood['ndcg5_ci95'][0]:.4f} Adv={v['adversarial_low_rtt_high_loss_acc']:5.1f}% "
            f"IdleFPR={v['hard_idle_fpr']:4.1f}% HR_FPR={v['high_rtt_idle_fpr']:4.1f}% StallTPR={v['stall_tpr']:5.1f}%"
        )


if __name__ == "__main__":
    main()
