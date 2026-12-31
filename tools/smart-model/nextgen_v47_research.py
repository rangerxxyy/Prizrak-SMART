#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.7 — Adaptive Contextual Mixture of Utilities,
Smooth UDP Generalization & Statistical Non-Inferiority Zero-Regression Gate.

Incumbent baseline: v4.3 Lite-56 / v4.6 Lite (huber alpha=0.10, adaptive LR, depth=6).
Key upgrades:
  1. Contextual Mixture of Utilities (derived strictly from existing 30 production features):
     - C1: Smooth Degradation-Gated Cobb-Douglas (activates geometric coupling ONLY on
           degraded/high-RTT/loss routes; preserves v4.3 on healthy routes!)
     - C2: Smooth UDP Interactive Generalization (removes brittle port_f in (1..5) switch
           so unseen UDP interactive families generalize under LONFO!)
     - C3: Bounded Residual Correction around v4.3 (clip(delta, -0.08, +0.08))
     - C4: Combined Contextual v4.7 (C1 + C2 + C3)
  2. Upgraded Zero-Regression Gate on val:
     - Hard Safety: Stall TPR == 100%, Idle FPR == 0%, High-RTT Idle FPR == 0%
     - Statistical Non-Inferiority (Paired Bootstrap on val): delta_EvalA CI_lo > -0.0010
     - Multi-objective gain across Eval-A, Eval-B, Eval-C, Regret, AllDeg Regret
  3. Full untouched test: Eval-A/B/C, 4-family LONFO + LODFO (v4.3 vs v4.7), OOD,
     ±10% Measurement Noise, High-RTT Idle, Adversarial, 5-seed stability, Paired Bootstrap.
  4. Exports Model-v47_lite.bin (56t), Model-v47_balanced.bin (72t), Model-v47_quality.bin (128t) + 100k parity.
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
from nextgen_v46_research import (
    run_strict_lonfo_and_lodfo,
    train_v46_huber,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def target_v47_contextual(
    X_raw: np.ndarray,
    teacher_pred: np.ndarray,
    use_contextual_cd: bool = False,
    use_smooth_udp: bool = False,
    bounded_residual: bool = False,
    blend: float = 0.125,
) -> np.ndarray:
    """
    Adaptive Contextual Mixture of Utilities derived strictly from the 30 production features:
      - Base: v4.3 Risk-Gated physics (Fixed Beta(3.2, 0.8))
      - C1 (use_contextual_cd): Smooth degradation gate g_deg activates Cobb-Douglas
        geometric coupling ONLY when loss > 1% or RTT > 160ms; healthy routes stay pure v4.3!
      - C2 (use_smooth_udp): Smooth UDP interactive gate (is_udp & low/med volume) instead of
        brittle port_f in (1..5), improving unseen UDP family generalization (LONFO).
      - C3 (bounded_residual): Clips contextual correction to [-0.07, +0.07] around v4.3
        so Stall/Idle boundaries can never drift.
    """
    y_v43 = target_v42_risk_gated(X_raw, teacher_pred, blend=blend, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)
    if not (use_contextual_cd or use_smooth_udp):
        return y_v43

    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    conn_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 2])))
    lat_ms = np.maximum(1.0, np.expm1(np.maximum(0.0, X_raw[:, 3])))
    dl_mb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 8])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))
    h_dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 11])))
    is_udp = X_raw[:, 15] > 0.5
    loss = np.clip(X_raw[:, 17], 0.0, 1.0)
    closs = np.clip(X_raw[:, 18], 0.0, 1.0)
    loss_eff = 0.72 * loss + 0.28 * closs

    rel = (succ + 3.2) / (succ + fail + 4.0)
    corroborated_deg = (loss > 0.008) | (lat_ms > 140.0) | (conn_ms > 100.0)
    is_stall = corroborated_deg & (h_dl_kb > 1000.0) & (dl_kb < 0.03 * h_dl_kb) & (dl_kb < 250.0)

    y_mod = y_v43.copy()

    if use_contextual_cd:
        # Smooth degradation gate: ~0 on healthy routes, -> 1 on degraded/high-RTT/loss routes
        g_deg = np.maximum(
            sigmoid((loss_eff - 0.015) / 0.008),
            sigmoid((lat_ms - 200.0) / 55.0) * sigmoid((loss_eff - 0.003) / 0.004),
        )
        lat_u = 1.0 / (1.0 + (lat_ms / 210.0) ** 1.35)
        conn_u = 1.0 / (1.0 + (conn_ms / 180.0) ** 1.25)
        loss_u = np.exp(-16.5 * loss_eff)
        tp_u = np.clip(np.log1p(dl_kb) / np.log1p(22000.0), 0.20, 1.0)
        y_cd = 0.08 + 1.24 * (
            np.power(rel, 0.28)
            * np.power(lat_u, 0.30)
            * np.power(conn_u, 0.12)
            * np.power(loss_u, 0.22)
            * np.power(tp_u, 0.08)
        )
        # Never lift stall above AllowedWeight = 0.40
        mix_w = np.where(is_stall, 0.0, 0.30 * g_deg)
        y_mod = (1.0 - mix_w) * y_mod + mix_w * y_cd

    if use_smooth_udp:
        # Smooth UDP interactive utility (independent of synthetic port_f labels!)
        g_udp_inter = np.where(is_udp, sigmoid((25.0 - dl_mb) / 6.0), 0.0)
        lat_f = np.exp(-lat_ms / 165.0)
        conn_f = np.exp(-conn_ms / 220.0)
        loss_surv = np.exp(-18.0 * loss_eff)
        y_udp = 0.08 + 1.24 * np.clip((0.36 * rel + 0.44 * lat_f + 0.12 * conn_f + 0.08 * np.tanh(np.log1p(dl_kb) / 8.0)) * loss_surv, 0.0, 1.0)
        mix_u = np.where(is_stall, 0.0, 0.22 * g_udp_inter)
        y_mod = (1.0 - mix_u) * y_mod + mix_u * y_udp

    if bounded_residual:
        delta = np.clip(y_mod - y_v43, -0.07, 0.07)
        y_mod = y_v43 + delta

    return np.clip(y_mod, 0.08, 1.45)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v43-lite56", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    orig_teacher = lgb.Booster(model_file=args.teacher)
    v43_incumbent = lgb.Booster(model_file=args.v43_lite56)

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

    # 2. Contextual Hypothesis Search on VALIDATION with Statistical Non-Inferiority Gate
    candidates = [
        ("C0_v43_incumbent", False, False, False),
        ("C1_contextual_cd", True, False, False),
        ("C2_smooth_udp", False, True, False),
        ("C3_contextual_cd_bounded", True, False, True),
        ("C4_c1_plus_c2_bounded", True, True, True),
    ]
    cand_log = []
    p_va_inc = None
    inc_rec = None
    best_cand = None
    best_gain = 0.0  # must strictly beat incumbent on composite gain!

    for cname, use_cd, use_udp, use_res in candidates:
        y_tr_c = target_v47_contextual(X_tr_raw, t_tr, use_cd, use_udp, use_res)
        y_va_c = target_v47_contextual(X_va_raw, t_va, use_cd, use_udp, use_res)
        b = train_v46_huber(X_tr_nh, y_tr_c, X_va_nh, y_va_c, 56, 27, 6, huber_alpha=0.10, seed=42)
        p_va = b.predict(X_va)
        p_ad = b.predict(X_ad_va)

        va_a = group_bootstrap_metrics(p_va, eval_va_a, g_va, n_boot=60)
        va_b = group_bootstrap_metrics(p_va, eval_va_b, g_va, n_boot=60)
        va_c = group_bootstrap_metrics(p_va, eval_va_c, g_va, n_boot=60)
        ad_v = group_bootstrap_metrics(p_ad, eval_ad_va, g_ad_va, n_boot=60)
        st_tpr = round(float(np.mean(b.predict(X_stall_va) < ALLOWED_WEIGHT) * 100.0), 2)
        id_fpr = round(float(np.mean(b.predict(X_idle_va) < ALLOWED_WEIGHT) * 100.0), 2)
        hr_fpr = round(float(np.mean(b.predict(X_hr_idle_va) < ALLOWED_WEIGHT) * 100.0), 2)

        rec = {
            "name": cname, "use_cd": use_cd, "use_udp": use_udp, "bounded_res": use_res,
            "val_eval_a": va_a["ndcg5_ci95"][0], "val_eval_b": va_b["ndcg5_ci95"][0], "val_eval_c": va_c["ndcg5_ci95"][0],
            "val_pairacc": va_a["pairwise_acc_ci95"][0], "val_regret": va_a["regret_ci95"][0],
            "val_alldeg_regret": ad_v["regret_ci95"][0],
            "val_stall_tpr": st_tpr, "val_idle_fpr": id_fpr, "val_hr_idle_fpr": hr_fpr,
        }
        if cname == "C0_v43_incumbent":
            p_va_inc = p_va
            inc_rec = rec
            rec["hard_safety_pass"] = True
            rec["non_inferior_eval_a"] = True
            rec["net_gain"] = 0.0
            rec["gate_pass"] = True
        else:
            pb_va = paired_group_bootstrap(eval_va_a, p_va, p_va_inc, g_va, n_boot=200)
            hard_ok = (st_tpr >= 100.0) and (id_fpr == 0.0) and (hr_fpr == 0.0)
            ni_ok = bool(pb_va["delta_ndcg5"]["ci95_lo"] > -0.0010 and pb_va["delta_pairwise_acc"]["ci95_lo"] > -0.0030)
            net_gain = round(
                (rec["val_eval_a"] - inc_rec["val_eval_a"])
                + (rec["val_eval_b"] - inc_rec["val_eval_b"])
                + (rec["val_eval_c"] - inc_rec["val_eval_c"])
                - 1.5 * (rec["val_regret"] - inc_rec["val_regret"])
                - 1.0 * (rec["val_alldeg_regret"] - inc_rec["val_alldeg_regret"]),
                5,
            )
            gate_ok = hard_ok and ni_ok and (net_gain > 0.0)
            rec["hard_safety_pass"] = hard_ok
            rec["non_inferior_eval_a"] = ni_ok
            rec["val_delta_eval_a_ci95"] = [pb_va["delta_ndcg5"]["ci95_lo"], pb_va["delta_ndcg5"]["ci95_hi"]]
            rec["net_gain"] = net_gain
            rec["gate_pass"] = gate_ok
            if gate_ok and net_gain > best_gain:
                best_gain = net_gain
                best_cand = rec
        cand_log.append(rec)

    win_c = best_cand if best_cand is not None else inc_rec
    y_tr_win = target_v47_contextual(X_tr_raw, t_tr, win_c["use_cd"], win_c["use_udp"], win_c["bounded_res"])
    y_va_win = target_v47_contextual(X_va_raw, t_va, win_c["use_cd"], win_c["use_udp"], win_c["bounded_res"])

    # 3. Train v4.7 Lite (56t), Balanced (72t), Quality (128t)
    arch_specs = [
        ("v47_lite", 56, 27, 6),
        ("v47_balanced", 72, 31, 6),
        ("v47_quality", 128, 31, 6),
    ]
    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, nt, nl, md in arch_specs:
        b = train_v46_huber(X_tr_nh, y_tr_win, X_va_nh, y_va_win, nt, nl, md, huber_alpha=0.10, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b, out_path, tf)
        topo = extract_topology(b)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        boosters[name] = b
        model_meta[name] = topo

    # 4. Strict 4-family LONFO + LODFO for v4.7 Lite
    lonfo_v47 = run_strict_lonfo_and_lodfo(X_tr_nh, y_tr_win, tr_labels, X_va_nh, y_va_win, X_te, eval_te_a, g_te, te_labels, 0.10, None)

    # 5. 5-Seed Stability for v47_lite
    seed_runs = []
    for sd in [42, 101, 202, 303, 404]:
        b_s = train_v46_huber(X_tr_nh, y_tr_win, X_va_nh, y_va_win, 56, 27, 6, huber_alpha=0.10, seed=sd)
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

    # 6. Untouched Test Head-to-Head + Paired Bootstrap vs v4.3 Incumbent
    all_models = {
        "original_teacher": orig_teacher,
        "v43_lite56": v43_incumbent,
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
        if k.startswith("v47_"):
            paired_vs_v43[k] = {
                "eval_a": paired_group_bootstrap(eval_te_a, p_te, preds_te["v43_lite56"], g_te),
                "eval_b": paired_group_bootstrap(eval_te_b, p_te, preds_te["v43_lite56"], g_te),
                "all_degraded": paired_group_bootstrap(eval_ad_te, p_ad, preds_ad["v43_lite56"], g_ad_te),
            }

    # 7. Export 100k IEEE 754 parity file
    rng = np.random.default_rng(2031)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v47_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _ in arch_specs:
            f.write(boosters[name].predict(X_100k_t).astype(np.float64).tobytes())

    report = {
        "contextual_candidate_log": cand_log,
        "selected_candidate": win_c,
        "lonfo_lodfo_v47": lonfo_v47,
        "five_seed_stability_v47_lite": {
            "runs": seed_runs,
            "ndcg5_mean_std": [round(float(np.mean([r["ndcg5"] for r in seed_runs])), 5), round(float(np.std([r["ndcg5"] for r in seed_runs])), 5)],
            "regret_mean_std": [round(float(np.mean([r["regret"] for r in seed_runs])), 5), round(float(np.std([r["regret"] for r in seed_runs])), 5)],
        },
        "models": model_meta,
        "head_to_head": head_to_head,
        "paired_bootstrap_vs_v43": paired_vs_v43,
    }
    with open(os.path.join(args.out_dir, "v47_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V47_DONE")
    print(f"Selected Contextual Candidate: {win_c['name']} (net_gain={win_c['net_gain']}, gate_pass={win_c['gate_pass']})")
    for fam, fr in lonfo_v47.items():
        print(f"{fam:<28s} NDCG5={fr['ndcg5']:.4f} PairAcc={fr['pairacc']:.4f} Regret={fr['regret']:.4f}")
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
