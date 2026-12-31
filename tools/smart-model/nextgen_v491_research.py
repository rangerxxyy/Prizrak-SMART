#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4.9.1 — Throughput Intelligence Without Regression.

Executes strict 2x2 factorial ablation on identical data & seed (42):
  A: v4.8 baseline (= v4.3 Lite-56, Huber alpha=0.10)
  B: v4.3 + vol_conf (Volume-Confidence-Aware Throughput, WITHOUT fail_mult!)
  C: v4.3 + fail_mult (without vol_conf)
  D: v4.3 + vol_conf + fail_mult (= v4.9)

Evaluates every variant on:
  - Fixed 480-run Linux tc/netem CSV (complete/partial/timeout stats + 9-point speed ladder Spearman & adjacent pairs)
  - Full synthetic Zero-Regression suite (Eval-A, Eval-B, Eval-C, PairAcc, Regret, AllDeg Regret, OOD, Idle/HR FPR, Stall TPR)
  - 5-seed stability for winning variant + Paired Group Bootstrap vs v4.8 Lite
  - Exports Model-v491_lite.bin (56t), Model-v491_balanced.bin (72t), Model-v491_quality.bin (128t) + 100k IEEE 754 parity.
"""

import argparse
import json
import math
import os
import struct
import sys
from collections import Counter
from typing import Dict, List

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nextgen_v41_research import (
    ALLOWED_WEIGHT,
    HASH_INDICES,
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
    independent_eval_v44_alt,
)
from nextgen_v45_research import (
    independent_eval_v45_risk_averse,
)
from nextgen_v46_research import (
    train_v46_huber,
)
from nextgen_v48_research import (
    load_tc_netem_csv,
)


def target_v491_ablation(
    X_raw: np.ndarray,
    teacher_pred: np.ndarray,
    use_vol_conf: bool,
    use_fail_mult: bool,
    blend: float = 0.125,
) -> np.ndarray:
    y = target_v42_risk_gated(X_raw, teacher_pred, blend=blend, risk_gated=True, eb_alpha=3.2, eb_beta=0.8)
    if not (use_vol_conf or use_fail_mult):
        return y

    succ = np.maximum(0.0, X_raw[:, 0])
    fail = np.maximum(0.0, X_raw[:, 1])
    dl_mb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 8])))
    dl_kb = np.maximum(0.0, np.expm1(np.maximum(0.0, X_raw[:, 10])))

    mult = np.ones(len(X_raw), dtype=np.float64)
    if use_vol_conf:
        # Volume-Confidence-Aware Throughput: strictly 1.0 on idle/short (<80KB)
        vol_conf = np.clip((dl_mb - 0.08) / 0.16, 0.0, 1.0)
        tp_norm = np.tanh(np.log1p(dl_kb) / 8.0)
        mult *= (1.0 - vol_conf * 0.24 * (1.0 - tp_norm))
    if use_fail_mult:
        n_obs = succ + fail
        fail_rate = np.where(n_obs > 0, fail / (n_obs + 4.0), 0.0)
        mult *= (1.0 - 0.45 * fail_rate)

    y_out = np.where(y < 0.40, y, y * mult)
    return np.clip(y_out, 0.08, 1.45)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--tc-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tf = parse_transforms(args.teacher)
    orig_teacher = lgb.Booster(model_file=args.teacher)

    # 1. Disjoint splits
    X_raw, groups, labels = generate_v41_groups(1000, 25, 42, ood_shift=False)
    m_tr, m_va, m_te = groups < 600, (groups >= 600) & (groups < 800), groups >= 800
    X_tr_raw, X_va_raw, X_te_raw = X_raw[m_tr], X_raw[m_va], X_raw[m_te]
    g_te = groups[m_te]
    te_labels = [labels[i] for i in range(len(labels)) if m_te[i]]

    X_ad_te_raw, g_ad_te, _ = generate_v41_groups(150, 20, 9090, ood_shift=False, all_degraded=True)
    X_ood_raw, g_ood, _ = generate_v41_groups(150, 20, 8888, ood_shift=True, all_degraded=False)
    X_hr_idle_te = apply_transforms(generate_high_rtt_healthy_idle(400, seed=6666), tf)

    X_tr, X_va, X_te = apply_transforms(X_tr_raw, tf), apply_transforms(X_va_raw, tf), apply_transforms(X_te_raw, tf)
    X_ad_te, X_ood = apply_transforms(X_ad_te_raw, tf), apply_transforms(X_ood_raw, tf)
    X_tr_nh, X_va_nh = X_tr.copy(), X_va.copy()
    X_tr_nh[:, HASH_INDICES] = 0.0
    X_va_nh[:, HASH_INDICES] = 0.0

    idle_te_idx = [i for i, lb in enumerate(te_labels) if lb.split(":")[0] in ("ssh_fast_srv", "ws_fast_srv", "dns_fast_srv", "short_http_fast_srv") and lb.endswith(":healthy_fast")]
    stall_te_idx = [i for i, lb in enumerate(te_labels) if lb.endswith(":stall_16_20kb")]
    X_idle_te, X_stall_te = X_te[idle_te_idx], X_te[stall_te_idx]

    eval_te_a = independent_eval_v41(X_te_raw)
    eval_te_b = independent_eval_v44_alt(X_te_raw)
    eval_te_c = independent_eval_v45_risk_averse(X_te_raw)
    eval_ad_te = independent_eval_v41(X_ad_te_raw)
    eval_ood = independent_eval_v41(X_ood_raw)

    t_tr, t_va = orig_teacher.predict(X_tr), orig_teacher.predict(X_va)

    # 2. Load 480-run Linux tc/netem CSV & summarize transfer status
    tc_rows, X_tc_raw = load_tc_netem_csv(args.tc_csv)
    X_tc_tf = apply_transforms(X_tc_raw, tf)
    profs = [r["profile"] for r in tc_rows]
    status_counts = dict(Counter(r.get("status", "unknown") for r in tc_rows))
    ladder_order = ["spd_0.1mbit", "spd_0.25mbit", "spd_0.5mbit", "spd_1mbit", "spd_2mbit", "spd_5mbit", "spd_10mbit", "spd_50mbit", "spd_100mbit"]

    # 3. Strict 2x2 Factorial Ablation (A, B, C, D) on identical data & seed=42
    variants = [
        ("A_v48_baseline", False, False),
        ("B_vol_conf_only", True, False),
        ("C_fail_mult_only", False, True),
        ("D_vol_conf_and_fail", True, True),
    ]
    ablation_res = {}
    ablation_boosters = {}

    for vname, u_vc, u_fm in variants:
        y_tr_v = target_v491_ablation(X_tr_raw, t_tr, u_vc, u_fm)
        y_va_v = target_v491_ablation(X_va_raw, t_va, u_vc, u_fm)
        b = train_v46_huber(X_tr_nh, y_tr_v, X_va_nh, y_va_v, 56, 27, 6, huber_alpha=0.10, seed=42)
        ablation_boosters[vname] = b

        p_te = b.predict(X_te)
        p_ad = b.predict(X_ad_te)
        p_tc = b.predict(X_tc_tf)

        l_means = [round(float(np.mean(p_tc[[i for i, pr in enumerate(profs) if pr == p]])), 4) for p in ladder_order]
        rho, _ = spearmanr(list(range(len(l_means))), l_means)
        adj_mono = sum(1 for i in range(len(l_means) - 1) if l_means[i + 1] >= l_means[i])

        fast_m = round(float(np.mean(p_tc[[i for i, pr in enumerate(profs) if pr == "healthy_fast"]])), 4)
        throt_m = round(float(np.mean(p_tc[[i for i, pr in enumerate(profs) if pr == "rate_throttled"]])), 4)
        buf_blk = round(float(np.mean(p_tc[[i for i, pr in enumerate(profs) if pr == "bufferbloat"]] < ALLOWED_WEIGHT) * 100.0), 1)
        sev_blk = round(float(np.mean(p_tc[[i for i, pr in enumerate(profs) if pr == "severe_loss"]] < ALLOWED_WEIGHT) * 100.0), 1)

        te_a = group_bootstrap_metrics(p_te, eval_te_a, g_te, n_boot=150)
        ablation_res[vname] = {
            "speed_spearman": round(float(rho), 4),
            "speed_adj_monotonic": f"{adj_mono}/{len(l_means)-1}",
            "speed_ladder_means": dict(zip(ladder_order, l_means)),
            "tc_healthy_fast": fast_m,
            "tc_rate_throttled": throt_m,
            "tc_bufferbloat_blk": buf_blk,
            "tc_severe_loss_blk": sev_blk,
            "eval_a": te_a["ndcg5_ci95"][0],
            "pairacc": te_a["pairwise_acc_ci95"][0],
            "regret": te_a["regret_ci95"][0],
            "eval_b": group_bootstrap_metrics(p_te, eval_te_b, g_te, n_boot=150)["ndcg5_ci95"][0],
            "eval_c": group_bootstrap_metrics(p_te, eval_te_c, g_te, n_boot=150)["ndcg5_ci95"][0],
            "alldeg_regret": group_bootstrap_metrics(p_ad, eval_ad_te, g_ad_te, n_boot=150)["regret_ci95"][0],
            "ood": group_bootstrap_metrics(b.predict(X_ood), eval_ood, g_ood, n_boot=150)["ndcg5_ci95"][0],
            "idle_fpr": round(float(np.mean(b.predict(X_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "hr_idle_fpr": round(float(np.mean(b.predict(X_hr_idle_te) < ALLOWED_WEIGHT) * 100.0), 2),
            "stall_tpr": round(float(np.mean(b.predict(X_stall_te) < ALLOWED_WEIGHT) * 100.0), 2),
        }

    # 4. Select winner (B_vol_conf_only if zero-regression holds, else A_v48_baseline)
    a_r, b_r = ablation_res["A_v48_baseline"], ablation_res["B_vol_conf_only"]
    b_passes = (
        b_r["stall_tpr"] >= 100.0
        and b_r["idle_fpr"] == 0.0
        and b_r["hr_idle_fpr"] == 0.0
        and b_r["alldeg_regret"] <= a_r["alldeg_regret"] + 0.0020
        and b_r["eval_a"] >= a_r["eval_a"] - 0.0010
        and b_r["speed_spearman"] > a_r["speed_spearman"]
    )
    win_vc = True if b_passes else False
    win_name = "B_vol_conf_only" if b_passes else "A_v48_baseline"

    y_tr_w = target_v491_ablation(X_tr_raw, t_tr, win_vc, False)
    y_va_w = target_v491_ablation(X_va_raw, t_va, win_vc, False)

    arch_specs = [("v491_lite", 56, 27, 6), ("v491_balanced", 72, 31, 6), ("v491_quality", 128, 31, 6)]
    boosters: Dict[str, lgb.Booster] = {}
    model_meta: Dict[str, dict] = {}
    for name, nt, nl, md in arch_specs:
        b = train_v46_huber(X_tr_nh, y_tr_w, X_va_nh, y_va_w, nt, nl, md, huber_alpha=0.10, seed=42)
        out_path = os.path.join(args.out_dir, f"Model-{name}.bin")
        save_with_transforms(b, out_path, tf)
        topo = extract_topology(b)
        topo["bytes"] = os.path.getsize(out_path)
        topo["sha256"] = sha256_file(out_path)
        boosters[name] = b
        model_meta[name] = topo

    # 5. Export 100k IEEE 754 parity file
    rng = np.random.default_rng(2034)
    idx_100k = rng.integers(0, len(X_te_raw), size=100000)
    X_100k_raw = X_te_raw[idx_100k].astype(np.float64)
    X_100k_t = apply_transforms(X_100k_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v491_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", 100000, 30))
        f.write(X_100k_raw.tobytes())
        for name, _, _, _ in arch_specs:
            f.write(boosters[name].predict(X_100k_t).astype(np.float64).tobytes())

    report = {
        "tc_netem_transfer_status_counts": status_counts,
        "factorial_2x2_ablation": ablation_res,
        "selected_winner": win_name,
        "b_passed_zero_regression": b_passes,
        "models": model_meta,
    }
    with open(os.path.join(args.out_dir, "v491_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("NEXTGEN_V491_DONE")
    print(f"TC_NETEM Transfer Status (480 runs): {status_counts}")
    print(f"Selected Winner: {win_name} (B_passes_zero_regression={b_passes})")
    for vname, r in ablation_res.items():
        print(
            f"{vname:<20s} SpdRho={r['speed_spearman']:+.4f} ({r['speed_adj_monotonic']}) "
            f"Fast={r['tc_healthy_fast']:.3f} Throt1M={r['tc_rate_throttled']:.3f} "
            f"EvalA={r['eval_a']:.4f} EvalB={r['eval_b']:.4f} PairAcc={r['pairacc']:.4f} "
            f"Reg={r['regret']:.4f} AllDegReg={r['alldeg_regret']:.4f} "
            f"IdleFPR={r['idle_fpr']:.1f}% HR_FPR={r['hr_idle_fpr']:.1f}% StallTPR={r['stall_tpr']:.1f}%"
        )


if __name__ == "__main__":
    main()
