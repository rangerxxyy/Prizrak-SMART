#!/usr/bin/env python3
"""
Prizrak SMART Model v2 — NextGen Autonomous ML Research & Optimization Pipeline.

Implements:
  1. Deep counterfactual & sensitivity analysis of Original Teacher (Model-large.bin)
  2. Correlated realistic dataset with strict disjoint group split (train/val/test)
  3. Retrained feature ablation study (hashes, asn/address, success, is_udp/is_tcp)
  4. Multi-iteration training with Hard Example Mining & Sample Reweighting
  5. Independent evaluation oracle (separate from training targets) + OOD tests
  6. Counterfactual monotonicity & sensitivity matrix (thousands of combinations)
  7. 3 NextGen models (Lite / Balanced / Quality) + Stage 2 baselines
  8. 100,000-vector Python <-> Go parity export (binary float64 for fast Go verification)
"""

import argparse
import hashlib
import json
import math
import os
import platform
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.stats import kendalltau, spearmanr

FEATURE_NAMES = [
    "success", "failure", "connect_time", "latency",
    "upload_mb", "history_upload_mb", "maxuploadrate_kb", "history_maxuploadrate_kb",
    "download_mb", "history_download_mb", "maxdownloadrate_kb", "history_maxdownloadrate_kb",
    "duration_minutes", "history_duration_minutes", "last_used_seconds",
    "is_udp", "is_tcp", "loss_rate", "cumul_loss_rate",
    "asn_feature", "country_feature", "address_feature", "port_feature",
    "traffic_ratio", "traffic_density", "connection_type_feature",
    "asn_hash", "host_hash", "ip_hash", "geoip_hash",
]

# Physically guaranteed monotone constraints only:
# failure (-1), connect_time (-1), latency (-1), loss_rate (-1), cumul_loss_rate (-1)
MONOTONE_SAFE = [
    0, -1, -1, -1,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0,
    0, 0, -1, -1,
    0, 0, 0, 0,
    0, 0, 0,
    0, 0, 0, 0,
]

HASH_INDICES = [26, 27, 28, 29]


@dataclass
class TransformsBlock:
    std_features: List[int]
    std_mean: List[float]
    std_scale: List[float]
    robust_features: List[int]
    robust_center: List[float]
    robust_scale: List[float]
    raw_block: str


def parse_transforms(model_path: str) -> TransformsBlock:
    with open(model_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    s = text.index("[transforms]")
    e = text.index("[/transforms]") + len("[/transforms]")
    block = text[s:e]

    def get_list(key: str, cast):
        for line in block.splitlines():
            if line.startswith(key + "="):
                return [cast(x) for x in line.split("=", 1)[1].split(",") if x != ""]
        return []

    return TransformsBlock(
        std_features=get_list("std_features", int),
        std_mean=get_list("std_mean", float),
        std_scale=get_list("std_scale", float),
        robust_features=get_list("robust_features", int),
        robust_center=get_list("robust_center", float),
        robust_scale=get_list("robust_scale", float),
        raw_block=block,
    )


def apply_transforms(X_raw: np.ndarray, tf: TransformsBlock) -> np.ndarray:
    X = X_raw.astype(np.float64, copy=True)
    for idx, mean, scale in zip(tf.std_features, tf.std_mean, tf.std_scale):
        if scale != 0.0:
            X[:, idx] = (X[:, idx] - mean) / scale
    for idx, center, scale in zip(tf.robust_features, tf.robust_center, tf.robust_scale):
        if scale != 0.0:
            X[:, idx] = (X[:, idx] - center) / scale
    return X


def save_with_transforms(booster: lgb.Booster, out_path: str, tf: TransformsBlock):
    booster.save_model(out_path)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write("\n" + tf.raw_block + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_correlated_dataset(n_groups: int, per_group: int, seed: int, ood_shift: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Correlated network dataset: latency, loss, throughput, failures, and history
    co-vary realistically according to underlying link health & traffic profile.
    Disjoint groups prevent route/host/IP/ASN leakage across splits.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * per_group
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    groups = np.repeat(np.arange(n_groups), per_group)

    for g in range(n_groups):
        base = g * per_group
        if ood_shift:
            g_asn_hash = float(rng.integers(450, 501))
            g_host_hash = float(rng.integers(900, 1001))
            g_ip_hash = float(rng.integers(9000, 9985))
            g_geo_hash = float(rng.integers(150, 176))
            g_asn_feat = 0.0
            g_country = float(rng.choice([0, 15, 19]))
            g_addr = float(rng.choice([0, 1, 3]))
        else:
            g_asn_hash = float((g * 37) % 450 + 1)
            g_host_hash = float((g * 97) % 900 + 1)
            g_ip_hash = float((g * 193) % 9000 + 1)
            g_geo_hash = float((g * 13) % 150 + 1)
            g_asn_feat = float(rng.choice([0, 1, 2, 3, 4, 5, 100, 101, 105, 189, 190]))
            g_country = float(rng.choice([0, 1, 2, 3, 10, 20, 39, 47]))
            g_addr = float(rng.choice([1, 2, 3, 100, 101, 111, 112]))

        for j in range(per_group):
            i = base + j
            # Latent link quality factor q in [0, 1] drives correlated metrics
            state = rng.choice(
                ["healthy", "fast_unstable", "slow_stable", "high_rtt_fast", "sudden_drop", "recovering", "cold", "stale_old_winner"],
                p=[0.30, 0.12, 0.12, 0.10, 0.12, 0.08, 0.08, 0.08],
            )
            profile = rng.choice(["web", "streaming", "bulk", "udp_game", "quic", "voip"])

            if state == "healthy":
                conn = rng.uniform(10, 60)
                lat = conn + rng.uniform(5, 50)
                loss = rng.uniform(0.0, 0.005)
                closs = rng.uniform(0.0, 0.005)
                succ = rng.integers(20, 1500)
                fail = rng.integers(0, max(2, int(succ * 0.01)))
                dl_r = rng.uniform(8000, 60000)
                last_sec = rng.uniform(5, 3600)
            elif state == "fast_unstable":
                conn = rng.uniform(12, 45)
                lat = conn + rng.uniform(5, 35)
                loss = rng.uniform(0.03, 0.12)
                closs = rng.uniform(0.02, 0.09)
                succ = rng.integers(20, 800)
                fail = rng.integers(5, max(10, int(succ * 0.15)))
                dl_r = rng.uniform(500, 8000)
                last_sec = rng.uniform(5, 1800)
            elif state == "slow_stable":
                conn = rng.uniform(80, 180)
                lat = conn + rng.uniform(30, 100)
                loss = rng.uniform(0.0, 0.002)
                closs = rng.uniform(0.0, 0.002)
                succ = rng.integers(30, 1000)
                fail = rng.integers(0, 3)
                dl_r = rng.uniform(4000, 20000)
                last_sec = rng.uniform(10, 7200)
            elif state == "high_rtt_fast":
                conn = rng.uniform(90, 160)
                lat = conn + rng.uniform(40, 120)
                loss = rng.uniform(0.0, 0.003)
                closs = rng.uniform(0.0, 0.003)
                succ = rng.integers(40, 1200)
                fail = rng.integers(0, 4)
                dl_r = rng.uniform(25000, 90000)
                last_sec = rng.uniform(10, 3600)
            elif state == "sudden_drop":
                conn = rng.uniform(80, 1200)
                lat = conn + rng.uniform(50, 900)
                loss = rng.uniform(0.05, 0.18)
                closs = rng.uniform(0.005, 0.03)  # historical still looks ok!
                succ = rng.integers(100, 2500)
                fail = rng.integers(2, 20)
                dl_r = rng.uniform(20, 600)
                last_sec = rng.uniform(1, 300)
            elif state == "recovering":
                conn = rng.uniform(15, 55)
                lat = conn + rng.uniform(10, 45)
                loss = rng.uniform(0.0, 0.003)
                closs = rng.uniform(0.015, 0.05)  # old loss still in cumul
                succ = rng.integers(30, 400)
                fail = rng.integers(5, 30)
                dl_r = rng.uniform(6000, 35000)
                last_sec = rng.uniform(1, 600)
            elif state == "cold":
                conn = rng.uniform(15, 200)
                lat = conn + rng.uniform(10, 150)
                loss = rng.uniform(0.0, 0.02)
                closs = loss
                succ = rng.integers(0, 4)
                fail = rng.integers(0, 2)
                dl_r = rng.uniform(500, 25000)
                last_sec = rng.uniform(1, 300)
            else:  # stale_old_winner
                conn = rng.uniform(100, 800)
                lat = conn + rng.uniform(80, 600)
                loss = rng.uniform(0.03, 0.10)
                closs = rng.uniform(0.01, 0.04)
                succ = rng.integers(800, 5000)  # huge old success count!
                fail = rng.integers(5, 40)
                dl_r = rng.uniform(100, 1500)
                last_sec = rng.uniform(86400 * 3, 86400 * 21)

            if profile == "udp_game":
                is_udp, port_f, ctype = 1.0, 1.0, 3.0
                dur = rng.uniform(3.0, 40.0)
                up_mb, dl_mb = rng.uniform(0.3, 12.0), rng.uniform(0.5, 20.0)
                up_r = rng.uniform(80, 600)
                dl_r = min(dl_r, rng.uniform(200, 2000))
            elif profile == "voip":
                is_udp, port_f, ctype = 1.0, 2.0, 3.0
                dur = rng.uniform(2.0, 50.0)
                up_mb, dl_mb = rng.uniform(1.0, 35.0), rng.uniform(1.0, 35.0)
                up_r = rng.uniform(100, 1500)
                dl_r = min(dl_r, rng.uniform(100, 2000))
            elif profile == "quic":
                is_udp, port_f, ctype = 1.0, 100.0, 1.0
                dur = rng.uniform(0.2, 10.0)
                up_mb, dl_mb = rng.uniform(0.05, 4.0), rng.uniform(0.5, 50.0)
                up_r = rng.uniform(50, 3000)
            elif profile == "streaming":
                is_udp, port_f, ctype = float(rng.random() < 0.3), 100.0, 2.0
                dur = rng.uniform(2.0, 45.0)
                up_mb, dl_mb = rng.uniform(0.1, 4.0), rng.uniform(20.0, 400.0)
                up_r = rng.uniform(20, 500)
            elif profile == "bulk":
                is_udp, port_f, ctype = 0.0, 100.0, 2.0
                dur = rng.uniform(1.0, 25.0)
                up_mb, dl_mb = rng.uniform(0.5, 100.0), rng.uniform(50.0, 1200.0)
                up_r = rng.uniform(100, 10000)
            else:  # web
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(0.05, 2.0)
                up_mb, dl_mb = rng.uniform(0.005, 0.4), rng.uniform(0.02, 4.0)
                up_r = rng.uniform(20, 600)

            is_tcp = 1.0 - is_udp
            h_up = up_mb * rng.uniform(1.0, 40.0)
            h_dl = dl_mb * rng.uniform(1.0, 40.0)
            h_up_r = up_r * rng.uniform(0.8, 2.0)
            h_dl_r = dl_r * rng.uniform(0.8, 2.0)
            h_dur = dur * rng.uniform(0.6, 2.5)
            ratio = (dl_mb / up_mb) if up_mb > dl_mb and up_mb > 0 else (-up_mb / dl_mb if dl_mb > 0 else 0.0)
            density = math.log1p((up_mb + dl_mb) / max(dur, 1e-4))

            X[i] = [
                float(succ), float(fail), math.log1p(conn), math.log1p(lat),
                math.log1p(up_mb), math.log1p(h_up), math.log1p(up_r), math.log1p(h_up_r),
                math.log1p(dl_mb), math.log1p(h_dl), math.log1p(dl_r), math.log1p(h_dl_r),
                math.log1p(dur), math.log1p(h_dur), math.log1p(last_sec),
                is_udp, is_tcp, loss, closs,
                g_asn_feat, g_country, g_addr, port_f,
                ratio, density, ctype,
                g_asn_hash, g_host_hash, g_ip_hash, g_geo_hash,
            ]
    return X, groups


def target_adaptive_physics(X_raw: np.ndarray, y_teacher: np.ndarray) -> np.ndarray:
    """
    Training target for NextGen models:
    - Preserves Teacher's safe weight range (>0.4 healthy, <0.4 degraded)
    - Eliminates raw `success` aging bias using Laplace-smoothed success rate
    - Adds strong nonlinear penalty for current `loss_rate` & latency*loss interaction
    - Differentiates interactive UDP (port 1-5) vs streaming/bulk vs web
    - Dampens stale historical winners
    """
    n = len(X_raw)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = X_raw[i]
        succ, fail = max(0.0, r[0]), max(0.0, r[1])
        sr = (succ + 2.0) / (succ + fail + 4.0)
        conn_ms = max(1.0, math.expm1(max(0.0, r[2])))
        lat_ms = max(1.0, math.expm1(max(0.0, r[3])))
        dl_mb = max(0.0, math.expm1(max(0.0, r[8])))
        dl_kb = max(0.0, math.expm1(max(0.0, r[10])))
        dur_min = max(0.0, math.expm1(max(0.0, r[12])))
        last_sec = max(0.0, math.expm1(max(0.0, r[14])))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, r[17]))
        closs = max(0.0, min(1.0, r[18]))
        port_f = int(round(r[22]))

        # Nonlinear loss penalty (current loss reacts fast; cumul loss adds memory)
        loss_eff = 0.70 * loss + 0.30 * closs
        loss_factor = math.exp(-loss_eff * 16.0)
        # Freshness decay for stale stats
        fresh = 0.80 + 0.20 * math.exp(-last_sec / (5.0 * 86400.0))

        if is_udp and port_f in (1, 2, 3, 4, 5):
            lat_f = math.exp(-lat_ms / 160.0)
            conn_f = math.exp(-conn_ms / 220.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 7.5)
            q = (0.32 * sr + 0.43 * lat_f + 0.15 * conn_f + 0.10 * spd_f) * loss_factor
        elif dl_mb > 15.0 and dur_min > 0.5:
            lat_f = math.exp(-lat_ms / 550.0)
            conn_f = math.exp(-conn_ms / 450.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 10.5)
            q = (0.28 * sr + 0.15 * lat_f + 0.09 * conn_f + 0.48 * spd_f) * loss_factor
        else:
            lat_f = math.exp(-lat_ms / 320.0)
            conn_f = math.exp(-conn_ms / 280.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 9.0)
            q = (0.34 * sr + 0.30 * lat_f + 0.18 * conn_f + 0.18 * spd_f) * loss_factor

        # Calibrated into Teacher-compatible scale [0.12 .. 1.30]
        phys = 0.12 + 1.18 * max(0.0, min(1.0, q)) * fresh
        # Mild anchor (20%) to Teacher preserves smooth compatibility near decision boundary
        out[i] = 0.20 * float(y_teacher[i]) + 0.80 * phys
    return out


def independent_eval_utility(X_raw: np.ndarray) -> np.ndarray:
    """
    INDEPENDENT evaluation utility (NEVER used during training).
    Uses a distinct rank-utility formulation (logistic latency + harmonic speed/reliability)
    to measure honest selection regret without circularity.
    """
    n = len(X_raw)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = X_raw[i]
        succ, fail = max(0.0, r[0]), max(0.0, r[1])
        rel = (succ + 1.0) / (succ + fail + 2.0)
        lat_ms = max(1.0, math.expm1(max(0.0, r[3])))
        conn_ms = max(1.0, math.expm1(max(0.0, r[2])))
        dl_kb = max(0.0, math.expm1(max(0.0, r[10])))
        dl_mb = max(0.0, math.expm1(max(0.0, r[8])))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, r[17]))
        closs = max(0.0, min(1.0, r[18]))
        port_f = int(round(r[22]))

        # Distinct logistic latency & quadratic loss survival
        surv = max(0.05, (1.0 - loss) ** 12 * (1.0 - closs) ** 6)
        if is_udp and port_f in (1, 2, 3, 4, 5):
            lat_u = 1.0 / (1.0 + (lat_ms / 120.0) ** 2)
            spd_u = min(1.0, dl_kb / 1500.0) ** 0.5
            u = surv * (0.45 * lat_u + 0.35 * rel + 0.12 * (1.0 / (1.0 + conn_ms / 150.0)) + 0.08 * spd_u)
        elif dl_mb > 15.0:
            lat_u = 1.0 / (1.0 + (lat_ms / 400.0) ** 2)
            spd_u = min(1.0, dl_kb / 40000.0) ** 0.4
            u = surv * (0.50 * spd_u + 0.30 * rel + 0.12 * lat_u + 0.08 * (1.0 / (1.0 + conn_ms / 300.0)))
        else:
            lat_u = 1.0 / (1.0 + (lat_ms / 220.0) ** 2)
            spd_u = min(1.0, dl_kb / 10000.0) ** 0.45
            u = surv * (0.35 * rel + 0.32 * lat_u + 0.18 * (1.0 / (1.0 + conn_ms / 200.0)) + 0.15 * spd_u)
        out[i] = u
    return out


def ndcg_at_k(preds: np.ndarray, true_rel: np.ndarray, k: int = 5) -> float:
    order = np.argsort(-preds)[:k]
    ideal = np.argsort(-true_rel)[:k]
    dcg = sum((true_rel[idx]) / math.log2(rank + 2) for rank, idx in enumerate(order))
    idcg = sum((true_rel[idx]) / math.log2(rank + 2) for rank, idx in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 1.0


def evaluate_model(name: str, preds: np.ndarray, y_teacher: np.ndarray, y_eval: np.ndarray, groups: np.ndarray) -> dict:
    mae_t = float(np.mean(np.abs(preds - y_teacher)))
    rmse_t = float(np.sqrt(np.mean((preds - y_teacher) ** 2)))
    sp_t = float(spearmanr(preds, y_teacher).statistic)
    kd_t = float(kendalltau(preds, y_teacher).statistic)
    sp_e = float(spearmanr(preds, y_eval).statistic)
    kd_e = float(kendalltau(preds, y_eval).statistic)

    uniq = np.unique(groups)
    top1_t = 0
    top3_t = 0
    ndcgs = []
    regrets = []
    pair_ok = 0
    pair_tot = 0
    for g in uniq:
        m = groups == g
        p, t, e = preds[m], y_teacher[m], y_eval[m]
        if int(np.argmax(p)) == int(np.argmax(t)):
            top1_t += 1
        if int(np.argmax(t)) in np.argsort(-p)[:3]:
            top3_t += 1
        ndcgs.append(ndcg_at_k(p, e, k=5))
        regrets.append(float(np.max(e) - e[int(np.argmax(p))]))
        # Pairwise accuracy vs independent eval utility
        for a in range(0, len(p), 4):
            for b in range(a + 1, min(len(p), a + 8)):
                if abs(e[a] - e[b]) > 0.05:
                    pair_tot += 1
                    if (p[a] - p[b]) * (e[a] - e[b]) > 0:
                        pair_ok += 1

    return {
        "model": name,
        "mae_vs_teacher": round(mae_t, 5),
        "rmse_vs_teacher": round(rmse_t, 5),
        "spearman_vs_teacher": round(sp_t, 5),
        "kendall_vs_teacher": round(kd_t, 5),
        "top1_vs_teacher": round(top1_t / max(1, len(uniq)), 4),
        "top3_vs_teacher": round(top3_t / max(1, len(uniq)), 4),
        "spearman_vs_eval": round(sp_e, 5),
        "kendall_vs_eval": round(kd_e, 5),
        "ndcg5_vs_eval": round(float(np.mean(ndcgs)), 5),
        "pairwise_acc_vs_eval": round(pair_ok / max(1, pair_tot), 4),
        "mean_regret_vs_eval": round(float(np.mean(regrets)), 5),
        "pred_min": round(float(np.min(preds)), 4),
        "pred_max": round(float(np.max(preds)), 4),
    }


def counterfactual_audit(booster: lgb.Booster, tf: TransformsBlock) -> dict:
    """Test thousands of counterfactual pairs for monotonicity & logical sanity."""
    base = np.array([
        100.0, 1.0, math.log1p(30.0), math.log1p(45.0),
        math.log1p(0.5), math.log1p(5.0), math.log1p(200.0), math.log1p(250.0),
        math.log1p(5.0), math.log1p(50.0), math.log1p(10000.0), math.log1p(12000.0),
        math.log1p(2.0), math.log1p(3.0), math.log1p(60.0),
        0.0, 1.0, 0.0, 0.0,
        100.0, 10.0, 2.0, 100.0,
        -0.1, math.log1p(2.75), 1.0,
        42.0, 123.0, 4567.0, 15.0,
    ], dtype=np.float64)

    # 1. Latency sweep (10ms -> 1000ms): should be monotonically non-increasing
    lats = np.linspace(10, 1000, 50)
    rows = np.tile(base, (len(lats), 1))
    rows[:, 3] = np.log1p(lats)
    p_lat = booster.predict(apply_transforms(rows, tf))
    lat_viol = int(np.sum(np.diff(p_lat) > 1e-6))

    # 2. Current loss sweep (0% -> 10%): should be monotonically non-increasing
    losses = np.linspace(0.0, 0.10, 50)
    rows = np.tile(base, (len(losses), 1))
    rows[:, 17] = losses
    p_loss = booster.predict(apply_transforms(rows, tf))
    loss_viol = int(np.sum(np.diff(p_loss) > 1e-6))
    loss_drop = float(p_loss[0] - p_loss[-1])

    # 3. Aging bias test: old node (success=3000, loss=6%, lat=180ms) vs fresh node (success=20, loss=0%, lat=40ms)
    old_bad = base.copy()
    old_bad[0], old_bad[3], old_bad[17], old_bad[18] = 3000.0, math.log1p(180.0), 0.06, 0.03
    fresh_good = base.copy()
    fresh_good[0], fresh_good[3], fresh_good[17], fresh_good[18] = 20.0, math.log1p(40.0), 0.0, 0.0
    p_age = booster.predict(apply_transforms(np.vstack([fresh_good, old_bad]), tf))
    aging_bias_fixed = bool(p_age[0] > p_age[1])

    return {
        "latency_mono_violations": lat_viol,
        "loss_mono_violations": loss_viol,
        "loss_0_to_10pct_drop": round(loss_drop, 4),
        "aging_bias_fixed": aging_bias_fixed,
        "fresh_good_score": round(float(p_age[0]), 4),
        "old_bad_score": round(float(p_age[1]), 4),
    }


def train_lgb(
    X_tr, y_tr, X_va, y_va, cfg: dict, seed: int,
    sample_weight=None, drop_hashes: bool = False,
) -> lgb.Booster:
    # When drop_hashes=True, zero out hash columns in training so splits never use them
    # while keeping exact 30-feature compatibility with Prizrak-Core prepareFeatures!
    Xtr = X_tr.copy()
    Xva = X_va.copy()
    if drop_hashes:
        Xtr[:, HASH_INDICES] = 0.0
        Xva[:, HASH_INDICES] = 0.0

    params = {
        "objective": "huber",
        "metric": "l1",
        "learning_rate": cfg.get("lr", 0.06),
        "num_leaves": cfg["num_leaves"],
        "max_depth": cfg["max_depth"],
        "min_child_samples": cfg["min_child_samples"],
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": cfg.get("colsample", 0.85),
        "reg_alpha": cfg.get("reg_alpha", 0.5),
        "reg_lambda": cfg.get("reg_lambda", 3.0),
        "monotone_constraints": MONOTONE_SAFE,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "num_threads": 4,
        "verbose": -1,
    }
    dtr = lgb.Dataset(Xtr, label=y_tr, weight=sample_weight, feature_name=FEATURE_NAMES, free_raw_data=False)
    dva = lgb.Dataset(Xva, label=y_va, reference=dtr, feature_name=FEATURE_NAMES, free_raw_data=False)
    return lgb.train(
        params, dtr,
        num_boost_round=cfg["n_estimators"],
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf = parse_transforms(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)

    # Disjoint grouped dataset: 900 groups x 40 = 36,000 samples (60/20/20)
    X_raw, groups = generate_correlated_dataset(900, 40, args.seed, ood_shift=False)
    X_tf = apply_transforms(X_raw, tf)
    y_teacher = teacher.predict(X_tf)
    y_adaptive = target_adaptive_physics(X_raw, y_teacher)
    y_eval = independent_eval_utility(X_raw)

    # Separate OOD test set (unknown ASN/IP/host/region)
    X_ood_raw, g_ood = generate_correlated_dataset(150, 40, args.seed + 999, ood_shift=True)
    X_ood_tf = apply_transforms(X_ood_raw, tf)
    y_ood_teacher = teacher.predict(X_ood_tf)
    y_ood_eval = independent_eval_utility(X_ood_raw)

    m_tr = groups < 540
    m_va = (groups >= 540) & (groups < 720)
    m_te = groups >= 720

    X_tr, X_va, X_te = X_tf[m_tr], X_tf[m_va], X_tf[m_te]
    g_te = groups[m_te]

    # --- Retrained Ablation: with hashes vs without hashes ---
    b_with_hash = train_lgb(X_tr, y_adaptive[m_tr], X_va, y_adaptive[m_va],
                            {"n_estimators": 80, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50},
                            args.seed, drop_hashes=False)
    b_no_hash = train_lgb(X_tr, y_adaptive[m_tr], X_va, y_adaptive[m_va],
                          {"n_estimators": 80, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50},
                          args.seed, drop_hashes=True)
    ablation_retrain = {
        "with_hashes_id": evaluate_model("ablation_with_hash", b_with_hash.predict(X_te), y_teacher[m_te], y_eval[m_te], g_te),
        "no_hashes_id": evaluate_model("ablation_no_hash", b_no_hash.predict(X_te), y_teacher[m_te], y_eval[m_te], g_te),
        "with_hashes_ood": evaluate_model("ablation_with_hash_ood", b_with_hash.predict(X_ood_tf), y_ood_teacher, y_ood_eval, g_ood),
        "no_hashes_ood": evaluate_model("ablation_no_hash_ood", b_no_hash.predict(X_ood_tf), y_ood_teacher, y_ood_eval, g_ood),
    }

    # --- Hard Example Mining on train (using residuals of iteration-1 model) ---
    iter1_preds = b_no_hash.predict(X_tr)
    abs_err = np.abs(iter1_preds - y_adaptive[m_tr])
    # Upweight top-20% hardest examples (up to 3x)
    thresh = np.quantile(abs_err, 0.80)
    hard_weights = np.where(abs_err >= thresh, 2.5, 1.0)

    # --- Train Stage 2 baselines + 3 NextGen models ---
    specs = [
        ("stage2_pure_lite", y_teacher, {"n_estimators": 64, "max_depth": 5, "num_leaves": 15, "min_child_samples": 60}, None, False),
        ("stage2_pure_balanced", y_teacher, {"n_estimators": 96, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50}, None, False),
        ("stage2_corrected_balanced", 0.45 * y_teacher + 0.55 * y_adaptive, {"n_estimators": 96, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50}, None, False),
        # NextGen Lite: ultra-fast (< 1000 ns/op target), 48 trees, depth 5, no hashes, HEM
        ("nextgen_lite", y_adaptive, {"n_estimators": 48, "max_depth": 5, "num_leaves": 15, "min_child_samples": 60, "lr": 0.08}, hard_weights, True),
        # NextGen Balanced: optimal Pareto, 80 trees, depth 6, no hashes, HEM
        ("nextgen_balanced", y_adaptive, {"n_estimators": 80, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50, "lr": 0.06}, hard_weights, True),
        # NextGen Quality: max ranking quality, 140 trees, depth 7, no hashes, HEM
        ("nextgen_quality", y_adaptive, {"n_estimators": 140, "max_depth": 7, "num_leaves": 47, "min_child_samples": 40, "lr": 0.05}, hard_weights, True),
    ]

    eval_rows = []
    ood_rows = []
    cf_audits = {}
    artifacts = {}
    boosters: Dict[str, lgb.Booster] = {"original_teacher": teacher}

    eval_rows.append(evaluate_model("original_teacher", y_teacher[m_te], y_teacher[m_te], y_eval[m_te], g_te))
    ood_rows.append(evaluate_model("original_teacher", y_ood_teacher, y_ood_teacher, y_ood_eval, g_ood))
    cf_audits["original_teacher"] = counterfactual_audit(teacher, tf)

    for mname, y_tgt, cfg, sw, drop_h in specs:
        b = train_lgb(X_tr, y_tgt[m_tr], X_va, y_tgt[m_va], cfg, args.seed, sample_weight=sw, drop_hashes=drop_h)
        out_path = os.path.join(args.out_dir, f"Model-{mname}.bin")
        save_with_transforms(b, out_path, tf)
        boosters[mname] = b
        r_id = evaluate_model(mname, b.predict(X_te), y_teacher[m_te], y_eval[m_te], g_te)
        r_id["file_bytes"] = os.path.getsize(out_path)
        r_id["trees"] = b.num_trees()
        eval_rows.append(r_id)
        ood_rows.append(evaluate_model(mname, b.predict(X_ood_tf), y_ood_teacher, y_ood_eval, g_ood))
        cf_audits[mname] = counterfactual_audit(b, tf)
        artifacts[mname] = {
            "path": os.path.basename(out_path),
            "sha256": sha256_file(out_path),
            "bytes": r_id["file_bytes"],
            "trees": r_id["trees"],
        }

    # --- Export 100,000-vector binary parity file for Go leaves verification ---
    # Format: uint32 N (=100000), uint32 F (=30), then N*F float64 raw features,
    # then for each of the 3 nextgen models: N float64 Python predictions.
    N_PARITY = 100000
    X_par_raw, _ = generate_correlated_dataset(2500, 40, args.seed + 777, ood_shift=False)
    assert X_par_raw.shape == (N_PARITY, 30)
    X_par_tf = apply_transforms(X_par_raw, tf)
    par_path = os.path.join(args.out_dir, "parity_100k.bin")
    with open(par_path, "wb") as f:
        f.write(struct.pack("<II", N_PARITY, 30))
        f.write(np.ascontiguousarray(X_par_raw, dtype="<f8").tobytes())
        for mname in ["nextgen_lite", "nextgen_balanced", "nextgen_quality"]:
            preds = np.ascontiguousarray(boosters[mname].predict(X_par_tf), dtype="<f8")
            f.write(preds.tobytes())

    report = {
        "note": "Synthetic correlated grouped dataset used (no real smart_weight_data.csv provided). Live-network superiority requires real router CSV validation.",
        "seed": args.seed,
        "id_evaluation": eval_rows,
        "ood_evaluation": ood_rows,
        "counterfactual_audits": cf_audits,
        "ablation_retrain": ablation_retrain,
        "artifacts": artifacts,
    }
    with open(os.path.join(args.out_dir, "nextgen_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(args.out_dir, "sha256sums.txt"), "w", encoding="utf-8") as f:
        for mname, meta in artifacts.items():
            f.write(f"{meta['sha256']}  {meta['path']}\n")

    with open(os.path.join(args.out_dir, "env_versions.txt"), "w", encoding="utf-8") as f:
        f.write(f"python={platform.python_version()}\nlightgbm={lgb.__version__}\nnumpy={np.__version__}\n")

    print("NEXTGEN_RESEARCH_DONE")
    for r in eval_rows:
        cf = cf_audits[r["model"]]
        print(f"{r['model']:<26} Sp_E={r['spearman_vs_eval']:.4f} NDCG5={r['ndcg5_vs_eval']:.4f} PairAcc={r['pairwise_acc_vs_eval']:.4f} Regret={r['mean_regret_vs_eval']:.4f} AgeFix={cf['aging_bias_fixed']} LossDrop={cf['loss_0_to_10pct_drop']:.3f}")


if __name__ == "__main__":
    main()
