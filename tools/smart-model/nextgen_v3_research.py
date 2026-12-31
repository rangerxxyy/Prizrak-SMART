#!/usr/bin/env python3
"""
Prizrak SMART Model NextGen v3 — Advanced Network-Aware LightGBM Pipeline.

Upgrades over NextGen v2:
  1. Models 12 realistic network states including:
     - 16-20KB silent CDN/TSPU stall (low dl_mb, long duration, collapsed dl_rate)
     - Current throughput collapse vs node's own history (maxdownloadrate_kb << history_maxdownloadrate_kb)
     - Handshake/TLS spike (connect_time >> latency)
     - Transient micro-loss (0.1-0.5%, must NOT over-penalize) vs sustained loss (3-12%)
     - Intermittent route flap (low RTT, high failure ratio)
  2. Two-stage Pairwise-Aware Hard Example Mining (upweights pairwise rank inversions)
  3. Explicit HEM ablation (identical hyperparams with vs without HEM)
  4. Calibrated S-curve loss response (gentle <0.5%, steep >3%, <0.4 exclusion >8%)
  5. Direct head-to-head vs Original Teacher and NextGen v2 Lite
  6. 100,000-vector IEEE 754 Python <-> Go parity export
"""

import argparse
import hashlib
import json
import math
import os
import platform
import struct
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


def generate_v3_dataset(n_groups: int, per_group: int, seed: int, ood_shift: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_groups * per_group
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    groups = np.repeat(np.arange(n_groups), per_group)

    states = [
        "healthy", "transient_micro_loss", "fast_unstable", "slow_stable",
        "high_rtt_fast", "cdn_16kb_stall", "congested_vs_history",
        "handshake_spike", "route_flap", "recovering", "cold", "stale_old_winner",
    ]
    probs = [0.22, 0.10, 0.08, 0.08, 0.08, 0.08, 0.08, 0.06, 0.06, 0.06, 0.05, 0.05]

    for g in range(n_groups):
        base = g * per_group
        if ood_shift:
            g_asn_hash = float(rng.integers(450, 501))
            g_host_hash = float(rng.integers(900, 1001))
            g_ip_hash = float(rng.integers(9000, 9985))
            g_geo_hash = float(rng.integers(150, 176))
            g_asn_feat, g_country, g_addr = 0.0, float(rng.choice([0, 15, 19])), float(rng.choice([0, 1, 3]))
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
            st = rng.choice(states, p=probs)
            profile = rng.choice(["web", "streaming", "bulk", "udp_game", "quic", "voip"])

            h_dl_mult = rng.uniform(0.9, 1.8)
            h_up_mult = rng.uniform(0.9, 1.8)

            if st == "healthy":
                conn = rng.uniform(10, 55)
                lat = conn + rng.uniform(5, 45)
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(20, 1500), rng.integers(0, 3)
                dl_r = rng.uniform(10000, 65000)
                last_sec = rng.uniform(5, 3600)
            elif st == "transient_micro_loss":
                conn = rng.uniform(12, 55)
                lat = conn + rng.uniform(8, 45)
                loss, closs = rng.uniform(0.001, 0.005), rng.uniform(0.0, 0.002)
                succ, fail = rng.integers(30, 1200), rng.integers(0, 3)
                dl_r = rng.uniform(8000, 50000)
                last_sec = rng.uniform(5, 3600)
            elif st == "fast_unstable":
                conn = rng.uniform(12, 45)
                lat = conn + rng.uniform(5, 35)
                loss, closs = rng.uniform(0.04, 0.14), rng.uniform(0.03, 0.10)
                succ = rng.integers(20, 800)
                fail = rng.integers(6, max(12, int(succ * 0.18)))
                dl_r = rng.uniform(300, 5000)
                last_sec = rng.uniform(5, 1800)
            elif st == "slow_stable":
                conn = rng.uniform(80, 170)
                lat = conn + rng.uniform(25, 90)
                loss, closs = rng.uniform(0, 0.001), rng.uniform(0, 0.001)
                succ, fail = rng.integers(30, 1000), rng.integers(0, 2)
                dl_r = rng.uniform(5000, 22000)
                last_sec = rng.uniform(10, 7200)
            elif st == "high_rtt_fast":
                conn = rng.uniform(90, 160)
                lat = conn + rng.uniform(40, 110)
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(40, 1200), rng.integers(0, 3)
                dl_r = rng.uniform(30000, 95000)
                last_sec = rng.uniform(10, 3600)
            elif st == "cdn_16kb_stall":
                # Classic 16-20KB silent stall: low latency initially, tiny dl_mb, collapsed speed
                conn = rng.uniform(20, 80)
                lat = conn + rng.uniform(15, 90)
                loss, closs = rng.uniform(0.0, 0.02), rng.uniform(0.0, 0.01)
                succ, fail = rng.integers(10, 300), rng.integers(1, 10)
                dl_r = rng.uniform(0.5, 8.0)
                h_dl_mult = rng.uniform(100.0, 5000.0)
                last_sec = rng.uniform(1, 600)
            elif st == "congested_vs_history":
                # Node used to be 40 MB/s, now throttled to < 300 KB/s
                conn = rng.uniform(40, 180)
                lat = conn + rng.uniform(40, 200)
                loss, closs = rng.uniform(0.01, 0.05), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(50, 1000), rng.integers(2, 15)
                dl_r = rng.uniform(30, 350)
                h_dl_mult = rng.uniform(30.0, 150.0)
                last_sec = rng.uniform(1, 600)
            elif st == "handshake_spike":
                conn = rng.uniform(350, 1800)
                lat = rng.uniform(40, 140)
                loss, closs = rng.uniform(0.005, 0.03), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(20, 400), rng.integers(3, 25)
                dl_r = rng.uniform(1000, 10000)
                last_sec = rng.uniform(5, 1800)
            elif st == "route_flap":
                conn = rng.uniform(20, 90)
                lat = conn + rng.uniform(10, 60)
                loss, closs = rng.uniform(0.0, 0.01), rng.uniform(0.0, 0.01)
                succ = rng.integers(15, 200)
                fail = rng.integers(max(5, int(succ * 0.25)), max(12, int(succ * 0.8)))
                dl_r = rng.uniform(2000, 15000)
                last_sec = rng.uniform(5, 1800)
            elif st == "recovering":
                conn = rng.uniform(15, 50)
                lat = conn + rng.uniform(8, 40)
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0.015, 0.045)
                succ, fail = rng.integers(30, 400), rng.integers(4, 25)
                dl_r = rng.uniform(8000, 40000)
                last_sec = rng.uniform(1, 300)
            elif st == "cold":
                conn = rng.uniform(15, 180)
                lat = conn + rng.uniform(10, 140)
                loss, closs = rng.uniform(0, 0.015), rng.uniform(0, 0.015)
                succ, fail = rng.integers(0, 4), rng.integers(0, 2)
                dl_r = rng.uniform(500, 25000)
                last_sec = rng.uniform(1, 300)
            else:  # stale_old_winner
                conn = rng.uniform(120, 800)
                lat = conn + rng.uniform(80, 600)
                loss, closs = rng.uniform(0.04, 0.12), rng.uniform(0.015, 0.05)
                succ, fail = rng.integers(800, 5000), rng.integers(5, 45)
                dl_r = rng.uniform(80, 1200)
                last_sec = rng.uniform(86400 * 3, 86400 * 21)

            if st == "cdn_16kb_stall":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(0.2, 1.5)
                up_mb, dl_mb = rng.uniform(0.001, 0.005), rng.uniform(0.015, 0.022)
                up_r = rng.uniform(2, 20)
            elif profile == "udp_game":
                is_udp, port_f, ctype = 1.0, 1.0, 3.0
                dur = rng.uniform(3.0, 40.0)
                up_mb, dl_mb = rng.uniform(0.3, 12.0), rng.uniform(0.5, 20.0)
                up_r = rng.uniform(80, 600)
                dl_r = min(dl_r, rng.uniform(200, 2500))
            elif profile == "voip":
                is_udp, port_f, ctype = 1.0, 2.0, 3.0
                dur = rng.uniform(2.0, 50.0)
                up_mb, dl_mb = rng.uniform(1.0, 35.0), rng.uniform(1.0, 35.0)
                up_r = rng.uniform(100, 1500)
                dl_r = min(dl_r, rng.uniform(100, 2500))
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
            else:
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(0.05, 2.0)
                up_mb, dl_mb = rng.uniform(0.005, 0.4), rng.uniform(0.02, 4.0)
                up_r = rng.uniform(20, 600)

            is_tcp = 1.0 - is_udp
            h_up = up_mb * rng.uniform(1.0, 40.0)
            h_dl = dl_mb * rng.uniform(1.0, 40.0)
            h_up_r = up_r * h_up_mult
            h_dl_r = dl_r * h_dl_mult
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


def target_v3_network_physics(X_raw: np.ndarray, y_teacher: np.ndarray) -> np.ndarray:
    """
    NextGen v3 target:
    - S-curve loss response: gentle for transient micro-loss (<=0.5%), steep for >=3%, <0.4 for >=8%
    - Throughput collapse detector: compares current maxdownloadrate_kb vs history_maxdownloadrate_kb
    - 16-20KB silent stall penalty (tiny dl_mb + long duration + collapsed dl_rate)
    - Handshake spike penalty (connect_time >> latency)
    - Laplace-smoothed reliability (eliminates aging bias)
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
        h_dl_kb = max(0.0, math.expm1(max(0.0, r[11])))
        dur_min = max(0.0, math.expm1(max(0.0, r[12])))
        last_sec = max(0.0, math.expm1(max(0.0, r[14])))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, r[17]))
        closs = max(0.0, min(1.0, r[18]))
        port_f = int(round(r[22]))

        # S-curve loss survival: gentle for <=0.5% micro-loss, steep for >=3%
        loss_eff = 0.72 * loss + 0.28 * closs
        if loss_eff <= 0.005:
            loss_surv = 1.0 - 4.0 * loss_eff  # max 2% drop at 0.5% loss
        else:
            loss_surv = 0.98 * math.exp(-((loss_eff - 0.005) * 20.0) ** 1.15)

        # Throughput collapse vs node's own history (detects throttling & 16-20KB stalls)
        collapse_factor = 1.0
        if h_dl_kb > 500.0 and dl_kb < 0.05 * h_dl_kb and dl_kb < 300.0:
            collapse_factor = 0.45
        elif dl_mb < 0.03 and dur_min > 0.15 and dl_kb < 15.0:
            collapse_factor = 0.35

        # Freshness decay
        fresh = 0.82 + 0.18 * math.exp(-last_sec / (5.0 * 86400.0))

        if is_udp and port_f in (1, 2, 3, 4, 5):
            lat_f = math.exp(-lat_ms / 155.0)
            conn_f = math.exp(-conn_ms / 220.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 7.5)
            q = (0.34 * sr + 0.42 * lat_f + 0.14 * conn_f + 0.10 * spd_f) * loss_surv * collapse_factor
        elif dl_mb > 15.0 and dur_min > 0.5:
            lat_f = math.exp(-lat_ms / 550.0)
            conn_f = math.exp(-conn_ms / 450.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 10.5)
            q = (0.28 * sr + 0.14 * lat_f + 0.08 * conn_f + 0.50 * spd_f) * loss_surv * collapse_factor
        else:
            lat_f = math.exp(-lat_ms / 310.0)
            conn_f = math.exp(-conn_ms / 260.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 9.0)
            q = (0.34 * sr + 0.28 * lat_f + 0.20 * conn_f + 0.18 * spd_f) * loss_surv * collapse_factor

        phys = 0.10 + 1.20 * max(0.0, min(1.0, q)) * fresh
        out[i] = 0.15 * float(y_teacher[i]) + 0.85 * phys
    return out


def independent_v3_eval_utility(X_raw: np.ndarray) -> np.ndarray:
    """INDEPENDENT evaluation utility (distinct math, NEVER used in training)."""
    n = len(X_raw)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = X_raw[i]
        succ, fail = max(0.0, r[0]), max(0.0, r[1])
        rel = (succ + 1.0) / (succ + fail + 2.0)
        conn_ms = max(1.0, math.expm1(max(0.0, r[2])))
        lat_ms = max(1.0, math.expm1(max(0.0, r[3])))
        dl_mb = max(0.0, math.expm1(max(0.0, r[8])))
        dl_kb = max(0.0, math.expm1(max(0.0, r[10])))
        h_dl_kb = max(0.0, math.expm1(max(0.0, r[11])))
        dur_min = max(0.0, math.expm1(max(0.0, r[12])))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, r[17]))
        closs = max(0.0, min(1.0, r[18]))
        port_f = int(round(r[22]))

        # Smooth logistic survival for loss (tolerant <0.5%, harsh >3%)
        surv = 1.0 / (1.0 + (loss / 0.035) ** 2.2) * (1.0 / (1.0 + (closs / 0.06) ** 1.8))
        stall_pen = 0.35 if ((h_dl_kb > 500 and dl_kb < 0.05 * h_dl_kb and dl_kb < 300) or (dl_mb < 0.03 and dur_min > 0.15 and dl_kb < 15)) else 1.0
        if is_udp and port_f in (1, 2, 3, 4, 5):
            lat_u = 1.0 / (1.0 + (lat_ms / 120.0) ** 2)
            spd_u = min(1.0, dl_kb / 1500.0) ** 0.5
            u = surv * stall_pen * (0.45 * lat_u + 0.35 * rel + 0.12 / (1.0 + conn_ms / 150.0) + 0.08 * spd_u)
        elif dl_mb > 15.0:
            lat_u = 1.0 / (1.0 + (lat_ms / 400.0) ** 2)
            spd_u = min(1.0, dl_kb / 40000.0) ** 0.4
            u = surv * stall_pen * (0.50 * spd_u + 0.30 * rel + 0.12 * lat_u + 0.08 / (1.0 + conn_ms / 300.0))
        else:
            lat_u = 1.0 / (1.0 + (lat_ms / 220.0) ** 2)
            spd_u = min(1.0, dl_kb / 10000.0) ** 0.45
            u = surv * stall_pen * (0.35 * rel + 0.32 * lat_u + 0.18 / (1.0 + conn_ms / 200.0) + 0.15 * spd_u)
        out[i] = u
    return out


def ndcg_at_k(preds: np.ndarray, true_rel: np.ndarray, k: int = 5) -> float:
    order = np.argsort(-preds)[:k]
    ideal = np.argsort(-true_rel)[:k]
    dcg = sum((true_rel[idx]) / math.log2(rank + 2) for rank, idx in enumerate(order))
    idcg = sum((true_rel[idx]) / math.log2(rank + 2) for rank, idx in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 1.0


def evaluate_model(name: str, preds: np.ndarray, y_eval: np.ndarray, groups: np.ndarray) -> dict:
    sp_e = float(spearmanr(preds, y_eval).statistic)
    kd_e = float(kendalltau(preds, y_eval).statistic)
    uniq = np.unique(groups)
    ndcgs, regrets = [], []
    pair_ok, pair_tot = 0, 0
    for g in uniq:
        m = groups == g
        p, e = preds[m], y_eval[m]
        ndcgs.append(ndcg_at_k(p, e, k=5))
        regrets.append(float(np.max(e) - e[int(np.argmax(p))]))
        for a in range(0, len(p), 4):
            for b in range(a + 1, min(len(p), a + 8)):
                if abs(e[a] - e[b]) > 0.05:
                    pair_tot += 1
                    if (p[a] - p[b]) * (e[a] - e[b]) > 0:
                        pair_ok += 1
    return {
        "model": name,
        "spearman_vs_eval": round(sp_e, 5),
        "kendall_vs_eval": round(kd_e, 5),
        "ndcg5_vs_eval": round(float(np.mean(ndcgs)), 5),
        "pairwise_acc_vs_eval": round(pair_ok / max(1, pair_tot), 4),
        "mean_regret_vs_eval": round(float(np.mean(regrets)), 5),
    }


def sensitivity_audit(booster: lgb.Booster, tf: TransformsBlock) -> dict:
    base = np.array([
        100.0, 1.0, math.log1p(30.0), math.log1p(45.0),
        math.log1p(0.5), math.log1p(5.0), math.log1p(200.0), math.log1p(250.0),
        math.log1p(5.0), math.log1p(50.0), math.log1p(15000.0), math.log1p(18000.0),
        math.log1p(2.0), math.log1p(3.0), math.log1p(60.0),
        0.0, 1.0, 0.0, 0.0,
        100.0, 10.0, 2.0, 100.0,
        -0.1, math.log1p(2.75), 1.0,
        42.0, 123.0, 4567.0, 15.0,
    ], dtype=np.float64)

    # Micro-loss (0% vs 0.4%) — should be gentle (<0.08 drop)
    r0 = base.copy()
    r_micro = base.copy()
    r_micro[17] = 0.004
    # Sustained loss (10%) — should drop sharply (>0.45 drop)
    r_high = base.copy()
    r_high[17], r_high[18] = 0.10, 0.08
    # 16KB silent stall vs healthy
    r_stall = base.copy()
    r_stall[8], r_stall[10], r_stall[11], r_stall[12] = math.log1p(0.018), math.log1p(3.0), math.log1p(18000.0), math.log1p(0.6)

    p = booster.predict(apply_transforms(np.vstack([r0, r_micro, r_high, r_stall]), tf))
    return {
        "healthy_score": round(float(p[0]), 4),
        "micro_loss_0_4pct_drop": round(float(p[0] - p[1]), 4),
        "sustained_loss_10pct_drop": round(float(p[0] - p[2]), 4),
        "cdn_16kb_stall_drop": round(float(p[0] - p[3]), 4),
        "stall_detected": bool(p[0] - p[3] > 0.25),
    }


def train_lgb(X_tr, y_tr, X_va, y_va, cfg: dict, seed: int, sample_weight=None) -> lgb.Booster:
    Xtr = X_tr.copy()
    Xva = X_va.copy()
    Xtr[:, HASH_INDICES] = 0.0
    Xva[:, HASH_INDICES] = 0.0
    params = {
        "objective": "huber",
        "metric": "l1",
        "learning_rate": cfg["lr"],
        "num_leaves": cfg["num_leaves"],
        "max_depth": cfg["max_depth"],
        "min_child_samples": cfg["min_child_samples"],
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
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


def mine_pairwise_hard_weights(preds: np.ndarray, y_true: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Two-signal Hard Example Mining: high absolute residual + pairwise rank inversion frequency."""
    abs_err = np.abs(preds - y_true)
    q80 = np.quantile(abs_err, 0.80)
    w = np.where(abs_err >= q80, 2.2, 1.0)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        p_g, y_g = preds[idx], y_true[idx]
        # Upweight samples involved in top-5 rank inversions within their group
        best_true = idx[int(np.argmax(y_g))]
        best_pred = idx[int(np.argmax(p_g))]
        if best_true != best_pred and (y_true[best_true] - y_true[best_pred]) > 0.06:
            w[best_true] = max(w[best_true], 3.0)
            w[best_pred] = max(w[best_pred], 3.0)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v2-lite", required=False, default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf = parse_transforms(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)

    # 1,200 disjoint groups x 40 = 48,000 samples (60/20/20)
    X_raw, groups = generate_v3_dataset(1200, 40, args.seed, ood_shift=False)
    X_tf = apply_transforms(X_raw, tf)
    y_teacher = teacher.predict(X_tf)
    y_v3 = target_v3_network_physics(X_raw, y_teacher)
    y_eval = independent_v3_eval_utility(X_raw)

    X_ood_raw, g_ood = generate_v3_dataset(200, 40, args.seed + 999, ood_shift=True)
    X_ood_tf = apply_transforms(X_ood_raw, tf)
    y_ood_eval = independent_v3_eval_utility(X_ood_raw)

    m_tr = groups < 720
    m_va = (groups >= 720) & (groups < 960)
    m_te = groups >= 960
    X_tr, X_va, X_te = X_tf[m_tr], X_tf[m_va], X_tf[m_te]
    g_tr, g_te = groups[m_tr], groups[m_te]

    # Round 1: train no-HEM baseline (also serves as explicit HEM ablation!)
    lite_cfg = {"n_estimators": 56, "max_depth": 5, "num_leaves": 19, "min_child_samples": 50, "lr": 0.08}
    b_no_hem = train_lgb(X_tr, y_v3[m_tr], X_va, y_v3[m_va], lite_cfg, args.seed, sample_weight=None)

    # Round 2: Pairwise-Aware Hard Example Mining
    hw = mine_pairwise_hard_weights(b_no_hem.predict(X_tr), y_v3[m_tr], g_tr)

    v3_specs = [
        ("v3_lite_no_hem", lite_cfg, None),
        ("v3_lite", lite_cfg, hw),
        ("v3_balanced", {"n_estimators": 88, "max_depth": 6, "num_leaves": 31, "min_child_samples": 45, "lr": 0.06}, hw),
        ("v3_quality", {"n_estimators": 140, "max_depth": 7, "num_leaves": 47, "min_child_samples": 40, "lr": 0.05}, hw),
    ]

    id_rows = [evaluate_model("original_teacher", y_teacher[m_te], y_eval[m_te], g_te)]
    ood_rows = [evaluate_model("original_teacher", teacher.predict(X_ood_tf), y_ood_eval, g_ood)]
    sens = {"original_teacher": sensitivity_audit(teacher, tf)}
    artifacts = {}
    boosters: Dict[str, lgb.Booster] = {}

    if args.v2_lite and os.path.exists(args.v2_lite):
        b_v2 = lgb.Booster(model_file=args.v2_lite)
        id_rows.append(evaluate_model("nextgen_v2_lite", b_v2.predict(X_te), y_eval[m_te], g_te))
        ood_rows.append(evaluate_model("nextgen_v2_lite", b_v2.predict(X_ood_tf), y_ood_eval, g_ood))
        sens["nextgen_v2_lite"] = sensitivity_audit(b_v2, tf)

    for mname, cfg, sw in v3_specs:
        b = train_lgb(X_tr, y_v3[m_tr], X_va, y_v3[m_va], cfg, args.seed, sample_weight=sw)
        out_path = os.path.join(args.out_dir, f"Model-{mname}.bin")
        save_with_transforms(b, out_path, tf)
        boosters[mname] = b
        r_id = evaluate_model(mname, b.predict(X_te), y_eval[m_te], g_te)
        r_id["file_bytes"] = os.path.getsize(out_path)
        r_id["trees"] = b.num_trees()
        id_rows.append(r_id)
        ood_rows.append(evaluate_model(mname, b.predict(X_ood_tf), y_ood_eval, g_ood))
        sens[mname] = sensitivity_audit(b, tf)
        artifacts[mname] = {
            "path": os.path.basename(out_path),
            "sha256": sha256_file(out_path),
            "bytes": r_id["file_bytes"],
            "trees": r_id["trees"],
        }

    # Export 100,000-vector IEEE 754 parity file
    N_PAR = 100000
    X_par_raw, _ = generate_v3_dataset(2500, 40, args.seed + 555, ood_shift=False)
    X_par_tf = apply_transforms(X_par_raw, tf)
    with open(os.path.join(args.out_dir, "parity_v3_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", N_PAR, 30))
        f.write(np.ascontiguousarray(X_par_raw, dtype="<f8").tobytes())
        for mname in ["v3_lite", "v3_balanced", "v3_quality"]:
            preds = np.ascontiguousarray(boosters[mname].predict(X_par_tf), dtype="<f8")
            f.write(preds.tobytes())

    with open(os.path.join(args.out_dir, "v3_report.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "id_evaluation": id_rows, "ood_evaluation": ood_rows, "sensitivity": sens, "artifacts": artifacts}, f, indent=2)

    with open(os.path.join(args.out_dir, "sha256sums.txt"), "w", encoding="utf-8") as f:
        for mname, meta in artifacts.items():
            f.write(f"{meta['sha256']}  {meta['path']}\n")

    print("NEXTGEN_V3_DONE")
    for r in id_rows:
        s = sens[r["model"]]
        print(f"{r['model']:<20} Sp_E={r['spearman_vs_eval']:.4f} NDCG5={r['ndcg5_vs_eval']:.4f} PairAcc={r['pairwise_acc_vs_eval']:.4f} Regret={r['mean_regret_vs_eval']:.4f} MicroDrop={s['micro_loss_0_4pct_drop']:.3f} Loss10Drop={s['sustained_loss_10pct_drop']:.3f} StallDrop={s['cdn_16kb_stall_drop']:.3f}")


if __name__ == "__main__":
    main()
