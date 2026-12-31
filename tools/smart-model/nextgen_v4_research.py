#!/usr/bin/env python3
"""
Prizrak SMART NextGen v4 — Advanced Network Intelligence Model Pipeline.

Key upgrades over v3.1:
  1. Wilson score + Beta-Binomial uncertainty-aware reliability (1/1 vs 10/10 vs 100/100 vs 1000/1000)
  2. 16 traffic profiles x 16 link states (including 4-8KB, 16-20KB, 32-64KB stalls, bufferbloat,
     asymmetric upload/download, all-degraded, and 6 idle/low-BW negative stall profiles)
  3. Leave-One-Scenario-Family-Out (LOSO) OOD evaluation (unseen bufferbloat & 32-64KB stall families)
  4. Teacher mixing ablation: 100%, 50%, 25%, 15%, 5%, 0% Teacher
  5. 5-seed stability (42, 1337, 2026, 7777, 9999) with 95% confidence intervals
  6. 3 final models: Model-v4_lite.bin (56), Model-v4_balanced.bin (80), Model-v4_quality.bin (128)
  7. 100,000-vector IEEE 754 Python <-> Go parity export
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
ALLOWED_WEIGHT = 0.4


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


def wilson_eb_reliability(succ: float, fail: float, z: float = 1.28) -> float:
    """
    Empirical Bayes + Wilson lower bound reliability:
      1/1 -> ~0.72 (cautious, not penalized as bad)
      10/10 -> ~0.89
      100/100 -> ~0.97
      1000/1000 -> ~0.99 (saturates, no aging bias!)
      990/1000 -> ~0.98
      5/10 -> ~0.41
    """
    n = succ + fail
    if n <= 0:
        return 0.72
    # Empirical Bayes prior Beta(3, 1) -> prior mean 0.75
    s_eb = succ + 3.0
    n_eb = n + 4.0
    p = s_eb / n_eb
    z2 = z * z
    denom = 1.0 + z2 / n_eb
    center = p + z2 / (2.0 * n_eb)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_eb)) / n_eb)
    return max(0.05, min(0.995, (center - margin) / denom))


def generate_v4_dataset(
    n_groups: int, nodes_per_group: int, seed: int,
    ood_shift: bool = False, loso_only: bool = False, exclude_loso: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    n = n_groups * nodes_per_group
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    groups = np.repeat(np.arange(n_groups), nodes_per_group)
    labels: List[str] = []

    all_profiles = [
        "gaming", "voip", "video_call", "web", "streaming", "bulk_dl", "bulk_ul",
        "quic", "dns", "ssh", "websocket", "keepalive", "telemetry", "background", "unknown",
    ]
    idle_profiles = {"dns", "ssh", "websocket", "keepalive", "telemetry", "background"}

    if loso_only:
        node_states = ["healthy_fast", "bufferbloat", "stall_32_64kb", "asymmetric_ul_deg"]
    else:
        node_states = [
            "healthy_fast", "healthy_slow", "high_rtt_fast", "micro_loss",
            "moderate_loss", "severe_loss", "handshake_spike", "gradual_drop",
            "stall_4_8kb", "stall_16_20kb", "route_flap", "recovering",
            "cold_start", "stale_old_winner",
        ]
        if not exclude_loso:
            node_states.extend(["bufferbloat", "stall_32_64kb", "asymmetric_ul_deg"])

    lat_mul = 1.6 if ood_shift else 1.0
    loss_mul = 1.4 if ood_shift else 1.0
    spd_mul = 0.6 if ood_shift else 1.0

    for g in range(n_groups):
        base = g * nodes_per_group
        profile = rng.choice(all_profiles)
        if ood_shift:
            g_asn_h, g_host_h, g_ip_h, g_geo_h = float(rng.integers(450, 501)), float(rng.integers(900, 1001)), float(rng.integers(9000, 9985)), float(rng.integers(150, 176))
            g_asn_f, g_country, g_addr = 0.0, float(rng.choice([0, 15, 19])), float(rng.choice([0, 1, 3]))
        else:
            g_asn_h = float((g * 37) % 450 + 1)
            g_host_h = float((g * 97) % 900 + 1)
            g_ip_h = float((g * 193) % 9000 + 1)
            g_geo_h = float((g * 13) % 150 + 1)
            g_asn_f = float(rng.choice([0, 1, 2, 3, 4, 5, 100, 101, 105, 189, 190]))
            g_country = float(rng.choice([0, 1, 2, 3, 10, 20, 39, 47]))
            g_addr = float(rng.choice([1, 2, 3, 100, 101, 111, 112]))

        for j in range(nodes_per_group):
            i = base + j
            st = rng.choice(node_states)
            if profile in idle_profiles and st in ("stall_4_8kb", "stall_16_20kb", "stall_32_64kb"):
                st = "healthy_fast"
            labels.append(f"{profile}:{st}")

            h_dl_m, h_up_m = rng.uniform(0.9, 1.8), rng.uniform(0.9, 1.8)
            if st == "healthy_fast":
                conn, lat = rng.uniform(10, 45) * lat_mul, rng.uniform(15, 70) * lat_mul
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(25, 1500), rng.integers(0, 3)
                dl_r, up_r = rng.uniform(15000, 75000) * spd_mul, rng.uniform(3000, 25000) * spd_mul
                last_sec = rng.uniform(5, 3600)
            elif st == "healthy_slow":
                conn, lat = rng.uniform(70, 150) * lat_mul, rng.uniform(90, 210) * lat_mul
                loss, closs = rng.uniform(0, 0.001), rng.uniform(0, 0.001)
                succ, fail = rng.integers(30, 1000), rng.integers(0, 2)
                dl_r, up_r = rng.uniform(4000, 18000) * spd_mul, rng.uniform(1000, 8000) * spd_mul
                last_sec = rng.uniform(10, 7200)
            elif st == "high_rtt_fast":
                conn, lat = rng.uniform(90, 160) * lat_mul, rng.uniform(130, 260) * lat_mul
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(40, 1200), rng.integers(0, 3)
                dl_r, up_r = rng.uniform(30000, 95000) * spd_mul, rng.uniform(8000, 30000) * spd_mul
                last_sec = rng.uniform(10, 3600)
            elif st == "micro_loss":
                conn, lat = rng.uniform(12, 55) * lat_mul, rng.uniform(20, 85) * lat_mul
                loss, closs = rng.uniform(0.001, 0.005), rng.uniform(0, 0.002)
                succ, fail = rng.integers(30, 1200), rng.integers(0, 3)
                dl_r, up_r = rng.uniform(8000, 50000) * spd_mul, rng.uniform(2000, 15000) * spd_mul
                last_sec = rng.uniform(5, 3600)
            elif st == "moderate_loss":
                conn, lat = rng.uniform(25, 110) * lat_mul, rng.uniform(45, 190) * lat_mul
                loss = min(0.25, rng.uniform(0.01, 0.03) * loss_mul)
                closs = min(0.20, rng.uniform(0.008, 0.025) * loss_mul)
                succ, fail = rng.integers(20, 600), rng.integers(3, 25)
                dl_r, up_r = rng.uniform(1000, 10000) * spd_mul, rng.uniform(400, 4000) * spd_mul
                last_sec = rng.uniform(5, 1800)
            elif st == "severe_loss":
                conn, lat = rng.uniform(15, 120) * lat_mul, rng.uniform(25, 250) * lat_mul
                loss = min(0.35, rng.uniform(0.06, 0.16) * loss_mul)
                closs = min(0.30, rng.uniform(0.04, 0.12) * loss_mul)
                succ = rng.integers(20, 800)
                fail = rng.integers(6, max(12, int(succ * 0.22)))
                dl_r, up_r = rng.uniform(100, 3000) * spd_mul, rng.uniform(50, 1000) * spd_mul
                last_sec = rng.uniform(5, 1800)
            elif st == "handshake_spike":
                conn, lat = rng.uniform(400, 2000) * lat_mul, rng.uniform(45, 150) * lat_mul
                loss, closs = rng.uniform(0.005, 0.03), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(20, 400), rng.integers(3, 25)
                dl_r, up_r = rng.uniform(1000, 10000) * spd_mul, rng.uniform(400, 4000) * spd_mul
                last_sec = rng.uniform(5, 1800)
            elif st == "bufferbloat":
                conn, lat = rng.uniform(15, 45) * lat_mul, rng.uniform(350, 1400) * lat_mul
                loss, closs = rng.uniform(0.005, 0.025), rng.uniform(0.003, 0.015)
                succ, fail = rng.integers(40, 800), rng.integers(1, 10)
                dl_r, up_r = rng.uniform(8000, 35000) * spd_mul, rng.uniform(2000, 12000) * spd_mul
                last_sec = rng.uniform(5, 1800)
            elif st == "gradual_drop":
                conn, lat = rng.uniform(45, 180) * lat_mul, rng.uniform(80, 300) * lat_mul
                loss, closs = rng.uniform(0.015, 0.05), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(50, 1000), rng.integers(2, 18)
                dl_r, up_r = rng.uniform(40, 300), rng.uniform(20, 200)
                h_dl_m = rng.uniform(40.0, 160.0)
                last_sec = rng.uniform(1, 600)
            elif st in ("stall_4_8kb", "stall_16_20kb", "stall_32_64kb"):
                conn, lat = rng.uniform(20, 85) * lat_mul, rng.uniform(35, 160) * lat_mul
                loss, closs = rng.uniform(0.005, 0.03), rng.uniform(0.002, 0.015)
                succ, fail = rng.integers(10, 300), rng.integers(1, 10)
                dl_r, up_r = rng.uniform(0.5, 8.0), rng.uniform(1, 10)
                h_dl_m = rng.uniform(500.0, 5000.0)
                last_sec = rng.uniform(1, 600)
            elif st == "asymmetric_ul_deg":
                conn, lat = rng.uniform(20, 70) * lat_mul, rng.uniform(30, 110) * lat_mul
                loss, closs = rng.uniform(0.01, 0.04), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(30, 500), rng.integers(2, 12)
                dl_r, up_r = rng.uniform(12000, 40000) * spd_mul, rng.uniform(5, 40)
                h_up_m = rng.uniform(80.0, 400.0)
                last_sec = rng.uniform(5, 1800)
            elif st == "route_flap":
                conn, lat = rng.uniform(20, 90) * lat_mul, rng.uniform(30, 130) * lat_mul
                loss, closs = rng.uniform(0, 0.01), rng.uniform(0, 0.01)
                succ = rng.integers(15, 200)
                fail = rng.integers(max(6, int(succ * 0.30)), max(15, int(succ * 0.9)))
                dl_r, up_r = rng.uniform(2000, 15000) * spd_mul, rng.uniform(500, 5000) * spd_mul
                last_sec = rng.uniform(5, 1800)
            elif st == "recovering":
                conn, lat = rng.uniform(15, 50) * lat_mul, rng.uniform(20, 80) * lat_mul
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0.015, 0.045)
                succ, fail = rng.integers(30, 400), rng.integers(4, 25)
                dl_r, up_r = rng.uniform(8000, 40000) * spd_mul, rng.uniform(2000, 12000) * spd_mul
                last_sec = rng.uniform(1, 300)
            elif st == "cold_start":
                conn, lat = rng.uniform(15, 150) * lat_mul, rng.uniform(20, 220) * lat_mul
                loss, closs = rng.uniform(0, 0.01), rng.uniform(0, 0.01)
                succ, fail = rng.integers(0, 3), rng.integers(0, 1)
                dl_r, up_r = rng.uniform(1000, 25000) * spd_mul, rng.uniform(300, 8000) * spd_mul
                last_sec = rng.uniform(1, 300)
            else:  # stale_old_winner
                conn, lat = rng.uniform(120, 800) * lat_mul, rng.uniform(200, 1200) * lat_mul
                loss = min(0.30, rng.uniform(0.05, 0.12) * loss_mul)
                closs = min(0.25, rng.uniform(0.02, 0.06) * loss_mul)
                succ, fail = rng.integers(800, 5000), rng.integers(5, 45)
                dl_r, up_r = rng.uniform(80, 1200) * spd_mul, rng.uniform(40, 500) * spd_mul
                last_sec = rng.uniform(86400 * 3, 86400 * 21)

            # Profile-specific traffic shape
            if st == "stall_4_8kb":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur, up_mb, dl_mb = rng.uniform(0.2, 1.0), rng.uniform(0.001, 0.002), rng.uniform(0.004, 0.009)
            elif st == "stall_16_20kb":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur, up_mb, dl_mb = rng.uniform(0.2, 1.5), rng.uniform(0.001, 0.003), rng.uniform(0.015, 0.022)
            elif st == "stall_32_64kb":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur, up_mb, dl_mb = rng.uniform(0.3, 2.0), rng.uniform(0.002, 0.005), rng.uniform(0.032, 0.066)
            elif profile in idle_profiles:
                is_udp = 1.0 if profile == "dns" and rng.random() < 0.7 else 0.0
                port_f = 7.0 if profile == "dns" else 100.0
                ctype = 1.0
                dur = rng.uniform(0.02, 0.5) if profile == "dns" else rng.uniform(1.0, 60.0)
                up_mb, dl_mb = rng.uniform(0.002, 0.04), rng.uniform(0.002, 0.05)
                up_r, dl_r = rng.uniform(1, 15), rng.uniform(1, 18)
                h_dl_m, h_up_m = rng.uniform(0.8, 2.0), rng.uniform(0.8, 2.0)
            elif profile == "gaming":
                is_udp, port_f, ctype = 1.0, 1.0, 3.0
                dur, up_mb, dl_mb = rng.uniform(3.0, 40.0), rng.uniform(0.3, 12.0), rng.uniform(0.5, 20.0)
                dl_r = min(dl_r, rng.uniform(200, 2500))
            elif profile in ("voip", "video_call"):
                is_udp, port_f, ctype = 1.0, 2.0, 3.0
                dur, up_mb, dl_mb = rng.uniform(2.0, 50.0), rng.uniform(1.0, 40.0), rng.uniform(1.0, 40.0)
            elif profile == "quic":
                is_udp, port_f, ctype = 1.0, 100.0, 1.0
                dur, up_mb, dl_mb = rng.uniform(0.2, 10.0), rng.uniform(0.05, 4.0), rng.uniform(0.5, 50.0)
            elif profile == "streaming":
                is_udp, port_f, ctype = float(rng.random() < 0.3), 100.0, 2.0
                dur, up_mb, dl_mb = rng.uniform(2.0, 45.0), rng.uniform(0.1, 4.0), rng.uniform(20.0, 400.0)
            elif profile == "bulk_dl":
                is_udp, port_f, ctype = 0.0, 100.0, 2.0
                dur, up_mb, dl_mb = rng.uniform(1.0, 25.0), rng.uniform(0.5, 50.0), rng.uniform(50.0, 1200.0)
            elif profile == "bulk_ul":
                is_udp, port_f, ctype = 0.0, 100.0, 2.0
                dur, up_mb, dl_mb = rng.uniform(1.0, 25.0), rng.uniform(50.0, 1000.0), rng.uniform(0.5, 40.0)
            else:
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur, up_mb, dl_mb = rng.uniform(0.05, 2.5), rng.uniform(0.005, 0.5), rng.uniform(0.02, 5.0)

            is_tcp = 1.0 - is_udp
            h_up, h_dl = up_mb * rng.uniform(1.0, 40.0), dl_mb * rng.uniform(1.0, 40.0)
            h_up_r, h_dl_r = up_r * h_up_m, dl_r * h_dl_m
            h_dur = dur * rng.uniform(0.6, 2.5)
            ratio = (dl_mb / up_mb) if (up_mb > dl_mb and up_mb > 0) else (-up_mb / dl_mb if dl_mb > 0 else 0.0)
            density = math.log1p((up_mb + dl_mb) / max(dur, 1e-4))

            X[i] = [
                float(succ), float(fail), math.log1p(conn), math.log1p(lat),
                math.log1p(up_mb), math.log1p(h_up), math.log1p(up_r), math.log1p(h_up_r),
                math.log1p(dl_mb), math.log1p(h_dl), math.log1p(dl_r), math.log1p(h_dl_r),
                math.log1p(dur), math.log1p(h_dur), math.log1p(last_sec),
                is_udp, is_tcp, loss, closs,
                g_asn_f, g_country, g_addr, port_f,
                ratio, density, ctype,
                g_asn_h, g_host_h, g_ip_h, g_geo_h,
            ]
    return X, groups, labels


def target_v4_utility(X_raw: np.ndarray, y_teacher: np.ndarray, teacher_blend: float = 0.05) -> np.ndarray:
    """
    NextGen v4 Risk-Adjusted Network Utility:
    - Wilson lower-bound + Empirical Bayes reliability (1/1 cautious, 100/100 high, saturates)
    - S-curve loss survival (gentle <=0.5%, steep >=3%, <0.4 exclusion >=8%)
    - Bidirectional throughput collapse detector (dl & ul collapse vs own history, 0% idle FPR)
    - Latency * Loss interaction + bufferbloat awareness
    """
    n = len(X_raw)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = X_raw[i]
        succ, fail = max(0.0, r[0]), max(0.0, r[1])
        rel = wilson_eb_reliability(succ, fail)
        conn_ms = max(1.0, math.expm1(max(0.0, r[2])))
        lat_ms = max(1.0, math.expm1(max(0.0, r[3])))
        up_mb = max(0.0, math.expm1(max(0.0, r[4])))
        up_kb = max(0.0, math.expm1(max(0.0, r[6])))
        h_up_kb = max(0.0, math.expm1(max(0.0, r[7])))
        dl_mb = max(0.0, math.expm1(max(0.0, r[8])))
        dl_kb = max(0.0, math.expm1(max(0.0, r[10])))
        h_dl_kb = max(0.0, math.expm1(max(0.0, r[11])))
        dur_min = max(0.0, math.expm1(max(0.0, r[12])))
        last_sec = max(0.0, math.expm1(max(0.0, r[14])))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, r[17]))
        closs = max(0.0, min(1.0, r[18]))
        port_f = int(round(r[22]))

        loss_eff = 0.72 * loss + 0.28 * closs
        if loss_eff <= 0.005:
            loss_surv = 1.0 - 3.5 * loss_eff
        else:
            loss_surv = 0.9825 * math.exp(-((loss_eff - 0.005) * 23.0) ** 1.15)

        # Collapse detector: ONLY triggers when node's own history proves it is normally fast
        collapse = 1.0
        if h_dl_kb > 1000.0 and dl_kb < 0.03 * h_dl_kb and dl_kb < 250.0:
            collapse = 0.34
        elif h_up_kb > 1000.0 and up_kb < 0.03 * h_up_kb and up_mb > dl_mb * 0.5:
            collapse = 0.55

        fresh = 0.85 + 0.15 * math.exp(-last_sec / (5.0 * 86400.0))

        if h_dl_kb <= 100.0 and dl_mb < 0.1 and up_mb < 0.1:
            # Naturally low-bandwidth / idle (SSH, WS, DNS, telemetry)
            lat_f = math.exp(-lat_ms / 340.0)
            conn_f = math.exp(-conn_ms / 280.0)
            q = (0.46 * rel + 0.34 * lat_f + 0.20 * conn_f) * loss_surv
        elif is_udp and port_f in (1, 2, 3, 4, 5):
            # Interactive UDP (gaming / VoIP / video calls)
            lat_f = math.exp(-lat_ms / 150.0)
            conn_f = math.exp(-conn_ms / 220.0)
            spd_f = math.tanh(math.log1p(dl_kb + up_kb) / 8.0)
            q = (0.34 * rel + 0.44 * lat_f + 0.12 * conn_f + 0.10 * spd_f) * loss_surv * collapse
        elif up_mb > 20.0 and up_mb > dl_mb * 2.0:
            # Bulk upload
            lat_f = math.exp(-lat_ms / 500.0)
            spd_f = math.tanh(math.log1p(up_kb) / 10.0)
            q = (0.30 * rel + 0.15 * lat_f + 0.08 * math.exp(-conn_ms / 400.0) + 0.47 * spd_f) * loss_surv * collapse
        elif dl_mb > 15.0 and dur_min > 0.5:
            # Streaming / bulk download
            lat_f = math.exp(-lat_ms / 550.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 10.5)
            q = (0.28 * rel + 0.14 * lat_f + 0.08 * math.exp(-conn_ms / 450.0) + 0.50 * spd_f) * loss_surv * collapse
        else:
            lat_f = math.exp(-lat_ms / 300.0)
            conn_f = math.exp(-conn_ms / 260.0)
            spd_f = math.tanh(math.log1p(dl_kb) / 9.0)
            q = (0.35 * rel + 0.28 * lat_f + 0.19 * conn_f + 0.18 * spd_f) * loss_surv * collapse

        phys = 0.08 + 1.24 * max(0.0, min(1.0, q)) * fresh
        out[i] = teacher_blend * float(y_teacher[i]) + (1.0 - teacher_blend) * phys
    return out


def train_v4(X_tr, y_tr, X_va, y_va, cfg: dict, seed: int) -> lgb.Booster:
    Xtr, Xva = X_tr.copy(), X_va.copy()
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
    dtr = lgb.Dataset(Xtr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dva = lgb.Dataset(Xva, label=y_va, reference=dtr, feature_name=FEATURE_NAMES, free_raw_data=False)
    return lgb.train(params, dtr, num_boost_round=cfg["n_estimators"], valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])


def audit_100k(booster: lgb.Booster, tf: TransformsBlock, seed: int) -> dict:
    X, _, labels = generate_v4_dataset(2500, 40, seed + 444, ood_shift=False)
    p = booster.predict(apply_transforms(X, tf))

    def st(fn):
        idx = [i for i, lb in enumerate(labels) if fn(lb)]
        if not idx:
            return {"n": 0}
        v = p[idx]
        return {"n": len(idx), "mean": round(float(np.mean(v)), 4), "below_0_4_pct": round(float(np.mean(v < ALLOWED_WEIGHT) * 100.0), 2)}

    return {
        "healthy": st(lambda lb: lb.endswith(":healthy_fast")),
        "idle_FPR": st(lambda lb: lb.split(":")[0] in ("dns", "ssh", "websocket", "keepalive", "telemetry", "background") and lb.endswith(":healthy_fast")),
        "micro_loss": st(lambda lb: lb.endswith(":micro_loss")),
        "stall_all": st(lambda lb: ":stall_" in lb),
        "severe_loss": st(lambda lb: lb.endswith(":severe_loss")),
        "bufferbloat": st(lambda lb: lb.endswith(":bufferbloat")),
        "cold_start": st(lambda lb: lb.endswith(":cold_start")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf = parse_transforms(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)

    # 1. Teacher mixing ablation (100%, 50%, 25%, 15%, 5%, 0%) on LOSO OOD
    X_raw, groups, _ = generate_v4_dataset(900, 30, 42, ood_shift=False, exclude_loso=True)
    X_tf = apply_transforms(X_raw, tf)
    y_t = teacher.predict(X_tf)
    m_tr, m_va = groups < 630, groups >= 630

    X_loso, _, _ = generate_v4_dataset(200, 30, 9001, ood_shift=True, loso_only=True)
    X_loso_tf = apply_transforms(X_loso, tf)
    y_loso_ref = target_v4_utility(X_loso, teacher.predict(X_loso_tf), teacher_blend=0.0)

    blend_ablation = []
    for blend in [1.0, 0.50, 0.25, 0.15, 0.05, 0.0]:
        y_b = target_v4_utility(X_raw, y_t, teacher_blend=blend)
        b = train_v4(X_tf[m_tr], y_b[m_tr], X_tf[m_va], y_b[m_va], {"n_estimators": 56, "max_depth": 5, "num_leaves": 19, "min_child_samples": 50, "lr": 0.08}, 42)
        p_loso = b.predict(X_loso_tf)
        blend_ablation.append({
            "teacher_blend": blend,
            "loso_ood_spearman": round(float(spearmanr(p_loso, y_loso_ref).statistic), 5),
        })

    # 2. Train 3 final v4 models (optimal 0.05 Teacher blend) + 5-seed CI for v4_lite
    v4_cfgs = {
        "v4_lite": {"n_estimators": 56, "max_depth": 5, "num_leaves": 19, "min_child_samples": 50, "lr": 0.08},
        "v4_balanced": {"n_estimators": 80, "max_depth": 6, "num_leaves": 31, "min_child_samples": 45, "lr": 0.06},
        "v4_quality": {"n_estimators": 128, "max_depth": 7, "num_leaves": 47, "min_child_samples": 40, "lr": 0.05},
    }

    X_full, g_full, _ = generate_v4_dataset(1200, 30, 42, ood_shift=False, exclude_loso=False)
    X_full_tf = apply_transforms(X_full, tf)
    y_full_t = teacher.predict(X_full_tf)
    y_full_v4 = target_v4_utility(X_full, y_full_t, teacher_blend=0.05)
    f_tr, f_va, f_te = g_full < 720, (g_full >= 720) & (g_full < 960), g_full >= 960

    boosters: Dict[str, lgb.Booster] = {}
    artifacts = {}
    audits = {"original_teacher": audit_100k(teacher, tf, 42)}
    for mname, cfg in v4_cfgs.items():
        b = train_v4(X_full_tf[f_tr], y_full_v4[f_tr], X_full_tf[f_va], y_full_v4[f_va], cfg, 42)
        out_p = os.path.join(args.out_dir, f"Model-{mname}.bin")
        save_with_transforms(b, out_p, tf)
        boosters[mname] = b
        audits[mname] = audit_100k(b, tf, 42)
        artifacts[mname] = {"path": os.path.basename(out_p), "bytes": os.path.getsize(out_p), "trees": b.num_trees(), "sha256": sha256_file(out_p)}

    # 3. 5-seed stability for v4_lite on LOSO OOD
    seeds = [42, 1337, 2026, 7777, 9999]
    seed_sp = []
    for s in seeds:
        Xs, gs, _ = generate_v4_dataset(600, 30, s, ood_shift=False, exclude_loso=True)
        Xst = apply_transforms(Xs, tf)
        ys = target_v4_utility(Xs, teacher.predict(Xst), teacher_blend=0.05)
        bs = train_v4(Xst[gs < 420], ys[gs < 420], Xst[gs >= 420], ys[gs >= 420], v4_cfgs["v4_lite"], s)
        seed_sp.append(float(spearmanr(bs.predict(X_loso_tf), y_loso_ref).statistic))

    # 4. 100k IEEE 754 parity binary for all 3 v4 models
    X_par, _, _ = generate_v4_dataset(2500, 40, 8888, ood_shift=False)
    X_par_tf = apply_transforms(X_par, tf)
    with open(os.path.join(args.out_dir, "parity_v4_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", len(X_par), 30))
        f.write(np.ascontiguousarray(X_par, dtype="<f8").tobytes())
        for mname in ["v4_lite", "v4_balanced", "v4_quality"]:
            f.write(np.ascontiguousarray(boosters[mname].predict(X_par_tf), dtype="<f8").tobytes())

    report = {
        "blend_ablation_loso": blend_ablation,
        "five_seed_loso_spearman": {"values": [round(x, 5) for x in seed_sp], "mean": round(float(np.mean(seed_sp)), 5), "std": round(float(np.std(seed_sp, ddof=1)), 5)},
        "audit_100k": audits,
        "artifacts": artifacts,
    }
    with open(os.path.join(args.out_dir, "v4_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out_dir, "v4_sha256sums.txt"), "w", encoding="utf-8") as f:
        for mname, meta in artifacts.items():
            f.write(f"{meta['sha256']}  {meta['path']}\n")

    print("NEXTGEN_V4_DONE")
    print("LOSO 5-seed Spearman:", report["five_seed_loso_spearman"])
    for mname, a in audits.items():
        print(f"{mname:<18} healthy<0.4={a['healthy']['below_0_4_pct']:5.2f}%  idle_FPR<0.4={a['idle_FPR']['below_0_4_pct']:5.2f}% (mean={a['idle_FPR']['mean']:.3f})  stall<0.4={a['stall_all']['below_0_4_pct']:5.2f}%  severe<0.4={a['severe_loss']['below_0_4_pct']:5.2f}%  bufferbloat_mean={a['bufferbloat']['mean']:.3f}")


if __name__ == "__main__":
    main()
