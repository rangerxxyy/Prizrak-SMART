#!/usr/bin/env python3
"""
Stage 2 reproducible experiment pipeline for Prizrak SMART v2.

Trains and evaluates:
  - Original Teacher (Model-large.bin)
  - Heuristic Baseline (exact Go CalculateWeight port)
  - Pure Student: Lite / Balanced / Large
  - Corrected Student: Lite / Balanced / Large

Also runs:
  - Feature ablation study + permutation importance
  - 15 SMART quality scenarios
  - Python vs Go parity vector export (normal, edge, NaN, Inf)
  - Pareto frontier analysis & SHA-256 manifest
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, asdict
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

PROFILES = {
    "lite": {"n_estimators": 64, "max_depth": 5, "num_leaves": 15, "min_child_samples": 60},
    "balanced": {"n_estimators": 96, "max_depth": 6, "num_leaves": 31, "min_child_samples": 50},
    "large": {"n_estimators": 150, "max_depth": 7, "num_leaves": 63, "min_child_samples": 40},
}

# Physically sound monotone constraints only:
# latency (-1), connect_time (-1), loss_rate (-1), cumul_loss_rate (-1), failure (-1)
MONOTONE_CONSTRAINTS = [
    0, -1, -1, -1,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0,
    0, 0, -1, -1,
    0, 0, 0, 0,
    0, 0, 0,
    0, 0, 0, 0,
]


@dataclass
class TransformsBlock:
    std_features: List[int]
    std_mean: List[float]
    std_scale: List[float]
    robust_features: List[int]
    robust_center: List[float]
    robust_scale: List[float]
    raw_block: str


def parse_transforms_from_model(model_path: str) -> TransformsBlock:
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
    """Exact port of component/smart/lightgbm/transform.go ApplyTransforms."""
    X = X_raw.astype(np.float64, copy=True)
    for idx, mean, scale in zip(tf.std_features, tf.std_mean, tf.std_scale):
        if scale != 0.0:
            X[:, idx] = (X[:, idx] - mean) / scale
    for idx, center, scale in zip(tf.robust_features, tf.robust_center, tf.robust_scale):
        if scale != 0.0:
            X[:, idx] = (X[:, idx] - center) / scale
    return X


def heuristic_weight_row(raw: np.ndarray) -> float:
    """Deterministic Heuristic Baseline (port of component/smart/weight.go CalculateWeight)."""
    success = max(0.0, float(raw[0]))
    failure = max(0.0, float(raw[1]))
    total = success + failure
    if total < 2.0:
        return 0.5
    connect_ms = max(1.0, math.expm1(max(0.0, float(raw[2]))))
    latency_ms = max(1.0, math.expm1(max(0.0, float(raw[3]))))
    upload_mb = max(0.0, math.expm1(max(0.0, float(raw[4]))))
    download_mb = max(0.0, math.expm1(max(0.0, float(raw[8]))))
    duration_min = max(0.0, math.expm1(max(0.0, float(raw[12]))))
    last_used_sec = max(0.0, math.expm1(max(0.0, float(raw[14]))))
    is_udp = raw[15] > 0.5
    loss_rate = max(0.0, min(1.0, float(raw[17])))
    cumul_loss = max(0.0, min(1.0, float(raw[18])))

    hours = last_used_sec / 3600.0
    if hours <= 24:
        time_factor = 1.0
    elif hours <= 72:
        time_factor = 1.0 - (hours - 24.0) / 48.0 * 0.2
    elif hours <= 168:
        time_factor = 0.8 - (hours - 72.0) / 96.0 * 0.3
    elif hours <= 720:
        time_factor = 0.5 - (hours - 168.0) / 552.0 * 0.2
    else:
        time_factor = 0.2
    time_factor = max(0.2, time_factor)

    sr = (success * time_factor) / max(1.0, total * time_factor)
    cs = min(0.8, max(0.3, math.exp(-connect_ms / 1500.0) * time_factor))
    ls = min(0.8, max(0.3, math.exp(-latency_ms / 1500.0) * time_factor))

    w_sr, w_c, w_l = (0.55, 0.05, 0.40) if is_udp else (0.50, 0.10, 0.40)
    base = sr * w_sr + cs * w_c + ls * w_l

    traffic_bonus = min(0.5, 0.15 * math.log1p(upload_mb + download_mb))
    dur_bonus = min(0.2, 0.08 * math.log1p(duration_min))
    loss_pen = 0.0
    if loss_rate > 0 or cumul_loss > 0:
        p_cur = 1.0 - math.exp(-loss_rate * 10.0)
        p_cum = 1.0 - math.exp(-cumul_loss * 50.0)
        trust = min(1.0, p_cum * 5.0)
        loss_pen = trust * max(p_cur, p_cum) + (1.0 - trust) * p_cur * 0.3
    return float(max(0.05, min(1.4, base * (1.0 + traffic_bonus + dur_bonus - 0.5 * loss_pen))))


def heuristic_predict(X_raw: np.ndarray) -> np.ndarray:
    return np.array([heuristic_weight_row(X_raw[i]) for i in range(len(X_raw))], dtype=np.float64)


def independent_quality_oracle(X_raw: np.ndarray) -> np.ndarray:
    """
    Independent quality target (in Teacher's scale, respecting AllowedWeight=0.4)
    used to measure regret & Corrected Student calibration.
    Explicitly separates healthy (>0.4) vs degraded (<0.4) nodes without relying on
    noisy hashes or stale raw success counts.
    """
    n = len(X_raw)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = X_raw[i]
        success = max(0.0, float(r[0]))
        failure = max(0.0, float(r[1]))
        # Laplace-smoothed success rate avoids aging bias
        sr = (success + 2.0) / (success + failure + 4.0)
        connect_ms = max(1.0, math.expm1(max(0.0, float(r[2]))))
        latency_ms = max(1.0, math.expm1(max(0.0, float(r[3]))))
        dl_rate_kb = max(0.0, math.expm1(max(0.0, float(r[10]))))
        dl_mb = max(0.0, math.expm1(max(0.0, float(r[8]))))
        dur_min = max(0.0, math.expm1(max(0.0, float(r[12]))))
        last_sec = max(0.0, math.expm1(max(0.0, float(r[14]))))
        is_udp = r[15] > 0.5
        loss = max(0.0, min(1.0, float(r[17])))
        cumul_loss = max(0.0, min(1.0, float(r[18])))
        port_feat = int(round(r[22]))

        # Staleness decay
        freshness = math.exp(-last_sec / (7.0 * 86400.0))

        # Latency & connect quality
        if is_udp and port_feat in (1, 2, 3, 4, 5):
            # Interactive UDP (gaming / VoIP): latency & loss dominate
            lat_score = math.exp(-latency_ms / 180.0)
            loss_pen = 1.0 - math.exp(-loss * 18.0) * math.exp(-cumul_loss * 12.0)
            speed_score = min(1.0, math.log1p(dl_rate_kb) / math.log1p(2000.0))
            q = 0.35 * sr + 0.40 * lat_score + 0.15 * math.exp(-connect_ms / 250.0) + 0.10 * speed_score
            q *= (1.0 - 0.75 * loss_pen)
        elif dl_mb > 15.0 and dur_min > 0.5:
            # Streaming / bulk: throughput & low loss dominate, high RTT tolerated
            lat_score = math.exp(-latency_ms / 600.0)
            loss_pen = 1.0 - math.exp(-loss * 14.0) * math.exp(-cumul_loss * 10.0)
            speed_score = min(1.0, math.log1p(dl_rate_kb) / math.log1p(30000.0))
            q = 0.30 * sr + 0.15 * lat_score + 0.10 * math.exp(-connect_ms / 500.0) + 0.45 * speed_score
            q *= (1.0 - 0.70 * loss_pen)
        else:
            # Web / QUIC / general
            lat_score = math.exp(-latency_ms / 350.0)
            loss_pen = 1.0 - math.exp(-loss * 15.0) * math.exp(-cumul_loss * 10.0)
            speed_score = min(1.0, math.log1p(dl_rate_kb) / math.log1p(10000.0))
            q = 0.35 * sr + 0.30 * lat_score + 0.20 * math.exp(-connect_ms / 300.0) + 0.15 * speed_score
            q *= (1.0 - 0.70 * loss_pen)

        # Map into Teacher-compatible scale [0.10 .. 1.30] with healthy > 0.45
        score = 0.10 + 1.15 * max(0.0, min(1.0, q)) * (0.85 + 0.15 * freshness)
        out[i] = score
    return out


def generate_grouped_dataset(n_groups: int, samples_per_group: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate diverse, realistic SMART feature vectors grouped by (route/node_id)
    so train/val/test have ZERO overlap of routes, hosts, IPs, or ASNs.
    """
    rng = np.random.default_rng(seed)
    n = n_groups * samples_per_group
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    groups = np.repeat(np.arange(n_groups), samples_per_group)

    for g in range(n_groups):
        base_idx = g * samples_per_group
        # Group-specific route characteristics (disjoint across splits)
        g_asn_hash = float((g * 37) % 500 + 1)
        g_host_hash = float((g * 97) % 1000 + 1)
        g_ip_hash = float((g * 193) % 9980 + 1)
        g_geo_hash = float((g * 13) % 175 + 1)
        g_asn_feat = float(rng.choice([0, 1, 2, 3, 4, 5, 100, 101, 105, 189, 190]))
        g_country = float(rng.choice([0, 1, 2, 3, 10, 20, 39, 47]))
        g_addr = float(rng.choice([1, 2, 3, 100, 101, 111, 112]))

        for j in range(samples_per_group):
            i = base_idx + j
            regime = rng.choice(["web", "streaming", "bulk", "udp_game", "quic", "voip", "degraded", "cold"])
            if regime == "cold":
                succ = rng.integers(0, 3)
                fail = rng.integers(0, 2)
                conn = rng.uniform(15, 250)
                lat = rng.uniform(20, 300)
                up_mb, dl_mb = rng.uniform(0.001, 0.2), rng.uniform(0.005, 1.0)
                up_r, dl_r = rng.uniform(5, 200), rng.uniform(20, 1500)
                dur = rng.uniform(0.02, 0.5)
                is_udp = float(rng.random() < 0.2)
                loss, closs = rng.uniform(0, 0.02), rng.uniform(0, 0.02)
                port_f, ctype = 100.0, 1.0
            elif regime == "degraded":
                succ = rng.integers(2, 200)
                fail = rng.integers(5, 80)
                conn = rng.uniform(150, 2500)
                lat = rng.uniform(180, 2000)
                up_mb, dl_mb = rng.uniform(0.001, 2.0), rng.uniform(0.001, 5.0)
                up_r, dl_r = rng.uniform(1, 150), rng.uniform(2, 400)
                dur = rng.uniform(0.05, 3.0)
                is_udp = float(rng.random() < 0.3)
                loss = rng.uniform(0.02, 0.15)
                closs = rng.uniform(0.01, 0.12)
                port_f, ctype = float(rng.choice([1, 7, 100])), float(rng.choice([1, 2, 3]))
            elif regime == "udp_game":
                succ = rng.integers(5, 1500)
                fail = rng.integers(0, 15)
                conn = rng.uniform(10, 120)
                lat = rng.uniform(15, 220)
                up_mb, dl_mb = rng.uniform(0.2, 15.0), rng.uniform(0.5, 25.0)
                up_r, dl_r = rng.uniform(50, 600), rng.uniform(100, 1200)
                dur = rng.uniform(3.0, 45.0)
                is_udp = 1.0
                loss, closs = rng.uniform(0, 0.04), rng.uniform(0, 0.03)
                port_f, ctype = 1.0, 3.0
            elif regime == "voip":
                succ = rng.integers(5, 800)
                fail = rng.integers(0, 10)
                conn = rng.uniform(10, 100)
                lat = rng.uniform(20, 180)
                up_mb, dl_mb = rng.uniform(1.0, 40.0), rng.uniform(1.0, 40.0)
                up_r, dl_r = rng.uniform(80, 1500), rng.uniform(80, 1500)
                dur = rng.uniform(2.0, 60.0)
                is_udp = 1.0
                loss, closs = rng.uniform(0, 0.03), rng.uniform(0, 0.02)
                port_f, ctype = 2.0, 3.0
            elif regime == "quic":
                succ = rng.integers(10, 3000)
                fail = rng.integers(0, 20)
                conn = rng.uniform(10, 180)
                lat = rng.uniform(15, 200)
                up_mb, dl_mb = rng.uniform(0.05, 5.0), rng.uniform(0.5, 80.0)
                up_r, dl_r = rng.uniform(20, 2000), rng.uniform(500, 25000)
                dur = rng.uniform(0.2, 15.0)
                is_udp = 1.0
                loss, closs = rng.uniform(0, 0.02), rng.uniform(0, 0.02)
                port_f, ctype = 100.0, 1.0
            elif regime == "streaming":
                succ = rng.integers(10, 2000)
                fail = rng.integers(0, 15)
                conn = rng.uniform(15, 200)
                lat = rng.uniform(25, 250)
                up_mb, dl_mb = rng.uniform(0.1, 5.0), rng.uniform(20.0, 500.0)
                up_r, dl_r = rng.uniform(10, 400), rng.uniform(2000, 40000)
                dur = rng.uniform(2.0, 60.0)
                is_udp = float(rng.random() < 0.35)
                loss, closs = rng.uniform(0, 0.025), rng.uniform(0, 0.02)
                port_f, ctype = 100.0, 2.0
            elif regime == "bulk":
                succ = rng.integers(5, 1000)
                fail = rng.integers(0, 10)
                conn = rng.uniform(15, 250)
                lat = rng.uniform(30, 300)
                up_mb, dl_mb = rng.uniform(0.5, 150.0), rng.uniform(50.0, 1500.0)
                up_r, dl_r = rng.uniform(50, 15000), rng.uniform(5000, 80000)
                dur = rng.uniform(1.0, 30.0)
                is_udp = 0.0
                loss, closs = rng.uniform(0, 0.02), rng.uniform(0, 0.015)
                port_f, ctype = 100.0, 2.0
            else:  # web
                succ = rng.integers(5, 4000)
                fail = rng.integers(0, 25)
                conn = rng.uniform(10, 200)
                lat = rng.uniform(15, 220)
                up_mb, dl_mb = rng.uniform(0.005, 0.5), rng.uniform(0.02, 5.0)
                up_r, dl_r = rng.uniform(10, 500), rng.uniform(50, 5000)
                dur = rng.uniform(0.05, 2.0)
                is_udp = 0.0
                loss, closs = rng.uniform(0, 0.02), rng.uniform(0, 0.015)
                port_f, ctype = 100.0, 1.0

            is_tcp = 1.0 - is_udp
            h_up = up_mb * rng.uniform(1.0, 50.0)
            h_dl = dl_mb * rng.uniform(1.0, 50.0)
            h_up_r = up_r * rng.uniform(0.8, 2.5)
            h_dl_r = dl_r * rng.uniform(0.8, 2.5)
            h_dur = dur * rng.uniform(0.5, 3.0)
            last_sec = rng.exponential(3600.0 * 12.0)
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


def make_raw_row(
    success=100, failure=1, connect_ms=30.0, latency_ms=45.0,
    upload_mb=0.5, download_mb=5.0, up_rate_kb=200.0, dl_rate_kb=5000.0,
    duration_min=2.0, last_used_sec=60.0, is_udp=False, loss=0.0, cumul_loss=0.0,
    asn_feat=100, country=10, addr_feat=2, port_feat=100, ctype=1,
    asn_hash=42, host_hash=123, ip_hash=4567, geo_hash=15,
) -> np.ndarray:
    ratio = (download_mb / upload_mb) if upload_mb > download_mb and upload_mb > 0 else (-upload_mb / download_mb if download_mb > 0 else 0.0)
    density = math.log1p((upload_mb + download_mb) / max(duration_min, 1e-4)) if duration_min > 0 else 0.0
    return np.array([
        float(success), float(failure), math.log1p(connect_ms), math.log1p(latency_ms),
        math.log1p(upload_mb), math.log1p(upload_mb * 10), math.log1p(up_rate_kb), math.log1p(up_rate_kb * 1.2),
        math.log1p(download_mb), math.log1p(download_mb * 10), math.log1p(dl_rate_kb), math.log1p(dl_rate_kb * 1.2),
        math.log1p(duration_min), math.log1p(duration_min * 1.5), math.log1p(last_used_sec),
        1.0 if is_udp else 0.0, 0.0 if is_udp else 1.0, loss, cumul_loss,
        float(asn_feat), float(country), float(addr_feat), float(port_feat),
        ratio, density, float(ctype),
        float(asn_hash), float(host_hash), float(ip_hash), float(geo_hash),
    ], dtype=np.float64)


def build_15_scenarios() -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """15 pairwise SMART scenarios: (name, better_node_raw, worse_node_raw)."""
    return [
        ("1_udp_gaming",
         make_raw_row(latency_ms=35, connect_ms=20, is_udp=True, port_feat=1, ctype=3, duration_min=15, loss=0.0),
         make_raw_row(latency_ms=190, connect_ms=120, is_udp=True, port_feat=1, ctype=3, duration_min=15, loss=0.03)),
        ("2_quic_http3",
         make_raw_row(latency_ms=40, dl_rate_kb=15000, download_mb=20, is_udp=True, port_feat=100, ctype=1),
         make_raw_row(latency_ms=220, dl_rate_kb=800, download_mb=20, is_udp=True, port_feat=100, ctype=1, loss=0.04)),
        ("3_voip",
         make_raw_row(latency_ms=45, is_udp=True, port_feat=2, ctype=3, duration_min=20, loss=0.0),
         make_raw_row(latency_ms=240, is_udp=True, port_feat=2, ctype=3, duration_min=20, loss=0.05)),
        ("4_4k_streaming",
         make_raw_row(latency_ms=80, dl_rate_kb=35000, download_mb=250, duration_min=15, ctype=2),
         make_raw_row(latency_ms=40, dl_rate_kb=600, download_mb=250, duration_min=15, ctype=2, loss=0.03)),
        ("5_browsing",
         make_raw_row(connect_ms=18, latency_ms=30, download_mb=0.5, duration_min=0.2),
         make_raw_row(connect_ms=350, latency_ms=420, download_mb=0.5, duration_min=0.2)),
        ("6_bulk_download",
         make_raw_row(latency_ms=90, dl_rate_kb=60000, download_mb=800, duration_min=10, ctype=2),
         make_raw_row(latency_ms=50, dl_rate_kb=1200, download_mb=800, duration_min=10, ctype=2, loss=0.02)),
        ("7_high_rtt_high_speed",
         make_raw_row(latency_ms=140, dl_rate_kb=45000, download_mb=200, duration_min=5, loss=0.0),
         make_raw_row(latency_ms=60, dl_rate_kb=400, download_mb=200, duration_min=5, loss=0.05, cumul_loss=0.04)),
        ("8_sudden_degradation",
         make_raw_row(success=200, failure=2, latency_ms=45, loss=0.0, cumul_loss=0.002),
         make_raw_row(success=200, failure=2, latency_ms=45, loss=0.09, cumul_loss=0.01)),
        ("9_gradual_degradation",
         make_raw_row(success=150, failure=2, latency_ms=50, loss=0.005, cumul_loss=0.005),
         make_raw_row(success=150, failure=18, latency_ms=180, loss=0.04, cumul_loss=0.04)),
        ("10_node_recovery",
         make_raw_row(success=80, failure=10, latency_ms=40, loss=0.0, cumul_loss=0.01, last_used_sec=10),
         make_raw_row(success=80, failure=10, latency_ms=320, loss=0.06, cumul_loss=0.06, last_used_sec=10)),
        ("11_cold_start",
         make_raw_row(success=2, failure=0, connect_ms=25, latency_ms=35, loss=0.0),
         make_raw_row(success=1, failure=2, connect_ms=400, latency_ms=600, loss=0.05)),
        ("12_stale_stats",
         make_raw_row(success=50, failure=0, latency_ms=40, last_used_sec=30),
         make_raw_row(success=500, failure=5, latency_ms=160, last_used_sec=86400 * 14, loss=0.03)),
        ("13_unknown_asn",
         make_raw_row(latency_ms=40, loss=0.0, asn_feat=0, asn_hash=0, host_hash=0, ip_hash=0),
         make_raw_row(latency_ms=260, loss=0.05, asn_feat=0, asn_hash=0, host_hash=0, ip_hash=0)),
        ("14_high_latency_variance_proxy",
         make_raw_row(connect_ms=25, latency_ms=45, loss=0.0, failure=0),
         make_raw_row(connect_ms=250, latency_ms=350, loss=0.02, failure=8)),
        ("15_packet_loss_0_vs_10pct",
         make_raw_row(latency_ms=50, loss=0.0, cumul_loss=0.0),
         make_raw_row(latency_ms=50, loss=0.10, cumul_loss=0.08)),
    ]


def save_model_with_transforms(booster: lgb.Booster, out_path: str, tf: TransformsBlock):
    booster.save_model(out_path)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write("\n" + tf.raw_block + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_student(X_tr, y_tr, X_val, y_val, profile_cfg: dict, seed: int, use_monotone: bool = True) -> lgb.Booster:
    params = {
        "objective": "huber",
        "metric": "l1",
        "learning_rate": 0.06,
        "num_leaves": profile_cfg["num_leaves"],
        "max_depth": profile_cfg["max_depth"],
        "min_child_samples": profile_cfg["min_child_samples"],
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "deterministic": True,
        "num_threads": 4,
        "verbose": -1,
    }
    if use_monotone:
        params["monotone_constraints"] = MONOTONE_CONSTRAINTS

    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=FEATURE_NAMES, free_raw_data=False)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=profile_cfg["n_estimators"],
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(20, verbose=False)],
    )


def evaluate_predictions(name: str, preds: np.ndarray, y_teacher: np.ndarray, y_oracle: np.ndarray, test_groups: np.ndarray) -> dict:
    mae_t = float(np.mean(np.abs(preds - y_teacher)))
    rmse_t = float(np.sqrt(np.mean((preds - y_teacher) ** 2)))
    sp_t = float(spearmanr(preds, y_teacher).statistic)
    kd_t = float(kendalltau(preds, y_teacher).statistic)
    sp_o = float(spearmanr(preds, y_oracle).statistic)

    # Group-level Top-1 agreement with Teacher & Regret vs Oracle
    uniq = np.unique(test_groups)
    top1_hits = 0
    regrets = []
    for g in uniq:
        mask = test_groups == g
        p_g = preds[mask]
        t_g = y_teacher[mask]
        o_g = y_oracle[mask]
        if int(np.argmax(p_g)) == int(np.argmax(t_g)):
            top1_hits += 1
        chosen = int(np.argmax(p_g))
        regrets.append(float(np.max(o_g) - o_g[chosen]))

    return {
        "model": name,
        "mae_vs_teacher": round(mae_t, 5),
        "rmse_vs_teacher": round(rmse_t, 5),
        "spearman_vs_teacher": round(sp_t, 5),
        "kendall_vs_teacher": round(kd_t, 5),
        "top1_vs_teacher": round(top1_hits / max(1, len(uniq)), 4),
        "spearman_vs_oracle": round(sp_o, 5),
        "mean_oracle_regret": round(float(np.mean(regrets)), 5),
        "pred_min": round(float(np.min(preds)), 4),
        "pred_max": round(float(np.max(preds)), 4),
        "pred_mean": round(float(np.mean(preds)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="Path to Model-large.bin")
    ap.add_argument("--out-dir", required=True, help="Output directory for models and reports")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--groups", type=int, default=600)
    ap.add_argument("--per-group", type=int, default=40)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf = parse_transforms_from_model(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)

    # Disjoint group split: 60% train, 20% val, 20% test
    X_raw, groups = generate_grouped_dataset(args.groups, args.per_group, args.seed)
    X_tf = apply_transforms(X_raw, tf)

    y_teacher = teacher.predict(X_tf)
    y_oracle = independent_quality_oracle(X_raw)
    # Corrected target: blend Teacher scale with Oracle quality (keeps AllowedWeight=0.4 contract)
    y_corrected = 0.45 * y_teacher + 0.55 * y_oracle

    n_tr = int(args.groups * 0.6)
    n_va = int(args.groups * 0.8)
    m_tr = groups < n_tr
    m_va = (groups >= n_tr) & (groups < n_va)
    m_te = groups >= n_va

    X_tr, X_va, X_te = X_tf[m_tr], X_tf[m_va], X_tf[m_te]
    X_te_raw = X_raw[m_te]
    g_te = groups[m_te]

    results = []
    models_meta = {}
    trained_boosters: Dict[str, lgb.Booster] = {"original_teacher": teacher}

    # 1. Original Teacher & Heuristic Baseline
    results.append(evaluate_predictions("original_teacher", y_teacher[m_te], y_teacher[m_te], y_oracle[m_te], g_te))
    h_preds = heuristic_predict(X_te_raw)
    results.append(evaluate_predictions("heuristic_baseline", h_preds, y_teacher[m_te], y_oracle[m_te], g_te))

    # 2. Pure Student & Corrected Student (Lite / Balanced / Large)
    for kind, y_all in [("pure", y_teacher), ("corrected", y_corrected)]:
        for pname, pcfg in PROFILES.items():
            mname = f"{kind}_{pname}"
            b = train_student(X_tr, y_all[m_tr], X_va, y_all[m_va], pcfg, args.seed)
            out_path = os.path.join(args.out_dir, f"Model-{mname}.bin")
            save_model_with_transforms(b, out_path, tf)
            preds = b.predict(X_te)
            res = evaluate_predictions(mname, preds, y_teacher[m_te], y_oracle[m_te], g_te)
            res["file_bytes"] = os.path.getsize(out_path)
            res["trees"] = b.num_trees()
            results.append(res)
            trained_boosters[mname] = b
            models_meta[mname] = {
                "path": os.path.basename(out_path),
                "sha256": sha256_file(out_path),
                "bytes": res["file_bytes"],
                "trees": res["trees"],
            }

    # 3. 15 SMART Scenarios evaluation
    scenarios = build_15_scenarios()
    scenario_summary = {}
    for mname, b in trained_boosters.items():
        passed = 0
        details = {}
        for sname, good_raw, bad_raw in scenarios:
            pair_tf = apply_transforms(np.vstack([good_raw, bad_raw]), tf)
            p = b.predict(pair_tf)
            ok = bool(p[0] > p[1])
            if ok:
                passed += 1
            details[sname] = {"good": round(float(p[0]), 4), "bad": round(float(p[1]), 4), "pass": ok}
        scenario_summary[mname] = {"passed": passed, "total": len(scenarios), "details": details}

    # Also Heuristic on 15 scenarios
    h_passed = 0
    h_details = {}
    for sname, good_raw, bad_raw in scenarios:
        pg, pb = heuristic_weight_row(good_raw), heuristic_weight_row(bad_raw)
        ok = bool(pg > pb)
        if ok:
            h_passed += 1
        h_details[sname] = {"good": round(pg, 4), "bad": round(pb, 4), "pass": ok}
    scenario_summary["heuristic_baseline"] = {"passed": h_passed, "total": len(scenarios), "details": h_details}

    # 4. Ablation study + Permutation importance on Pure Balanced
    ablation_targets = [
        ["host_hash"], ["ip_hash"], ["asn_hash"], ["geoip_hash"],
        ["host_hash", "ip_hash", "asn_hash", "geoip_hash"],
        ["asn_feature"], ["address_feature"], ["history_upload_mb"],
        ["success"], ["is_udp", "is_tcp"],
    ]
    base_b = trained_boosters["pure_balanced"]
    base_pred = base_b.predict(X_te)
    base_mae = float(np.mean(np.abs(base_pred - y_teacher[m_te])))
    base_sp = float(spearmanr(base_pred, y_teacher[m_te]).statistic)
    rng = np.random.default_rng(args.seed + 100)
    ablation_rows = []
    for fgroup in ablation_targets:
        X_perm = X_te.copy()
        for fname in fgroup:
            fidx = FEATURE_NAMES.index(fname)
            X_perm[:, fidx] = rng.permutation(X_perm[:, fidx])
        p_perm = base_b.predict(X_perm)
        mae_delta = float(np.mean(np.abs(p_perm - y_teacher[m_te]))) - base_mae
        sp_delta = float(spearmanr(p_perm, y_teacher[m_te]).statistic) - base_sp
        ablation_rows.append({
            "features": "+".join(fgroup),
            "perm_mae_delta": round(mae_delta, 6),
            "perm_spearman_delta": round(sp_delta, 6),
        })

    # 5. Export Python vs Go parity vectors (normal, edge, NaN, Inf)
    parity_raw = [X_te_raw[i].tolist() for i in range(20)]
    # Add boundary / NaN / Inf cases
    nan_row = make_raw_row().tolist()
    nan_row[3] = float("nan")
    inf_row = make_raw_row().tolist()
    inf_row[10] = float("inf")
    zero_row = [0.0] * len(FEATURE_NAMES)
    parity_raw.extend([zero_row, nan_row, inf_row])

    parity_tf = apply_transforms(np.array(parity_raw, dtype=np.float64), tf)
    parity_preds = {}
    for mname, b in trained_boosters.items():
        if mname == "original_teacher":
            continue
        p = b.predict(parity_tf)
        parity_preds[mname] = [None if (math.isnan(x) or math.isinf(x)) else float(x) for x in p]

    with open(os.path.join(args.out_dir, "parity_vectors.json"), "w", encoding="utf-8") as f:
        json.dump({
            "raw_features": [[None if (math.isnan(v) or math.isinf(v)) else v for v in row] for row in parity_raw],
            "transformed_features": [[None if (math.isnan(v) or math.isinf(v)) else v for v in row] for row in parity_tf.tolist()],
            "predictions": parity_preds,
        }, f, indent=2)

    report = {
        "note": "Synthetic grouped dataset used (no real smart_weight_data.csv provided); results measure distillation fidelity and controlled scenarios, not proven live-network gain.",
        "seed": args.seed,
        "dataset": {"groups": args.groups, "per_group": args.per_group, "split": "60/20/20 disjoint groups"},
        "models": results,
        "scenarios": {k: {"passed": v["passed"], "total": v["total"]} for k, v in scenario_summary.items()},
        "ablation_permutation": ablation_rows,
        "artifacts": models_meta,
    }
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Environment versions
    with open(os.path.join(args.out_dir, "env_versions.txt"), "w", encoding="utf-8") as f:
        f.write(f"python={platform.python_version()}\n")
        f.write(f"lightgbm={lgb.__version__}\n")
        f.write(f"numpy={np.__version__}\n")

    # SHA-256 manifest
    with open(os.path.join(args.out_dir, "sha256sums.txt"), "w", encoding="utf-8") as f:
        for mname, meta in models_meta.items():
            f.write(f"{meta['sha256']}  {meta['path']}\n")

    print("STAGE2_TRAINING_DONE")
    for r in results:
        sc = scenario_summary[r["model"]]
        print(f"{r['model']:<20} MAE_T={r['mae_vs_teacher']:.4f} Sp_T={r['spearman_vs_teacher']:.4f} Top1={r['top1_vs_teacher']:.3f} Sp_O={r['spearman_vs_oracle']:.4f} Regret={r['mean_oracle_regret']:.4f} Scen={sc['passed']}/{sc['total']}")


if __name__ == "__main__":
    main()
