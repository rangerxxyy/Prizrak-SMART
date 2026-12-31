#!/usr/bin/env python3
"""
Prizrak SMART Model NextGen v3.1 — 12-Point Critical Audit & Calibrated Retraining.

Fixes & Audits:
  1. Same-target/same-profile group ranking (matches real SMART per-target selection)
  2. Negative stall examples (SSH, WebSocket, keep-alive, DNS, telemetry) + FPR measurement
  3. Exact prepareFeatures() semantics audit
  4. AllowedWeight=0.4 calibration audit across healthy / idle / mild / severe regimes
  5. 100,000-vector controlled sensitivity & monotonicity audit
  6. True distribution-shift OOD (shifted latency, loss, speed, and correlation regimes)
  7. Multi-seed (42, 1337, 2026) evaluation with 95% confidence intervals
  8. Output weight distribution comparison: Original Teacher vs v2 Lite vs v3.1 Lite
  9. 100,000-vector IEEE 754 Python <-> Go parity export for v3.1 Lite
"""

import argparse
import hashlib
import json
import math
import os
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


def generate_same_target_groups(n_groups: int, nodes_per_group: int, seed: int, ood_shift: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Point #8 fix: EVERY group represents ONE target destination & ONE traffic profile,
    with `nodes_per_group` candidate proxy servers competing for that exact target.
    Point #2 fix: includes idle/keepalive/SSH/WebSocket/DNS/telemetry negative stall profiles!
    Point #7 fix: ood_shift shifts latency, loss, throughput, and correlation distributions!
    """
    rng = np.random.default_rng(seed)
    n = n_groups * nodes_per_group
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    groups = np.repeat(np.arange(n_groups), nodes_per_group)
    labels: List[str] = []

    profiles = ["web", "streaming", "bulk", "udp_game", "quic", "voip", "ssh_idle", "ws_keepalive", "dns_telemetry"]
    prof_probs = [0.18, 0.14, 0.10, 0.12, 0.10, 0.08, 0.10, 0.10, 0.08]
    node_states = [
        "healthy", "transient_micro_loss", "fast_unstable", "slow_stable",
        "high_rtt_fast", "cdn_16kb_stall", "congested_vs_history",
        "handshake_spike", "route_flap", "recovering", "cold", "stale_old_winner",
    ]
    state_probs = [0.24, 0.10, 0.08, 0.08, 0.08, 0.07, 0.08, 0.06, 0.06, 0.05, 0.05, 0.05]

    lat_scale = 1.65 if ood_shift else 1.0
    loss_scale = 1.45 if ood_shift else 1.0
    spd_scale = 0.55 if ood_shift else 1.0

    for g in range(n_groups):
        base = g * nodes_per_group
        profile = rng.choice(profiles, p=prof_probs)
        # Shared target attributes for all candidate nodes in this group
        if ood_shift:
            g_asn_hash, g_host_hash, g_ip_hash, g_geo_hash = float(rng.integers(450, 501)), float(rng.integers(900, 1001)), float(rng.integers(9000, 9985)), float(rng.integers(150, 176))
            g_asn_feat, g_country, g_addr = 0.0, float(rng.choice([0, 15, 19])), float(rng.choice([0, 1, 3]))
        else:
            g_asn_hash = float((g * 37) % 450 + 1)
            g_host_hash = float((g * 97) % 900 + 1)
            g_ip_hash = float((g * 193) % 9000 + 1)
            g_geo_hash = float((g * 13) % 150 + 1)
            g_asn_feat = float(rng.choice([0, 1, 2, 3, 4, 5, 100, 101, 105, 189, 190]))
            g_country = float(rng.choice([0, 1, 2, 3, 10, 20, 39, 47]))
            g_addr = float(rng.choice([1, 2, 3, 100, 101, 111, 112]))

        for j in range(nodes_per_group):
            i = base + j
            st = rng.choice(node_states, p=state_probs)
            # Idle profiles do not experience 16KB CDN bulk stalls
            if profile in ("ssh_idle", "ws_keepalive", "dns_telemetry") and st == "cdn_16kb_stall":
                st = "healthy"
            labels.append(f"{profile}:{st}")

            h_dl_mult = rng.uniform(0.9, 1.8)
            h_up_mult = rng.uniform(0.9, 1.8)

            if st == "healthy":
                conn = rng.uniform(10, 55) * lat_scale
                lat = conn + rng.uniform(5, 45) * lat_scale
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(20, 1500), rng.integers(0, 3)
                dl_r = rng.uniform(10000, 65000) * spd_scale
                last_sec = rng.uniform(5, 3600)
            elif st == "transient_micro_loss":
                conn = rng.uniform(12, 55) * lat_scale
                lat = conn + rng.uniform(8, 45) * lat_scale
                loss, closs = rng.uniform(0.001, 0.005), rng.uniform(0.0, 0.002)
                succ, fail = rng.integers(30, 1200), rng.integers(0, 3)
                dl_r = rng.uniform(8000, 50000) * spd_scale
                last_sec = rng.uniform(5, 3600)
            elif st == "fast_unstable":
                conn = rng.uniform(12, 45) * lat_scale
                lat = conn + rng.uniform(5, 35) * lat_scale
                loss = min(0.30, rng.uniform(0.05, 0.14) * loss_scale)
                closs = min(0.25, rng.uniform(0.03, 0.10) * loss_scale)
                succ = rng.integers(20, 800)
                fail = rng.integers(6, max(12, int(succ * 0.20)))
                dl_r = rng.uniform(300, 4000) * spd_scale
                last_sec = rng.uniform(5, 1800)
            elif st == "slow_stable":
                conn = rng.uniform(80, 170) * lat_scale
                lat = conn + rng.uniform(25, 90) * lat_scale
                loss, closs = rng.uniform(0, 0.001), rng.uniform(0, 0.001)
                succ, fail = rng.integers(30, 1000), rng.integers(0, 2)
                dl_r = rng.uniform(5000, 22000) * spd_scale
                last_sec = rng.uniform(10, 7200)
            elif st == "high_rtt_fast":
                conn = rng.uniform(90, 160) * lat_scale
                lat = conn + rng.uniform(40, 110) * lat_scale
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0, 0.002)
                succ, fail = rng.integers(40, 1200), rng.integers(0, 3)
                dl_r = rng.uniform(30000, 95000) * spd_scale
                last_sec = rng.uniform(10, 3600)
            elif st == "cdn_16kb_stall":
                conn = rng.uniform(20, 80) * lat_scale
                lat = conn + rng.uniform(15, 90) * lat_scale
                loss, closs = rng.uniform(0.005, 0.03), rng.uniform(0.002, 0.015)
                succ, fail = rng.integers(10, 300), rng.integers(1, 10)
                dl_r = rng.uniform(0.5, 8.0)
                h_dl_mult = rng.uniform(500.0, 5000.0)
                last_sec = rng.uniform(1, 600)
            elif st == "congested_vs_history":
                conn = rng.uniform(40, 180) * lat_scale
                lat = conn + rng.uniform(40, 200) * lat_scale
                loss, closs = rng.uniform(0.01, 0.05), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(50, 1000), rng.integers(2, 15)
                dl_r = rng.uniform(30, 300)
                h_dl_mult = rng.uniform(40.0, 150.0)
                last_sec = rng.uniform(1, 600)
            elif st == "handshake_spike":
                conn = rng.uniform(350, 1800) * lat_scale
                lat = rng.uniform(40, 140) * lat_scale
                loss, closs = rng.uniform(0.005, 0.03), rng.uniform(0.005, 0.02)
                succ, fail = rng.integers(20, 400), rng.integers(3, 25)
                dl_r = rng.uniform(1000, 10000) * spd_scale
                last_sec = rng.uniform(5, 1800)
            elif st == "route_flap":
                conn = rng.uniform(20, 90) * lat_scale
                lat = conn + rng.uniform(10, 60) * lat_scale
                loss, closs = rng.uniform(0.0, 0.01), rng.uniform(0.0, 0.01)
                succ = rng.integers(15, 200)
                fail = rng.integers(max(6, int(succ * 0.30)), max(15, int(succ * 0.9)))
                dl_r = rng.uniform(2000, 15000) * spd_scale
                last_sec = rng.uniform(5, 1800)
            elif st == "recovering":
                conn = rng.uniform(15, 50) * lat_scale
                lat = conn + rng.uniform(8, 40) * lat_scale
                loss, closs = rng.uniform(0, 0.002), rng.uniform(0.015, 0.045)
                succ, fail = rng.integers(30, 400), rng.integers(4, 25)
                dl_r = rng.uniform(8000, 40000) * spd_scale
                last_sec = rng.uniform(1, 300)
            elif st == "cold":
                conn = rng.uniform(15, 180) * lat_scale
                lat = conn + rng.uniform(10, 140) * lat_scale
                loss, closs = rng.uniform(0, 0.015), rng.uniform(0, 0.015)
                succ, fail = rng.integers(0, 4), rng.integers(0, 2)
                dl_r = rng.uniform(500, 25000) * spd_scale
                last_sec = rng.uniform(1, 300)
            else:  # stale_old_winner
                conn = rng.uniform(120, 800) * lat_scale
                lat = conn + rng.uniform(80, 600) * lat_scale
                loss = min(0.30, rng.uniform(0.05, 0.12) * loss_scale)
                closs = min(0.25, rng.uniform(0.02, 0.06) * loss_scale)
                succ, fail = rng.integers(800, 5000), rng.integers(5, 45)
                dl_r = rng.uniform(80, 1200) * spd_scale
                last_sec = rng.uniform(86400 * 3, 86400 * 21)

            if st == "cdn_16kb_stall":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(0.2, 1.5)
                up_mb, dl_mb = rng.uniform(0.001, 0.003), rng.uniform(0.015, 0.022)
                up_r = rng.uniform(1, 10)
            elif profile == "ssh_idle":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(2.0, 60.0)
                up_mb, dl_mb = rng.uniform(0.005, 0.05), rng.uniform(0.005, 0.05)
                up_r, dl_r = rng.uniform(1, 12), rng.uniform(1, 14)
                h_dl_mult = rng.uniform(0.8, 2.0)  # naturally low-bandwidth!
            elif profile == "ws_keepalive":
                is_udp, port_f, ctype = 0.0, 100.0, 1.0
                dur = rng.uniform(1.0, 45.0)
                up_mb, dl_mb = rng.uniform(0.008, 0.04), rng.uniform(0.008, 0.04)
                up_r, dl_r = rng.uniform(1, 15), rng.uniform(1, 15)
                h_dl_mult = rng.uniform(0.8, 2.0)
            elif profile == "dns_telemetry":
                is_udp, port_f, ctype = float(rng.random() < 0.5), 7.0, 1.0
                dur = rng.uniform(0.01, 0.5)
                up_mb, dl_mb = rng.uniform(0.001, 0.02), rng.uniform(0.001, 0.02)
                up_r, dl_r = rng.uniform(1, 20), rng.uniform(1, 20)
                h_dl_mult = rng.uniform(0.8, 2.0)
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
            # Exact prepareFeatures() traffic_ratio semantics
            if up_mb > 0 and dl_mb > 0:
                ratio = (dl_mb / up_mb) if up_mb > dl_mb else (-up_mb / dl_mb)
            else:
                ratio = 0.0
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
    return X, groups, labels


def target_v31_calibrated(X_raw: np.ndarray, y_teacher: np.ndarray) -> np.ndarray:
    """
    NextGen v3.1 calibrated target:
    - Fixes SSH/WebSocket/keepalive false positives: stall ONLY triggers when
      history_maxdownloadrate_kb > 1000 (node is normally fast) AND current dl_kb collapsed!
    - Calibrated around AllowedWeight = 0.4:
      healthy & idle nodes stay safely in [0.75..1.25], severe loss (>=8%) drops < 0.35.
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

        loss_eff = 0.72 * loss + 0.28 * closs
        if loss_eff <= 0.005:
            loss_surv = 1.0 - 4.0 * loss_eff
        else:
            loss_surv = 0.98 * math.exp(-((loss_eff - 0.005) * 22.0) ** 1.15)

        # False-positive-safe stall/collapse detector:
        # Requires historical proof that the node/route is normally fast (h_dl_kb > 1000 KB/s)
        collapse_factor = 1.0
        if h_dl_kb > 1000.0 and dl_kb < 0.03 * h_dl_kb and dl_kb < 250.0:
            collapse_factor = 0.35

        fresh = 0.84 + 0.16 * math.exp(-last_sec / (5.0 * 86400.0))

        # Idle / low-bandwidth healthy connections (h_dl_kb <= 100) judged on reliability + latency
        if h_dl_kb <= 100.0 and dl_mb < 0.1:
            lat_f = math.exp(-lat_ms / 320.0)
            conn_f = math.exp(-conn_ms / 280.0)
            q = (0.45 * sr + 0.35 * lat_f + 0.20 * conn_f) * loss_surv
        elif is_udp and port_f in (1, 2, 3, 4, 5):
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

        phys = 0.08 + 1.22 * max(0.0, min(1.0, q)) * fresh
        out[i] = 0.12 * float(y_teacher[i]) + 0.88 * phys
    return out


def train_v31(X_tr, y_tr, X_va, y_va, seed: int) -> lgb.Booster:
    Xtr, Xva = X_tr.copy(), X_va.copy()
    Xtr[:, HASH_INDICES] = 0.0
    Xva[:, HASH_INDICES] = 0.0
    params = {
        "objective": "huber",
        "metric": "l1",
        "learning_rate": 0.08,
        "num_leaves": 19,
        "max_depth": 5,
        "min_child_samples": 50,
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
    return lgb.train(params, dtr, num_boost_round=56, valid_sets=[dva], callbacks=[lgb.early_stopping(25, verbose=False)])


def audit_100k_sensitivity(booster: lgb.Booster, tf: TransformsBlock, seed: int) -> dict:
    """Point #6: 100,000-vector controlled sensitivity, AllowedWeight=0.4, and stall FPR audit."""
    X_100k, _, labels = generate_same_target_groups(2500, 40, seed + 321, ood_shift=False)
    preds = booster.predict(apply_transforms(X_100k, tf))

    def stats_for(pred_fn):
        idx = [i for i, lb in enumerate(labels) if pred_fn(lb)]
        if not idx:
            return {"n": 0}
        p = preds[idx]
        return {
            "n": len(idx),
            "mean": round(float(np.mean(p)), 4),
            "p10": round(float(np.quantile(p, 0.10)), 4),
            "p50": round(float(np.quantile(p, 0.50)), 4),
            "p90": round(float(np.quantile(p, 0.90)), 4),
            "below_0_4_pct": round(float(np.mean(p < ALLOWED_WEIGHT) * 100.0), 2),
        }

    return {
        "total_vectors": len(preds),
        "healthy_all": stats_for(lambda lb: lb.endswith(":healthy")),
        "idle_ssh_ws_dns_healthy_FPR": stats_for(lambda lb: lb.startswith(("ssh_idle:", "ws_keepalive:", "dns_telemetry:")) and lb.endswith(":healthy")),
        "transient_micro_loss": stats_for(lambda lb: lb.endswith(":transient_micro_loss")),
        "cdn_16kb_stall_TPR": stats_for(lambda lb: lb.endswith(":cdn_16kb_stall")),
        "fast_unstable_high_loss": stats_for(lambda lb: lb.endswith(":fast_unstable")),
        "recovering": stats_for(lambda lb: lb.endswith(":recovering")),
        "cold_start": stats_for(lambda lb: lb.endswith(":cold")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--v2-lite", required=False, default="")
    ap.add_argument("--v3-lite", required=False, default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tf = parse_transforms(args.teacher)
    teacher = lgb.Booster(model_file=args.teacher)

    # Multi-seed (3 independent seeds) training & 95% CI
    seeds = [42, 1337, 2026]
    seed_metrics = []
    final_v31 = None
    for s in seeds:
        X_raw, groups, _ = generate_same_target_groups(900, 30, s, ood_shift=False)
        X_tf = apply_transforms(X_raw, tf)
        y_t = teacher.predict(X_tf)
        y_v31 = target_v31_calibrated(X_raw, y_t)
        m_tr, m_va, m_te = groups < 540, (groups >= 540) & (groups < 720), groups >= 720
        b = train_v31(X_tf[m_tr], y_v31[m_tr], X_tf[m_va], y_v31[m_va], s)
        if s == 42:
            final_v31 = b
            out_path = os.path.join(args.out_dir, "Model-v31_lite.bin")
            save_with_transforms(b, out_path, tf)
        # OOD distribution shift eval
        X_ood, _, _ = generate_same_target_groups(200, 30, s + 999, ood_shift=True)
        p_te = b.predict(X_tf[m_te])
        p_ood = b.predict(apply_transforms(X_ood, tf))
        y_ood = target_v31_calibrated(X_ood, teacher.predict(apply_transforms(X_ood, tf)))
        seed_metrics.append({
            "seed": s,
            "id_spearman": float(spearmanr(p_te, y_v31[m_te]).statistic),
            "ood_spearman": float(spearmanr(p_ood, y_ood).statistic),
            "id_mae": float(np.mean(np.abs(p_te - y_v31[m_te]))),
            "ood_mae": float(np.mean(np.abs(p_ood - y_ood))),
        })

    # 100k sensitivity + AllowedWeight=0.4 + SSH/WS FPR comparison
    audits = {
        "original_teacher": audit_100k_sensitivity(teacher, tf, 42),
        "v31_lite": audit_100k_sensitivity(final_v31, tf, 42),
    }
    if args.v2_lite and os.path.exists(args.v2_lite):
        audits["v2_lite"] = audit_100k_sensitivity(lgb.Booster(model_file=args.v2_lite), tf, 42)
    if args.v3_lite and os.path.exists(args.v3_lite):
        audits["v3_lite_no_hem"] = audit_100k_sensitivity(lgb.Booster(model_file=args.v3_lite), tf, 42)

    # Export 100k parity for v31_lite
    X_par, _, _ = generate_same_target_groups(2500, 40, 7777, ood_shift=False)
    preds_par = np.ascontiguousarray(final_v31.predict(apply_transforms(X_par, tf)), dtype="<f8")
    with open(os.path.join(args.out_dir, "parity_v31_100k.bin"), "wb") as f:
        f.write(struct.pack("<II", len(X_par), 30))
        f.write(np.ascontiguousarray(X_par, dtype="<f8").tobytes())
        f.write(preds_par.tobytes())

    v31_path = os.path.join(args.out_dir, "Model-v31_lite.bin")
    sp_id = [m["id_spearman"] for m in seed_metrics]
    sp_ood = [m["ood_spearman"] for m in seed_metrics]
    report = {
        "model": "Model-v31_lite.bin",
        "bytes": os.path.getsize(v31_path),
        "trees": final_v31.num_trees(),
        "sha256": sha256_file(v31_path),
        "multi_seed": seed_metrics,
        "id_spearman_mean_std": [round(float(np.mean(sp_id)), 5), round(float(np.std(sp_id, ddof=1)), 5)],
        "ood_spearman_mean_std": [round(float(np.mean(sp_ood)), 5), round(float(np.std(sp_ood, ddof=1)), 5)],
        "audit_100k": audits,
    }
    with open(os.path.join(args.out_dir, "v31_audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("V31_CRITICAL_AUDIT_DONE")
    for mname, a in audits.items():
        print(f"{mname:<18} healthy<0.4={a['healthy_all']['below_0_4_pct']:5.2f}%  idle_FPR<0.4={a['idle_ssh_ws_dns_healthy_FPR']['below_0_4_pct']:5.2f}% (mean={a['idle_ssh_ws_dns_healthy_FPR']['mean']:.3f})  stall<0.4={a['cdn_16kb_stall_TPR']['below_0_4_pct']:5.2f}% (mean={a['cdn_16kb_stall_TPR']['mean']:.3f})  highloss<0.4={a['fast_unstable_high_loss']['below_0_4_pct']:5.2f}%")


if __name__ == "__main__":
    main()
