"""Conflicting-metrics diagnostic audit across v1.1, PRMC, PairwiseAligned, UDP, and MultiExpert.

Tests how each model resolves realistic trade-offs:
1. Good RTT (25 ms) + Bad Speed (0.5 Mbps) vs Higher RTT (90 ms) + Fast Stable (20 Mbps) (bulk TCP 2 MiB)
2. Low RTT (35 ms) + Moderate Loss (3%) vs Higher RTT (120 ms) + Zero Loss (0%) (TCP & UDP)
3. Cold History (hist=0, n=10) vs Stale Good History (hist=50 Mbps, age=24h, now 1 Mbps)
4. Healthy Idle (< 4 KiB, loss=0, rtt=25 ms) vs Slow Healthy Idle (< 4 KiB, loss=0, rtt=110 ms)
"""

import json
import sys
from pathlib import Path
import numpy as np
import v12_short_transfer as v

out = Path(sys.argv[1])


def make_row(**kw):
    x = np.zeros((1, 30))
    x[0, 0] = kw.get("success", 50)
    x[0, 1] = kw.get("failure", 0)
    conn = kw.get("conn", 30.0)
    rtt = kw.get("rtt", 30.0)
    up_mb = kw.get("up_mb", 0.01)
    dl_mb = kw.get("dl_mb", 1.0)
    rate_kb = kw.get("rate_kb", 2000.0)
    hist_kb = kw.get("hist_kb", 2000.0)
    age_s = kw.get("age_s", 10.0)
    dur_min = kw.get("dur_min", (conn / 1000.0 + (dl_mb * 1024.0) / rate_kb) / 60.0)
    x[0, 2] = np.log1p(conn)
    x[0, 3] = np.log1p(rtt)
    x[0, 4] = np.log1p(up_mb)
    x[0, 8] = np.log1p(dl_mb)
    x[0, 10] = np.log1p(rate_kb)
    x[0, 11] = np.log1p(hist_kb)
    x[0, 12] = np.log1p(dur_min)
    x[0, 14] = np.log1p(age_s)
    x[0, 15] = 1.0 if kw.get("udp", False) else 0.0
    x[0, 16] = 0.0 if kw.get("udp", False) else 1.0
    x[0, 17] = kw.get("loss", 0.0)
    x[0, 18] = kw.get("cumul_loss", kw.get("loss", 0.0))
    if up_mb > 0 and dl_mb > 0:
        x[0, 23] = (dl_mb / up_mb) if up_mb > dl_mb else (-up_mb / dl_mb)
    if dur_min > 0:
        x[0, 24] = np.log1p((up_mb + dl_mb) / dur_min)
    return x


cases = {
    "bulk_tcp_fast_vs_low_rtt_slow": (
        make_row(rtt=90, conn=80, dl_mb=2.0, rate_kb=2500, hist_kb=2500, loss=0.0),
        make_row(rtt=25, conn=25, dl_mb=2.0, rate_kb=64, hist_kb=64, loss=0.0),
        "Prefer fast stable (20 Mbps, 90 ms) over slow low-RTT (0.5 Mbps, 25 ms) for 2 MiB download",
    ),
    "tcp_clean_high_rtt_vs_lossy_low_rtt": (
        make_row(rtt=120, conn=110, dl_mb=0.5, rate_kb=1500, hist_kb=1500, loss=0.0),
        make_row(rtt=35, conn=30, dl_mb=0.5, rate_kb=1500, hist_kb=1500, loss=0.03),
        "Prefer clean higher-RTT (0% loss) over low-RTT with 3% loss (TCP)",
    ),
    "udp_clean_high_rtt_vs_lossy_low_rtt": (
        make_row(udp=True, rtt=120, conn=60, dl_mb=0.02, rate_kb=500, hist_kb=500, loss=0.0),
        make_row(udp=True, rtt=35, conn=20, dl_mb=0.02, rate_kb=500, hist_kb=500, loss=0.03),
        "Prefer clean higher-RTT (0% loss) over low-RTT with 3% loss (UDP)",
    ),
    "cold_history_healthy_vs_stale_degraded": (
        make_row(success=10, rtt=35, conn=30, dl_mb=0.25, rate_kb=1200, hist_kb=0, age_s=5, loss=0.0),
        make_row(success=100, rtt=35, conn=30, dl_mb=0.25, rate_kb=125, hist_kb=6400, age_s=86400, loss=0.0),
        "Prefer cold-history healthy (10 Mbps now) over stale-history degraded (1 Mbps now, 50 Mbps 24h ago)",
    ),
    "idle_low_rtt_vs_high_rtt": (
        make_row(rtt=25, conn=20, dl_mb=0.001, rate_kb=500, hist_kb=5000, loss=0.0),
        make_row(rtt=110, conn=95, dl_mb=0.001, rate_kb=500, hist_kb=5000, loss=0.0),
        "Prefer lower RTT (25 ms) over higher RTT (110 ms) for healthy <4 KiB idle",
    ),
    "udp_dns_low_rtt_vs_high_rtt": (
        make_row(udp=True, rtt=25, conn=15, dl_mb=0.001, rate_kb=200, hist_kb=200, loss=0.0),
        make_row(udp=True, rtt=110, conn=80, dl_mb=0.001, rate_kb=200, hist_kb=200, loss=0.0),
        "Prefer lower RTT (25 ms) over higher RTT (110 ms) for healthy UDP DNS-like traffic",
    ),
}

model_paths = [
    ("v1.1_Balanced", v.root / "balanced/final/Balanced.bin"),
    ("v1.2_PRMC", out / "PRMC-experimental.bin"),
    ("v1.2_PairwiseAligned", out / "PairwiseAligned-experimental.bin"),
    ("v1.2_BulkStale", out / "BulkStale-experimental.bin"),
    ("v1.2_UDP", out / "UDP-experimental.bin"),
    ("v1.2_MultiExpert", out / "MultiExpert-experimental.bin"),
]

report = {}
for name, path in model_paths:
    if not path.exists():
        continue
    booster = v.lgb.Booster(model_file=str(path))
    rows = {}
    for cid, (good, bad, desc) in cases.items():
        pg = float(booster.predict(v.T(good), num_threads=1)[0])
        pb = float(booster.predict(v.T(bad), num_threads=1)[0])
        rows[cid] = {
            "desc": desc,
            "preferred": pg,
            "disfavored": pb,
            "margin": pg - pb,
            "correct": pg > pb,
        }
    report[name] = {
        "trees": booster.num_trees(),
        "bytes": path.stat().st_size,
        "correct_count": sum(1 for r in rows.values() if r["correct"]),
        "total": len(rows),
        "cases": rows,
    }

(out / "conflict-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2, allow_nan=False))
