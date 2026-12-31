#!/usr/bin/env bash
# Controlled Linux tc/netem physical network experiment harness for Prizrak SMART v4.8.
# Runs N_RUNS (default 30) independent TCP/HTTP transfers per profile across 7 kernel-emulated
# network conditions inside isolated Linux network namespaces (ip netns + veth + tc qdisc netem).
set -euo pipefail

NS_SRV="smart_srv"
NS_CLI="smart_cli"
VETH_S="veth_s"
VETH_C="veth_c"
OUT_CSV="${1:-/tmp/smart-nextgen/tc_netem_real_210.csv}"
N_RUNS="${2:-30}"

SRV_PID=""
cleanup() {
  if [[ -n "$SRV_PID" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
  fi
  ip netns del "$NS_SRV" 2>/dev/null || true
  ip netns del "$NS_CLI" 2>/dev/null || true
}
trap cleanup EXIT

if [[ $EUID -ne 0 ]]; then
  echo "ERROR: requires root (CAP_NET_ADMIN) for ip netns + tc qdisc netem" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_CSV")"
cleanup
ip netns add "$NS_SRV"
ip netns add "$NS_CLI"
ip link add "$VETH_S" type veth peer name "$VETH_C"
ip link set "$VETH_S" netns "$NS_SRV"
ip link set "$VETH_C" netns "$NS_CLI"
ip -n "$NS_SRV" addr add 10.200.1.1/24 dev "$VETH_S"
ip -n "$NS_CLI" addr add 10.200.1.2/24 dev "$VETH_C"
ip -n "$NS_SRV" link set lo up && ip -n "$NS_SRV" link set "$VETH_S" up
ip -n "$NS_CLI" link set lo up && ip -n "$NS_CLI" link set "$VETH_C" up

# 256 KB payload so 30 runs x 7 profiles = 210 real TCP transfers finish in ~45-60s
dd if=/dev/zero of=/tmp/smart_payload_256k.bin bs=1K count=256 status=none
ip netns exec "$NS_SRV" python3 -m http.server 18080 --directory /tmp >/dev/null 2>&1 &
SRV_PID=$!
sleep 0.5

echo "profile,run_idx,emulated_delay_ms,emulated_loss_pct,emulated_rate_mbit,connect_ms,total_ms,size_bytes,download_kbps,exit_code" > "$OUT_CSV"

run_profile() {
  local name="$1" delay_ms="$2" loss_pct="$3" rate_mbit="$4"
  ip netns exec "$NS_SRV" tc qdisc replace dev "$VETH_S" root netem delay "${delay_ms}ms" loss "${loss_pct}%" rate "${rate_mbit}mbit"
  for ((r=1; r<=N_RUNS; r++)); do
    local out rc=0
    out=$(ip netns exec "$NS_CLI" curl -sS -o /dev/null --max-time 4 \
      -w "%{time_connect},%{time_total},%{size_download},%{speed_download}" \
      "http://10.200.1.1:18080/smart_payload_256k.bin" 2>/dev/null) || rc=$?
    if [[ -z "$out" ]]; then
      out="4.0,4.0,0,0"
    fi
    local conn_s tot_s sz_b spd_bps
    conn_s=$(echo "$out" | cut -d, -f1)
    tot_s=$(echo "$out" | cut -d, -f2)
    sz_b=$(echo "$out" | cut -d, -f3)
    spd_bps=$(echo "$out" | cut -d, -f4)
    local conn_ms tot_ms kbps
    conn_ms=$(awk "BEGIN{printf \"%.2f\", ($conn_s + 0) * 1000}")
    tot_ms=$(awk "BEGIN{printf \"%.2f\", ($tot_s + 0) * 1000}")
    kbps=$(awk "BEGIN{printf \"%.2f\", ($spd_bps + 0) / 1024}")
    echo "${name},${r},${delay_ms},${loss_pct},${rate_mbit},${conn_ms},${tot_ms},${sz_b},${kbps},${rc}" >> "$OUT_CSV"
  done
}

run_profile "healthy_fast"    "20"  "0"  "100"
run_profile "high_rtt_stable" "180" "0"  "50"
run_profile "micro_loss"      "40"  "1"  "50"
run_profile "rate_throttled"  "45"  "0"  "1"
run_profile "bufferbloat"     "220" "2"  "5"
run_profile "severe_loss"     "60"  "8"  "50"
run_profile "near_stall"      "300" "12" "0.2"

echo "TC_NETEM_DONE rows=$(($(wc -l < "$OUT_CSV") - 1)) file=$OUT_CSV"
