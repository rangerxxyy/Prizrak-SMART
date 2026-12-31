#!/usr/bin/env bash
# Standalone Linux tc/netem controlled network experiment harness for Prizrak SMART.
# Requires root / CAP_NET_ADMIN (run locally on Linux or router; not available on standard GitHub Actions).
# Emulates real latency, jitter, packet loss, rate limiting, and stall, and logs
# measurements in Prizrak-Core prepareFeatures() CSV semantics.
set -euo pipefail

NS_SRV="smart_srv"
NS_CLI="smart_cli"
VETH_S="veth_s"
VETH_C="veth_c"
OUT_CSV="${1:-/tmp/smart_tc_netem_real.csv}"

cleanup() {
  ip netns del "$NS_SRV" 2>/dev/null || true
  ip netns del "$NS_CLI" 2>/dev/null || true
}
trap cleanup EXIT

if [[ $EUID -ne 0 ]]; then
  echo "ERROR: requires root (CAP_NET_ADMIN) for ip netns + tc qdisc netem" >&2
  exit 1
fi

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

echo "scenario,rtt_ms,loss_pct,rate_mbit,measured_connect_ms,measured_download_kbps,exit_code" > "$OUT_CSV"

# Start lightweight HTTP server inside server namespace
ip netns exec "$NS_SRV" python3 -m http.server 18080 --directory /tmp >/dev/null 2>&1 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true; cleanup' EXIT
dd if=/dev/zero of=/tmp/smart_payload_2m.bin bs=1M count=2 status=none

run_profile() {
  local name="$1" delay="$2" loss="$3" rate="$4"
  ip netns exec "$NS_SRV" tc qdisc replace dev "$VETH_S" root netem delay "$delay" loss "$loss" rate "$rate"
  local out
  out=$(ip netns exec "$NS_CLI" curl -sS -o /dev/null --max-time 8 \
    -w "%{time_connect},%{speed_download}" "http://10.200.1.1:18080/smart_payload_2m.bin" || echo "8.0,0")
  local rc=$?
  local conn_s speed_bps
  conn_s=$(echo "$out" | cut -d, -f1)
  speed_bps=$(echo "$out" | cut -d, -f2)
  local conn_ms kbps
  conn_ms=$(awk "BEGIN{printf \"%.2f\", $conn_s * 1000}")
  kbps=$(awk "BEGIN{printf \"%.2f\", $speed_bps / 1024}")
  echo "$name,$delay,$loss,$rate,$conn_ms,$kbps,$rc" >> "$OUT_CSV"
}

run_profile "healthy_fast"      "25ms"  "0%"   "100mbit"
run_profile "high_rtt_stable"   "180ms" "0%"   "50mbit"
run_profile "micro_loss"        "45ms"  "1%"   "50mbit"
run_profile "severe_loss"       "60ms"  "8%"   "50mbit"
run_profile "bufferbloat"       "280ms" "2%"   "10mbit"
run_profile "rate_throttled"    "50ms"  "0%"   "0.5mbit"
run_profile "near_stall"        "350ms" "12%"  "0.1mbit"

echo "Saved controlled tc/netem measurements to $OUT_CSV"
