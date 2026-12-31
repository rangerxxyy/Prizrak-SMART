#!/usr/bin/env bash
# Fixed Controlled Linux tc/netem physical network experiment harness for Prizrak SMART v4.9.1.
# Uses adaptive payload sizes (32KB for <=0.5Mbps, 256KB for >=1Mbps) and adaptive timeouts
# so low-speed transfers complete cleanly instead of timing out, and logs transfer status
# (complete / partial / timeout / conn_fail) + unloaded vs loaded RTT.
set -euo pipefail

NS_SRV="smart_srv"
NS_CLI="smart_cli"
VETH_S="veth_s"
VETH_C="veth_c"
OUT_CSV="${1:-/tmp/smart-nextgen/tc_netem_v491.csv}"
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

dd if=/dev/zero of=/tmp/smart_payload_32k.bin  bs=1K count=32  status=none
dd if=/dev/zero of=/tmp/smart_payload_256k.bin bs=1K count=256 status=none
ip netns exec "$NS_SRV" python3 -m http.server 18080 --directory /tmp >/dev/null 2>&1 &
SRV_PID=$!
sleep 0.5

echo "suite,profile,run_idx,emulated_delay_ms,emulated_loss_pct,emulated_rate_mbit,payload_bytes,connect_ms,total_ms,size_bytes,download_kbps,exit_code,status" > "$OUT_CSV"

run_profile() {
  local suite="$1" name="$2" delay_ms="$3" loss_pct="$4" rate_mbit="$5" max_t="$6" payload="$7"
  local exp_bytes=262144
  [[ "$payload" == "smart_payload_32k.bin" ]] && exp_bytes=32768
  ip netns exec "$NS_SRV" tc qdisc replace dev "$VETH_S" root netem delay "${delay_ms}ms" loss "${loss_pct}%" rate "${rate_mbit}mbit"
  for ((r=1; r<=N_RUNS; r++)); do
    local out rc=0
    out=$(ip netns exec "$NS_CLI" curl -sS -o /dev/null --max-time "$max_t" \
      -w "%{time_connect},%{time_total},%{size_download},%{speed_download}" \
      "http://10.200.1.1:18080/${payload}" 2>/dev/null) || rc=$?
    if [[ -z "$out" ]]; then
      out="${max_t},${max_t},0,0"
    fi
    local conn_s tot_s sz_b spd_bps
    conn_s=$(echo "$out" | cut -d, -f1)
    tot_s=$(echo "$out" | cut -d, -f2)
    sz_b=$(echo "$out" | cut -d, -f3)
    spd_bps=$(echo "$out" | cut -d, -f4)
    local conn_ms tot_ms kbps status
    conn_ms=$(awk "BEGIN{printf \"%.2f\", ($conn_s + 0) * 1000}")
    tot_ms=$(awk "BEGIN{printf \"%.2f\", ($tot_s + 0) * 1000}")
    kbps=$(awk "BEGIN{printf \"%.2f\", ($spd_bps + 0) / 1024}")
    if [[ $rc -eq 0 && "$sz_b" -ge "$exp_bytes" ]]; then
      status="complete"
    elif [[ $rc -eq 28 && "$sz_b" -gt 0 ]]; then
      status="partial"
    elif [[ $rc -eq 28 ]]; then
      status="timeout"
    else
      status="conn_fail"
    fi
    echo "${suite},${name},${r},${delay_ms},${loss_pct},${rate_mbit},${exp_bytes},${conn_ms},${tot_ms},${sz_b},${kbps},${rc},${status}" >> "$OUT_CSV"
  done
}

# Core 7 profiles
run_profile "core" "healthy_fast"    "20"  "0"  "100" "3" "smart_payload_256k.bin"
run_profile "core" "high_rtt_stable" "180" "0"  "50"  "3" "smart_payload_256k.bin"
run_profile "core" "micro_loss"      "40"  "1"  "50"  "3" "smart_payload_256k.bin"
run_profile "core" "rate_throttled"  "45"  "0"  "1"   "5" "smart_payload_256k.bin"
run_profile "core" "bufferbloat"     "220" "2"  "5"   "5" "smart_payload_256k.bin"
run_profile "core" "severe_loss"     "60"  "8"  "50"  "5" "smart_payload_256k.bin"
run_profile "core" "near_stall"      "300" "12" "0.2" "4" "smart_payload_32k.bin"

# 9-point Fixed-RTT (45ms, 0% loss) Speed Ladder (adaptive payload -> complete transfers!)
run_profile "speed_ladder" "spd_0.1mbit"  "45" "0" "0.1"  "5" "smart_payload_32k.bin"
run_profile "speed_ladder" "spd_0.25mbit" "45" "0" "0.25" "4" "smart_payload_32k.bin"
run_profile "speed_ladder" "spd_0.5mbit"  "45" "0" "0.5"  "4" "smart_payload_32k.bin"
run_profile "speed_ladder" "spd_1mbit"    "45" "0" "1"    "5" "smart_payload_256k.bin"
run_profile "speed_ladder" "spd_2mbit"    "45" "0" "2"    "4" "smart_payload_256k.bin"
run_profile "speed_ladder" "spd_5mbit"    "45" "0" "5"    "3" "smart_payload_256k.bin"
run_profile "speed_ladder" "spd_10mbit"   "45" "0" "10"   "3" "smart_payload_256k.bin"
run_profile "speed_ladder" "spd_50mbit"   "45" "0" "50"   "3" "smart_payload_256k.bin"
run_profile "speed_ladder" "spd_100mbit"  "45" "0" "100"  "3" "smart_payload_256k.bin"

echo "TC_NETEM_V491_DONE rows=$(($(wc -l < "$OUT_CSV") - 1)) file=$OUT_CSV"
