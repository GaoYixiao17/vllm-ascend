#!/usr/bin/env bash
# Fabric reachability self-check for the ASU (server) side of the UB-G smoke.
#
# Run this ON THE ASU HOST before/after starting host_server and capture the
# output (bash check_fabric.sh <peer-eid>... > check_fabric.log 2>&1): each
# peer EID (the NPU device-OS ipourma addresses, e.g.
# 0000:0000:0008:2d80:0010:0000:b642:8106 — get them on the NPU host with
# `hccn_tool -g -dev_info -i <npu>`) is pinged, the local interfaces and TCP
# listeners are listed, and the control-plane port can be probed. Everything
# is plain read-only diagnostics; nothing is modified.
#
# Usage:
#   ./check_fabric.sh [port] [peer-eid ...]
#   port defaults to 33333; without peer EIDs only the local inventory runs.
set -u
port="${1:-33333}"
shift || true
eids=("$@")

hdr() { echo; echo "===== $* ====="; }

hdr "date / host"
date -Is 2>/dev/null || date
uname -srnm

hdr "interfaces (ip -br addr)"
ip -br addr 2>/dev/null || echo "ip not available"

hdr "routes (ip -6 route; ip route)"
ip -6 route 2>/dev/null || true
ip route 2>/dev/null || true

hdr "TCP listeners (ss -ltn)"
ss -ltn 2>/dev/null | sed -n '1p;/:'"$port"'/p' || echo "ss not available"
echo "control-plane port in use: $port"

if [ "${#eids[@]}" -gt 0 ]; then
    for eid in "${eids[@]}"; do
        hdr "ping6 $eid (3 packets)"
        ping -6 -c 3 -W 2 "$eid" 2>&1 || ping6 -c 3 -W 2 "$eid" 2>&1 || true
    done
else
    echo
    echo "NOTE: no peer EIDs given — pass them as arguments to ping, e.g."
    echo "  ./check_fabric.sh 33333 0000:0000:0008:2d80:0010:0000:b642:8106"
fi

echo
echo "DONE check_fabric (attach this log to any UB-G smoke issue report)"
