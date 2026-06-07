#!/usr/bin/env bash
# Simulate network partition using iptables (run on target node as root).
set -euo pipefail
ACTION="${1:-block}"
OTHER_IP="${2:?usage: partition.sh block|unblock <other_node_ip>}"

if [[ "$ACTION" == "block" ]]; then
  iptables -A INPUT -s "$OTHER_IP" -j DROP
  iptables -A OUTPUT -d "$OTHER_IP" -j DROP
  echo "Blocked traffic with $OTHER_IP"
elif [[ "$ACTION" == "unblock" ]]; then
  iptables -D INPUT -s "$OTHER_IP" -j DROP || true
  iptables -D OUTPUT -d "$OTHER_IP" -j DROP || true
  echo "Unblocked traffic with $OTHER_IP"
else
  echo "Unknown action: $ACTION" >&2
  exit 1
fi
