#!/usr/bin/env bash
# Kill Head PS via SSH (chaos test).
set -euo pipefail
HEAD_HOST="${1:?usage: kill_head.sh <head_host>}"
SSH_KEY="${SSH_KEY:-~/.ssh/id_rsa}"
REMOTE_USER="${REMOTE_USER:-root}"
ssh -i "$SSH_KEY" "${REMOTE_USER}@${HEAD_HOST}" "systemctl stop ps.service || pkill -f ps_node.py"
echo "Stopped PS on $HEAD_HOST"
