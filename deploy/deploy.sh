#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INVENTORY="$ROOT/deploy/inventory.yaml"
REMOTE_USER=$(python3 - <<'PY'
import yaml, pathlib
inv = yaml.safe_load(pathlib.Path("deploy/inventory.yaml").read_text())
print(inv.get("remote_user", "root"))
PY
)
REMOTE_DIR=$(python3 - <<'PY'
import yaml, pathlib
inv = yaml.safe_load(pathlib.Path("deploy/inventory.yaml").read_text())
print(inv.get("remote_dir", "/opt/distributed-training"))
PY
)
SSH_KEY=$(python3 - <<'PY'
import yaml, pathlib
inv = yaml.safe_load(pathlib.Path("deploy/inventory.yaml").read_text())
print(inv.get("ssh_key", "~/.ssh/id_rsa"))
PY
)

ACTION="sync"
if [[ "${1:-}" == "--start" ]]; then ACTION="start"; fi
if [[ "${1:-}" == "--stop" ]]; then ACTION="stop"; fi
if [[ "${1:-}" == "--restart" ]]; then ACTION="restart"; fi
if [[ "${1:-}" == "--sync" ]]; then ACTION="sync"; fi

collect_hosts() {
  python3 - <<'PY'
import yaml, pathlib
inv = yaml.safe_load(pathlib.Path("deploy/inventory.yaml").read_text())
hosts = set()
for n in inv.get("ps_nodes", []):
    hosts.add(n["host"])
for n in inv.get("worker_nodes", []):
    hosts.add(n["host"])
for h in sorted(hosts):
    if h.startswith("<"):
        continue
    print(h)
PY
}

sync_host() {
  local host="$1"
  rsync -az --delete -e "ssh -i ${SSH_KEY}" \
    --exclude data --exclude certs --exclude .pytest_cache \
    "$ROOT/" "${REMOTE_USER}@${host}:${REMOTE_DIR}/"
}

service_cmd() {
  local host="$1"
  local svc="$2"
  local cmd="$3"
  ssh -i "${SSH_KEY}" "${REMOTE_USER}@${host}" "systemctl ${cmd} ${svc}"
}

while IFS= read -r host; do
  [[ -z "$host" ]] && continue
  echo "==> $host ($ACTION)"
  if [[ "$ACTION" == "sync" || "$ACTION" == "restart" ]]; then
    sync_host "$host"
  fi
  if [[ "$ACTION" == "start" || "$ACTION" == "restart" ]]; then
    service_cmd "$host" "ps.service" start || true
    service_cmd "$host" "worker.service" start || true
  fi
  if [[ "$ACTION" == "stop" ]]; then
    service_cmd "$host" "worker.service" stop || true
    service_cmd "$host" "ps.service" stop || true
  fi
done < <(collect_hosts)

echo "Done."
