"""Cluster and training configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
CERTS_DIR = Path(os.environ.get("CERTS_DIR", PROJECT_ROOT / "certs"))

# Network addresses (override via env JSON for local tests)
_DEFAULT_PS = [
    "node-ps-0:50051",
    "node-ps-1:50051",
    "node-ps-2:50051",
]
_DEFAULT_PS_SYNC = [
    "node-ps-0:50052",
    "node-ps-1:50052",
    "node-ps-2:50052",
]
_DEFAULT_WORKERS = [
    "node-worker-0",
    "node-worker-1",
    "node-worker-2",
]

if os.environ.get("PS_LIST"):
    PS_LIST: list[str] = json.loads(os.environ["PS_LIST"])
else:
    PS_LIST = _DEFAULT_PS

if os.environ.get("PS_SYNC_LIST"):
    PS_SYNC_LIST: list[str] = json.loads(os.environ["PS_SYNC_LIST"])
else:
    PS_SYNC_LIST = _DEFAULT_PS_SYNC

if os.environ.get("WORKER_LIST"):
    WORKER_LIST: list[str] = json.loads(os.environ["WORKER_LIST"])
else:
    WORKER_LIST = _DEFAULT_WORKERS

MY_PS_ID = int(os.environ.get("MY_PS_ID", "0"))
MY_WORKER_ID = int(os.environ.get("MY_WORKER_ID", "0"))
NODE_ROLE = os.environ.get("NODE_ROLE", "ps")

PS_GRPC_PORT = int(os.environ.get("PS_GRPC_PORT", "50051"))
PS_SYNC_PORT = int(os.environ.get("PS_SYNC_PORT", "50052"))
DASHBOARD_PORT = int(os.environ.get("DASHBOARD_PORT", "8080"))

K_STEPS = int(os.environ.get("K_STEPS", "20"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "128"))
LR_INIT = float(os.environ.get("LR_INIT", "0.1"))
MOMENTUM = float(os.environ.get("MOMENTUM", "0.9"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "5e-4"))
NUM_CLASSES = int(os.environ.get("NUM_CLASSES", "100"))
TOTAL_SHARDS = int(os.environ.get("TOTAL_SHARDS", "3"))

HEARTBEAT_INTERVAL = int(os.environ.get("HEARTBEAT_INTERVAL", "5"))
HEAD_TIMEOUT = int(os.environ.get("HEAD_TIMEOUT", "25"))
# How long Head waits for slow workers before aggregating (PullParams can take minutes).
AGGREGATION_WAIT_TIMEOUT = float(os.environ.get("AGGREGATION_WAIT_TIMEOUT", "1800"))
# After this many seconds without heartbeat, worker is excluded from the sync barrier.
AGGREGATION_WORKER_TIMEOUT = float(os.environ.get("AGGREGATION_WORKER_TIMEOUT", "90"))
# Minimum workers required to commit a round when fault-tolerant mode kicks in.
MIN_WORKERS = int(os.environ.get("MIN_WORKERS", "2"))
# Heartbeat liveness: worker considered dead if silent longer than this (dashboard).
WORKER_LIVENESS_TIMEOUT = int(
    os.environ.get("WORKER_LIVENESS_TIMEOUT", os.environ.get("WORKER_TIMEOUT", "120"))
)
WORKER_TIMEOUT = WORKER_LIVENESS_TIMEOUT
PAXOS_LEASE_SECONDS = int(os.environ.get("PAXOS_LEASE_SECONDS", "30"))
GRPC_TIMEOUT = float(os.environ.get("GRPC_TIMEOUT", "10.0"))
GRPC_MAX_MESSAGE_BYTES = int(os.environ.get("GRPC_MAX_MESSAGE_BYTES", str(128 * 1024 * 1024)))

BANDWIDTH_MBPS = int(os.environ.get("BANDWIDTH_MBPS", "100"))

# Full ResNet-18 PullParams ~45MB; slow cross-region links often need several minutes.
_DEFAULT_BULK_RPC_TIMEOUT = max(600.0, (45 * 8) / max(BANDWIDTH_MBPS, 1) * 5)
GRPC_BULK_RPC_TIMEOUT = float(os.environ.get("GRPC_BULK_RPC_TIMEOUT", str(_DEFAULT_BULK_RPC_TIMEOUT)))
# PushDelta blocks until all workers finish; client timeout must cover aggregation wait.
_DEFAULT_PUSH_RPC_TIMEOUT = max(GRPC_BULK_RPC_TIMEOUT, AGGREGATION_WAIT_TIMEOUT + 120.0)
GRPC_PUSH_RPC_TIMEOUT = float(os.environ.get("GRPC_PUSH_RPC_TIMEOUT", str(_DEFAULT_PUSH_RPC_TIMEOUT)))

SHARED_TOKEN = os.environ.get("SHARED_TOKEN", "your-secret-token")
DASHBOARD_USER = os.environ.get("DASHBOARD_USER", "admin")
DASHBOARD_PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "admin123")

TLS_CA_PATH = Path(os.environ.get("TLS_CA_PATH", CERTS_DIR / "ca.crt"))
TLS_CERT_PATH = Path(os.environ.get("TLS_CERT_PATH", CERTS_DIR / f"{NODE_ROLE}.crt"))
TLS_KEY_PATH = Path(os.environ.get("TLS_KEY_PATH", CERTS_DIR / f"{NODE_ROLE}.key"))

PAXOS_STATE_PATH = DATA_DIR / f"paxos_state_ps{MY_PS_ID}.json"

RETRY_MAX = int(os.environ.get("RETRY_MAX", "5"))
RETRY_BASE_SECONDS = float(os.environ.get("RETRY_BASE_SECONDS", "1.0"))
RETRY_MAX_SECONDS = float(os.environ.get("RETRY_MAX_SECONDS", "30.0"))


def my_ps_address() -> str:
    if 0 <= MY_PS_ID < len(PS_LIST):
        return PS_LIST[MY_PS_ID]
    return f"127.0.0.1:{PS_GRPC_PORT}"


def my_ps_sync_address() -> str:
    if 0 <= MY_PS_ID < len(PS_SYNC_LIST):
        return PS_SYNC_LIST[MY_PS_ID]
    return f"127.0.0.1:{PS_SYNC_PORT}"


def parse_host_port(address: str) -> tuple[str, int]:
    if ":" in address:
        host, port = address.rsplit(":", 1)
        return host, int(port)
    return address, PS_GRPC_PORT


def quorum_size() -> int:
    return len(PS_LIST) // 2 + 1
