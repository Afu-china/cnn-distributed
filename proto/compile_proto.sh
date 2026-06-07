#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/training.proto
python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/ps_consensus.proto
python -m grpc_tools.protoc -Iproto --python_out=. --grpc_python_out=. proto/param_sync.proto
python proto/fix_imports.py
echo "Proto compiled successfully."
