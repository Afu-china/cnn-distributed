"""Fix relative imports in generated gRPC modules."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "training_pb2_grpc.py",
    "ps_consensus_pb2_grpc.py",
    "param_sync_pb2_grpc.py",
]

PATTERNS = [
    (re.compile(r"^import training_pb2 as"), "from . import training_pb2 as"),
    (re.compile(r"^import ps_consensus_pb2 as"), "from . import ps_consensus_pb2 as"),
    (re.compile(r"^import param_sync_pb2 as"), "from . import param_sync_pb2 as"),
]


def fix_file(path: Path) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    for pattern, repl in PATTERNS:
        text = pattern.sub(repl, text)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    for name in FILES:
        fix_file(ROOT / name)
    init_path = ROOT / "__init__.py"
    if not init_path.exists():
        init_path.write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
