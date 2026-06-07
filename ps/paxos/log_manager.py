"""Persist Paxos acceptor state to disk."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ps.paxos.acceptor import Acceptor

logger = logging.getLogger(__name__)


class LogManager:
    def __init__(self, path: Path, fresh: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if fresh and self.path.exists():
            self.path.unlink()
            logger.info("Cleared Paxos state at %s", self.path)

    def save_state(self, acceptor: Acceptor) -> None:
        data = acceptor.export_state()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.path)

    def load_state(self, acceptor: Acceptor) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            acceptor.import_state(data)
            logger.info("Loaded Paxos state from %s", self.path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load Paxos state: %s", exc)
