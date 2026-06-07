"""Paxos acceptor state per slot."""

from __future__ import annotations

import threading
from typing import Any


class Acceptor:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.promised_number: dict[int, int] = {}
        self.accepted_number: dict[int, int] = {}
        self.accepted_value: dict[int, bytes] = {}

    def prepare(self, slot: int, proposal_number: int) -> tuple[bool, int, bytes, int]:
        with self._lock:
            promised = self.promised_number.get(slot, 0)
            if proposal_number <= promised:
                return False, self.accepted_number.get(slot, 0), self.accepted_value.get(slot, b""), promised
            self.promised_number[slot] = proposal_number
            return (
                True,
                self.accepted_number.get(slot, 0),
                self.accepted_value.get(slot, b""),
                proposal_number,
            )

    def accept(self, slot: int, proposal_number: int, value: bytes) -> tuple[bool, int]:
        with self._lock:
            promised = self.promised_number.get(slot, 0)
            if proposal_number < promised:
                return False, promised
            self.promised_number[slot] = proposal_number
            self.accepted_number[slot] = proposal_number
            self.accepted_value[slot] = value
            return True, proposal_number

    def export_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "promised_number": {str(k): v for k, v in self.promised_number.items()},
                "accepted_number": {str(k): v for k, v in self.accepted_number.items()},
                "accepted_value": {str(k): v.decode("latin1") for k, v in self.accepted_value.items()},
            }

    def import_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.promised_number = {int(k): int(v) for k, v in state.get("promised_number", {}).items()}
            self.accepted_number = {int(k): int(v) for k, v in state.get("accepted_number", {}).items()}
            self.accepted_value = {
                int(k): v.encode("latin1") if isinstance(v, str) else v
                for k, v in state.get("accepted_value", {}).items()
            }

    def max_slot(self) -> int:
        with self._lock:
            slots = set(self.accepted_number.keys()) | set(self.promised_number.keys())
            return max(slots) if slots else 0
