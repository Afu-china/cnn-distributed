"""Shared datatypes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class UpdateOperation:
    slot: int
    delta_hash: str
    sync_round: int
    learning_rate: float

    def serialize(self) -> bytes:
        return json.dumps(asdict(self)).encode("utf-8")

    @classmethod
    def deserialize(cls, data: bytes) -> "UpdateOperation":
        obj = json.loads(data.decode("utf-8"))
        return cls(
            slot=int(obj["slot"]),
            delta_hash=str(obj["delta_hash"]),
            sync_round=int(obj["sync_round"]),
            learning_rate=float(obj["learning_rate"]),
        )
