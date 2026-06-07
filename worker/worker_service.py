"""Optional worker-side service placeholder."""

from __future__ import annotations


def health() -> dict:
    return {"status": "ok", "role": "worker"}
