"""BSP delta aggregator with barrier synchronization."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np

from common import config


class Aggregator:
    def __init__(self, params: OrderedDict[str, np.ndarray], num_workers: int = 3) -> None:
        self.params = params
        self.num_workers = num_workers
        self.active_workers: set[int] = set(range(num_workers))
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._delta_buffer: dict[int, OrderedDict[str, np.ndarray]] = {}
        self._pending_round: int | None = None
        self._pending_started_at: float | None = None
        self._round_results: dict[int, dict[str, Any]] = {}
        self.sync_round = 0
        self.learning_rate = 0.1

    def set_active_workers(self, workers: set[int]) -> None:
        with self._lock:
            if workers:
                self.active_workers = set(workers)

    def collect(self, worker_id: int, sync_round: int, delta: OrderedDict[str, np.ndarray]) -> None:
        with self._cond:
            if sync_round != self.sync_round + 1 and sync_round > self.sync_round:
                pass
            if sync_round <= self.sync_round:
                return
            if self._pending_round is None:
                self._pending_round = sync_round
                self._pending_started_at = time.time()
            elif self._pending_round != sync_round:
                raise ValueError(f"sync_round mismatch: expected {self._pending_round}, got {sync_round}")
            self._delta_buffer[worker_id] = delta
            self._cond.notify_all()

    def submitted_workers(self, sync_round: int) -> set[int]:
        with self._lock:
            if self._pending_round != sync_round:
                return set()
            return set(self._delta_buffer.keys())

    def ready_to_aggregate(self, sync_round: int, alive: set[int]) -> bool:
        """Return True when all alive workers submitted, or barrier timeout with enough deltas."""
        with self._lock:
            if self._pending_round != sync_round:
                return False
            submitted = set(self._delta_buffer.keys())
            min_workers = min(config.MIN_WORKERS, self.num_workers)
            if len(submitted) < min_workers:
                return False
            alive = {wid for wid in alive if 0 <= wid < self.num_workers}
            if alive and alive.issubset(submitted):
                return True
            if self._pending_started_at is None:
                return False
            elapsed = time.time() - self._pending_started_at
            if elapsed >= config.AGGREGATION_WORKER_TIMEOUT:
                return len(submitted) >= min_workers
            return False

    def received_all(self, sync_round: int) -> bool:
        return self.ready_to_aggregate(sync_round, self.active_workers)

    def wait_for_barrier(self, sync_round: int, timeout: float = 120.0) -> bool:
        with self._cond:
            end = time.time() + timeout
            while True:
                if self.ready_to_aggregate(sync_round, self.active_workers):
                    return True
                remaining = end - time.time()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)

    def aggregate(self) -> OrderedDict[str, np.ndarray]:
        with self._lock:
            if not self._delta_buffer:
                raise RuntimeError("no deltas to aggregate")
            names = next(iter(self._delta_buffer.values())).keys()
            avg: OrderedDict[str, np.ndarray] = OrderedDict()
            for name in names:
                stacked = np.stack([self._delta_buffer[w][name] for w in sorted(self._delta_buffer.keys())])
                avg[name] = stacked.mean(axis=0).astype(np.float32)
            return avg

    def apply_delta(self, delta: OrderedDict[str, np.ndarray]) -> None:
        with self._lock:
            for name, d in delta.items():
                self.params[name] = (self.params[name] + d).astype(np.float32)

    def commit_round(self, sync_round: int, lr: float) -> None:
        with self._lock:
            self.sync_round = sync_round
            self.learning_rate = lr
            self._delta_buffer.clear()
            self._pending_round = None
            self._pending_started_at = None

    def notify_workers(self, sync_round: int, success: bool, message: str = "") -> None:
        with self._lock:
            self._round_results[sync_round] = {"success": success, "message": message}
            self._cond.notify_all()

    def wait_result(self, sync_round: int, timeout: float = 180.0) -> tuple[bool, str]:
        with self._lock:
            end = time.time() + timeout
            while sync_round not in self._round_results:
                remaining = end - time.time()
                if remaining <= 0:
                    return False, "timeout waiting for aggregation"
                self._cond.wait(timeout=remaining)
            result = self._round_results.pop(sync_round)
            return result["success"], result.get("message", "")

    def get_params(self) -> OrderedDict[str, np.ndarray]:
        with self._lock:
            return OrderedDict((k, v.copy()) for k, v in self.params.items())

    def set_params(self, params: OrderedDict[str, np.ndarray]) -> None:
        with self._lock:
            self.params = OrderedDict((k, v.copy()) for k, v in params.items())

    @property
    def max_synced_slot(self) -> int:
        return self.sync_round

    @property
    def pending_round(self) -> int | None:
        with self._lock:
            return self._pending_round
