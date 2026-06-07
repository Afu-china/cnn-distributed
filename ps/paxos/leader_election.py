"""Head election via heartbeat timeout."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from common import config
from ps.paxos.peer_client import PeerClient

logger = logging.getLogger(__name__)


class LeaderElection:
    def __init__(
        self,
        ps_id: int,
        peers: list[PeerClient],
        on_head_change: Callable[[bool, int], None] | None = None,
    ) -> None:
        self.ps_id = ps_id
        self.peers = peers
        self.on_head_change = on_head_change
        self.current_term = 0
        self.current_head_id: int | None = None
        self.is_head = False
        self._last_heartbeat = time.time()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    def am_i_head(self) -> bool:
        with self._lock:
            return self.is_head

    def get_head_address(self) -> str | None:
        with self._lock:
            if self.current_head_id is None:
                return None
            return config.PS_LIST[self.current_head_id]

    def record_heartbeat(self, term: int, head_id: int) -> None:
        with self._lock:
            if term >= self.current_term:
                self.current_term = term
                self.current_head_id = head_id
                self._last_heartbeat = time.time()
                was_head = self.is_head
                self.is_head = head_id == self.ps_id
                if was_head != self.is_head and self.on_head_change:
                    self.on_head_change(self.is_head, head_id)

    def become_head(self) -> None:
        with self._lock:
            self.current_term += 1
            self.current_head_id = self.ps_id
            self.is_head = True
            self._last_heartbeat = time.time()
            logger.info("PS%d elected as Head term=%d", self.ps_id, self.current_term)
            if self.on_head_change:
                self.on_head_change(True, self.ps_id)

    def step_down(self) -> None:
        with self._lock:
            if self.is_head:
                logger.info("PS%d relinquishing Head role", self.ps_id)
            self.is_head = False

    def _pick_smallest_alive_head(self) -> int:
        alive = {self.ps_id}
        for peer in self.peers:
            try:
                peer.query_head()
                alive.add(peer.ps_id)
            except Exception:  # noqa: BLE001
                continue
        return min(alive)

    def _monitor_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(config.HEARTBEAT_INTERVAL)
            with self._lock:
                elapsed = time.time() - self._last_heartbeat
                if elapsed < config.HEAD_TIMEOUT:
                    continue
                new_head_id = self._pick_smallest_alive_head()
                self.current_term += 1
                self.current_head_id = new_head_id
                was_head = self.is_head
                self.is_head = new_head_id == self.ps_id
                self._last_heartbeat = time.time()
                logger.warning(
                    "Head heartbeat timeout; new head PS%d term=%d",
                    new_head_id,
                    self.current_term,
                )
                if was_head != self.is_head and self.on_head_change:
                    self.on_head_change(self.is_head, new_head_id)

    def start(self) -> None:
        if self._monitor_thread and self._monitor_thread.is_alive():
            return
        if self.ps_id == 0:
            self.become_head()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def stop(self) -> None:
        self._stop.set()

    def broadcast_heartbeat(self) -> None:
        if not self.is_head:
            return
        # Head does not receive its own Heartbeat RPC; keep lease alive locally.
        with self._lock:
            self._last_heartbeat = time.time()
        for peer in self.peers:
            try:
                peer.heartbeat(self.current_term, self.ps_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Heartbeat to %s failed: %s", peer.address, exc)
