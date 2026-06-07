"""Training gRPC service for PS Head."""

from __future__ import annotations

import logging
import threading
import time

import training_pb2 as pb2
import training_pb2_grpc as pb2_grpc
from common import config, hash_util, serializer, types
from ps.aggregator import Aggregator
from ps.param_sync import ParamSync
from ps.paxos.runtime import PaxosRuntime

logger = logging.getLogger(__name__)


class TrainingServiceServicer(pb2_grpc.TrainingServiceServicer):
    def __init__(
        self,
        ps_id: int,
        aggregator: Aggregator,
        paxos: PaxosRuntime,
        param_sync: ParamSync,
        dashboard_hook=None,
    ) -> None:
        self.ps_id = ps_id
        self.aggregator = aggregator
        self.paxos = paxos
        self.param_sync = param_sync
        self.dashboard_hook = dashboard_hook
        self._worker_last_seen: dict[int, float] = {}
        self._lock = threading.RLock()
        self._params_cache_round: int = -1
        self._params_cache_bytes: bytes | None = None
        self._stop = threading.Event()
        self._barrier_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._barrier_thread and self._barrier_thread.is_alive():
            return
        self._barrier_thread = threading.Thread(target=self._barrier_loop, daemon=True)
        self._barrier_thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _emit(self, event: dict) -> None:
        if self.dashboard_hook:
            try:
                self.dashboard_hook(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("dashboard hook failed: %s", exc)

    def alive_workers(self) -> set[int]:
        now = time.time()
        all_ids = set(range(len(config.WORKER_LIST)))
        with self._lock:
            alive: set[int] = set()
            for wid in all_ids:
                last = self._worker_last_seen.get(wid)
                if last is None or now - last < config.AGGREGATION_WORKER_TIMEOUT:
                    alive.add(wid)
            return alive

    def _refresh_worker_liveness(self) -> set[int]:
        alive = self.alive_workers()
        self.aggregator.set_active_workers(alive)
        for wid in range(len(config.WORKER_LIST)):
            online = wid in alive
            self._emit({"type": "worker_status", "worker_id": wid, "online": online})
        return alive

    def _commit_round(self, sync_round: int, start: float | None = None) -> bool:
        with self._lock:
            if sync_round <= self.aggregator.sync_round:
                return True
            if not self.paxos.am_i_head():
                return False
            alive = self.alive_workers()
            self.aggregator.set_active_workers(alive)
            if not self.aggregator.ready_to_aggregate(sync_round, alive):
                return False

            submitted = self.aggregator.submitted_workers(sync_round)
            avg_delta = self.aggregator.aggregate()
            slot = self.paxos.commit_slot + 1
            op = types.UpdateOperation(
                slot=slot,
                delta_hash=hash_util.hash_params(avg_delta),
                sync_round=sync_round,
                learning_rate=self.aggregator.learning_rate,
            )

            if not self.paxos.propose_update(op):
                self.aggregator.notify_workers(sync_round, False, "paxos failed")
                return False

            self.aggregator.apply_delta(avg_delta)
            self.aggregator.commit_round(sync_round, self.aggregator.learning_rate)
            self._params_cache_bytes = None
            self._params_cache_round = -1

        delta_bytes = serializer.serialize_params(avg_delta, use_fp16=True)
        self.param_sync.sync_delta_to_backups(sync_round, slot, delta_bytes)
        self.aggregator.notify_workers(sync_round, True, "ok")

        elapsed_ms = int((time.time() - start) * 1000) if start else 0
        logger.info(
            "Aggregated sync_round=%d with workers %s (alive=%s, slot=%d)",
            sync_round,
            sorted(submitted),
            sorted(alive),
            slot,
        )
        self._emit(
            {
                "type": "sync_round",
                "sync_round": sync_round,
                "slot": slot,
                "transfer_ms": elapsed_ms,
                "head_id": self.ps_id,
            }
        )
        return True

    def _maybe_aggregate(self, sync_round: int, start: float | None = None) -> bool:
        if self._commit_round(sync_round, start=start):
            return True
        return False

    def _barrier_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(config.HEARTBEAT_INTERVAL)
            if not self.paxos.am_i_head():
                continue
            alive = self._refresh_worker_liveness()
            pending = self.aggregator.pending_round
            if pending is None:
                continue
            if self.aggregator.ready_to_aggregate(pending, alive):
                self._commit_round(pending)

    def PullParams(self, request, context):  # noqa: N802
        sync_round = self.aggregator.sync_round
        with self._lock:
            if self._params_cache_bytes is None or self._params_cache_round != sync_round:
                params = self.aggregator.get_params()
                self._params_cache_bytes = serializer.serialize_params(params, use_fp16=False)
                self._params_cache_round = sync_round
                logger.info(
                    "PullParams cached %d bytes for sync_round=%d (worker=%d requested=%d)",
                    len(self._params_cache_bytes),
                    sync_round,
                    request.worker_id,
                    request.sync_round,
                )
            return pb2.PullParamsResponse(params_bytes=self._params_cache_bytes)

    def PushDelta(self, request, context):  # noqa: N802
        if not self.paxos.am_i_head():
            return pb2.PushDeltaResponse(accepted=False, message="not head")

        start = time.time()
        try:
            delta = serializer.deserialize_params(request.delta_bytes)
        except Exception as exc:  # noqa: BLE001
            return pb2.PushDeltaResponse(accepted=False, message=f"bad delta: {exc}")

        sync_round = request.sync_round
        worker_id = request.worker_id

        if sync_round <= self.aggregator.sync_round:
            return pb2.PushDeltaResponse(accepted=True, message="ok")

        with self._lock:
            self._worker_last_seen[worker_id] = time.time()

        self._refresh_worker_liveness()

        try:
            self.aggregator.collect(worker_id, sync_round, delta)
        except ValueError as exc:
            return pb2.PushDeltaResponse(accepted=False, message=str(exc))

        if self._maybe_aggregate(sync_round, start=start):
            return pb2.PushDeltaResponse(accepted=True, message="ok")

        return pb2.PushDeltaResponse(accepted=True, message="pending")

    def WorkerHeartbeat(self, request, context):  # noqa: N802
        with self._lock:
            self._worker_last_seen[request.worker_id] = time.time()
        self._refresh_worker_liveness()
        pending = self.aggregator.pending_round
        if pending is not None and self.paxos.am_i_head():
            self._maybe_aggregate(pending)

        head = self.paxos.get_head_address() or ""
        self._emit({"type": "worker_heartbeat", "worker_id": request.worker_id, "sync_round": request.sync_round})
        if request.avg_loss > 0:
            self._emit(
                {
                    "type": "loss",
                    "worker_id": request.worker_id,
                    "sync_round": request.sync_round,
                    "loss": request.avg_loss,
                }
            )
        return pb2.WorkerHeartbeatResponse(head_address=head)


def add_training_service(server, servicer: TrainingServiceServicer) -> None:
    pb2_grpc.add_TrainingServiceServicer_to_server(servicer, server)
