"""Parameter synchronization between Head and Backup PS nodes."""

from __future__ import annotations

import logging
import queue
import threading

import grpc

from common import auth, config, retry, serializer, tls
import param_sync_pb2 as pb2
import param_sync_pb2_grpc as pb2_grpc
from ps.aggregator import Aggregator

logger = logging.getLogger(__name__)


def _channel(address: str) -> grpc.Channel:
    options = tls.get_grpc_options()
    creds = tls.get_client_credentials()
    if creds:
        return grpc.secure_channel(address, creds, options=options)
    return grpc.insecure_channel(address, options=options)


class ParamSyncClient:
    def __init__(self, ps_id: int, address: str) -> None:
        self.ps_id = ps_id
        self.address = address
        self._channel = _channel(address)
        self._stub = pb2_grpc.ParamSyncServiceStub(self._channel)

    def sync_delta(self, sync_round: int, slot: int, delta_bytes: bytes) -> bool:
        def call():
            resp = self._stub.SyncDelta(
                pb2.DeltaSyncRequest(sync_round=sync_round, slot=slot, delta_bytes=delta_bytes),
                timeout=config.GRPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )
            return resp.ok

        return retry.retry_call(call, f"SyncDelta->{self.address}")

    def bootstrap(self, target_slot: int) -> tuple[bytes, int]:
        def call():
            return self._stub.Bootstrap(
                pb2.BootstrapRequest(target_slot=target_slot),
                timeout=config.GRPC_BULK_RPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )

        resp = retry.retry_call(call, f"Bootstrap->{self.address}")
        return resp.params_bytes, resp.max_slot

    def close(self) -> None:
        self._channel.close()


class ParamSync:
    def __init__(self, ps_id: int, aggregator: Aggregator) -> None:
        self.ps_id = ps_id
        self.aggregator = aggregator
        self.max_synced_slot = aggregator.sync_round
        self._clients: list[ParamSyncClient] = []
        for idx, addr in enumerate(config.PS_SYNC_LIST):
            if idx == ps_id:
                continue
            self._clients.append(ParamSyncClient(idx, addr))
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._retry_loop, daemon=True)
        self._worker.start()

    def sync_delta_to_backups(self, sync_round: int, slot: int, delta_bytes: bytes) -> None:
        self._queue.put((sync_round, slot, delta_bytes))

    def _retry_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sync_round, slot, delta_bytes = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            for client in self._clients:
                try:
                    if client.sync_delta(sync_round, slot, delta_bytes):
                        self.max_synced_slot = max(self.max_synced_slot, slot)
                    else:
                        self._queue.put((sync_round, slot, delta_bytes))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SyncDelta to PS%d failed: %s", client.ps_id, exc)
                    self._queue.put((sync_round, slot, delta_bytes))

    def bootstrap(self, target_slot: int):
        for client in self._clients:
            try:
                params_bytes, max_slot = client.bootstrap(target_slot)
                params = serializer.deserialize_params(params_bytes)
                self.aggregator.set_params(params)
                self.max_synced_slot = max(self.max_synced_slot, max_slot)
                logger.info("Bootstrapped params to slot %d from PS%d", max_slot, client.ps_id)
                return params
            except Exception as exc:  # noqa: BLE001
                logger.warning("Bootstrap from PS%d failed: %s", client.ps_id, exc)
        raise RuntimeError("bootstrap failed from all backups")

    def stop(self) -> None:
        self._stop.set()
        for client in self._clients:
            client.close()


class ParamSyncServiceServicer(pb2_grpc.ParamSyncServiceServicer):
    def __init__(self, aggregator: Aggregator) -> None:
        self.aggregator = aggregator
        self.max_slot = 0

    def SyncDelta(self, request, context):  # noqa: N802
        delta = serializer.deserialize_params(request.delta_bytes)
        self.aggregator.apply_delta(delta)
        self.aggregator.commit_round(request.sync_round, self.aggregator.learning_rate)
        self.max_slot = max(self.max_slot, request.slot)
        return pb2.DeltaSyncResponse(ok=True)

    def Bootstrap(self, request, context):  # noqa: N802
        params = self.aggregator.get_params()
        params_bytes = serializer.serialize_params(params, use_fp16=False)
        return pb2.BootstrapResponse(params_bytes=params_bytes, max_slot=self.max_slot)


def add_param_sync_service(server: grpc.Server, aggregator: Aggregator) -> ParamSyncServiceServicer:
    servicer = ParamSyncServiceServicer(aggregator)
    pb2_grpc.add_ParamSyncServiceServicer_to_server(servicer, server)
    return servicer
