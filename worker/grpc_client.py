"""gRPC client for worker -> Head communication."""

from __future__ import annotations

import logging

import grpc

from common import auth, config, retry, tls
import training_pb2 as pb2
import training_pb2_grpc as pb2_grpc

logger = logging.getLogger(__name__)


class TrainingClient:
    def __init__(self, address: str) -> None:
        self.address = address
        self._channel = self._build_channel(address)
        self._stub = pb2_grpc.TrainingServiceStub(self._channel)

    def _build_channel(self, address: str) -> grpc.Channel:
        options = tls.get_grpc_options()
        creds = tls.get_client_credentials()
        if creds:
            return grpc.secure_channel(address, creds, options=options)
        return grpc.insecure_channel(address, options=options)

    def reconnect(self, address: str) -> None:
        self.close()
        self.address = address
        self._channel = self._build_channel(address)
        self._stub = pb2_grpc.TrainingServiceStub(self._channel)

    def pull_params(self, worker_id: int, sync_round: int) -> bytes:
        def call():
            resp = self._stub.PullParams(
                pb2.PullParamsRequest(worker_id=worker_id, sync_round=sync_round),
                timeout=config.GRPC_BULK_RPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )
            return resp.params_bytes

        return retry.retry_call(call, f"PullParams->{self.address}")

    def push_delta(self, worker_id: int, sync_round: int, delta_bytes: bytes) -> pb2.PushDeltaResponse:
        def call():
            return self._stub.PushDelta(
                pb2.PushDeltaRequest(worker_id=worker_id, sync_round=sync_round, delta_bytes=delta_bytes),
                timeout=config.GRPC_PUSH_RPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )

        return retry.retry_call(call, f"PushDelta->{self.address}")

    def heartbeat(self, worker_id: int, sync_round: int, avg_loss: float = 0.0) -> str:
        def call():
            resp = self._stub.WorkerHeartbeat(
                pb2.WorkerHeartbeat(worker_id=worker_id, sync_round=sync_round, avg_loss=avg_loss),
                timeout=max(config.GRPC_TIMEOUT, 60.0),
                metadata=auth.auth_metadata(),
            )
            return resp.head_address

        return retry.retry_call(call, f"WorkerHeartbeat->{self.address}")

    def close(self) -> None:
        self._channel.close()
