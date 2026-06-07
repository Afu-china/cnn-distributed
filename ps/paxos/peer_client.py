"""gRPC client for Paxos peer communication."""

from __future__ import annotations

import logging

import grpc

from common import auth, config, retry, tls
import ps_consensus_pb2 as pb2
import ps_consensus_pb2_grpc as pb2_grpc

logger = logging.getLogger(__name__)


def _channel(address: str) -> grpc.Channel:
    options = tls.get_grpc_options()
    creds = tls.get_client_credentials()
    if creds:
        return grpc.secure_channel(address, creds, options=options)
    return grpc.insecure_channel(address, options=options)


class PeerClient:
    def __init__(self, ps_id: int, address: str) -> None:
        self.ps_id = ps_id
        self.address = address
        self._channel = _channel(address)
        self._stub = pb2_grpc.PaxosServiceStub(self._channel)

    def prepare(self, slot: int, proposal_number: int) -> pb2.PrepareResponse:
        def call():
            return self._stub.Prepare(
                pb2.PrepareRequest(slot=slot, proposal_number=proposal_number),
                timeout=config.GRPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )

        return retry.retry_call(call, f"Prepare->{self.address}")

    def accept(self, slot: int, proposal_number: int, value: bytes) -> pb2.AcceptResponse:
        def call():
            return self._stub.Accept(
                pb2.AcceptRequest(slot=slot, proposal_number=proposal_number, value=value),
                timeout=config.GRPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )

        return retry.retry_call(call, f"Accept->{self.address}")

    def heartbeat(self, term: int, head_id: int) -> pb2.LeaderHeartbeat:
        def call():
            return self._stub.Heartbeat(
                pb2.LeaderHeartbeat(term=term, head_id=head_id),
                timeout=config.GRPC_TIMEOUT,
                metadata=auth.auth_metadata(),
            )

        return retry.retry_call(call, f"Heartbeat->{self.address}")

    def query_head(self) -> pb2.HeadReply:
        def call():
            return self._stub.QueryHead(pb2.HeadQuery(), timeout=config.GRPC_TIMEOUT, metadata=auth.auth_metadata())

        return retry.retry_call(call, f"QueryHead->{self.address}")

    def close(self) -> None:
        self._channel.close()
