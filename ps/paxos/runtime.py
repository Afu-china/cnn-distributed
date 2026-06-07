"""Paxos runtime integrating acceptor, proposer, and leader election."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import grpc

from common import auth, config, tls, types
from common.types import UpdateOperation
import ps_consensus_pb2 as pb2
import ps_consensus_pb2_grpc as pb2_grpc
from ps.paxos.acceptor import Acceptor
from ps.paxos.leader_election import LeaderElection
from ps.paxos.log_manager import LogManager
from ps.paxos.peer_client import PeerClient
from ps.paxos.proposer import Proposer

logger = logging.getLogger(__name__)


class PaxosRuntime:
    def __init__(
        self,
        ps_id: int,
        fresh: bool = False,
        on_head_change: Callable[[bool, int], None] | None = None,
    ) -> None:
        self.ps_id = ps_id
        self.acceptor = Acceptor()
        self.log_manager = LogManager(config.PAXOS_STATE_PATH, fresh=fresh)
        self.log_manager.load_state(self.acceptor)

        self.peers: list[PeerClient] = []
        for idx, addr in enumerate(config.PS_LIST):
            if idx == ps_id:
                continue
            self.peers.append(PeerClient(idx, addr))

        self.election = LeaderElection(ps_id, self.peers, on_head_change=on_head_change)
        self.proposer = Proposer(
            ps_id,
            self.acceptor,
            self.peers,
            on_step_down=self.election.step_down,
        )
        self.current_slot = self.acceptor.max_slot()
        self.commit_slot = self.current_slot
        self._lock = threading.RLock()
        self._hb_thread: threading.Thread | None = None
        self._stop = threading.Event()

    def am_i_head(self) -> bool:
        return self.election.am_i_head()

    def get_head_address(self) -> str | None:
        return self.election.get_head_address()

    def propose_update(self, op: UpdateOperation) -> bool:
        with self._lock:
            slot = self.current_slot + 1
            value = op.serialize()
            self.proposer.is_head = self.election.is_head
            success = self.proposer.propose(slot, value)
            if success:
                self.current_slot = slot
                self.commit_slot = slot
                self.log_manager.save_state(self.acceptor)
                self.election.is_head = True
            return success

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            if self.election.is_head:
                self.election.broadcast_heartbeat()
            time.sleep(config.HEARTBEAT_INTERVAL)

    def start(self) -> None:
        self.election.start()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.election.stop()
        for peer in self.peers:
            peer.close()


class PaxosServiceServicer(pb2_grpc.PaxosServiceServicer):
    def __init__(self, runtime: PaxosRuntime) -> None:
        self.runtime = runtime
        self.acceptor = runtime.acceptor
        self.election = runtime.election
        self.log_manager = runtime.log_manager

    def Prepare(self, request, context):  # noqa: N802
        ok, accepted_proposal, accepted_value, promise_number = self.acceptor.prepare(
            request.slot, request.proposal_number
        )
        if ok:
            self.log_manager.save_state(self.acceptor)
        return pb2.PrepareResponse(
            ok=ok,
            accepted_proposal=accepted_proposal,
            accepted_value=accepted_value,
            promise_number=promise_number,
        )

    def Accept(self, request, context):  # noqa: N802
        ok, promised_number = self.acceptor.accept(request.slot, request.proposal_number, request.value)
        if ok:
            self.log_manager.save_state(self.acceptor)
            with self.runtime._lock:
                self.runtime.commit_slot = max(self.runtime.commit_slot, request.slot)
        return pb2.AcceptResponse(ok=ok, promised_number=promised_number)

    def Heartbeat(self, request, context):  # noqa: N802
        self.election.record_heartbeat(request.term, request.head_id)
        return pb2.LeaderHeartbeat(term=self.election.current_term, head_id=self.election.current_head_id or -1)

    def QueryHead(self, request, context):  # noqa: N802
        head_id = self.election.current_head_id
        if head_id is None:
            return pb2.HeadReply(head_address="", term=self.election.current_term)
        return pb2.HeadReply(head_address=config.PS_LIST[head_id], term=self.election.current_term)


def add_paxos_service(server: grpc.Server, runtime: PaxosRuntime) -> None:
    pb2_grpc.add_PaxosServiceServicer_to_server(PaxosServiceServicer(runtime), server)
