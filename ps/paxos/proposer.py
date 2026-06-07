"""Multi-Paxos proposer with majority quorum."""

from __future__ import annotations

import logging
import time
from typing import Callable

from common import config
from ps.paxos.acceptor import Acceptor
from ps.paxos.peer_client import PeerClient

logger = logging.getLogger(__name__)


class Proposer:
    def __init__(
        self,
        ps_id: int,
        acceptor: Acceptor,
        peers: list[PeerClient],
        on_step_down: Callable[[], None] | None = None,
    ) -> None:
        self.ps_id = ps_id
        self.acceptor = acceptor
        self.peers = peers
        self.on_step_down = on_step_down
        self.proposal_number = (ps_id + 1) * 1_000_000
        self.is_head = False
        self.last_accept_time = 0.0
        self.quorum = config.quorum_size()

    def _next_proposal_number(self) -> int:
        self.proposal_number += len(config.PS_LIST)
        return self.proposal_number

    def _lease_valid(self) -> bool:
        return self.is_head and (time.time() - self.last_accept_time) < config.PAXOS_LEASE_SECONDS

    def step_down(self) -> None:
        if self.is_head:
            logger.info("PS%d stepping down as Head", self.ps_id)
        self.is_head = False
        self._next_proposal_number()
        if self.on_step_down:
            self.on_step_down()

    def _prepare_phase(self, slot: int, proposal_number: int) -> tuple[bool, bytes]:
        ok_count = 0
        highest_value = b""
        highest_accepted = 0
        responses = []

        local_ok, accepted_proposal, accepted_value, _ = self.acceptor.prepare(slot, proposal_number)
        if local_ok:
            ok_count += 1
            if accepted_proposal >= highest_accepted and accepted_value:
                highest_accepted = accepted_proposal
                highest_value = accepted_value
        responses.append(local_ok)

        for peer in self.peers:
            try:
                resp = peer.prepare(slot, proposal_number)
                if resp.ok:
                    ok_count += 1
                    if resp.accepted_proposal >= highest_accepted and resp.accepted_value:
                        highest_accepted = resp.accepted_proposal
                        highest_value = resp.accepted_value
                elif resp.promise_number > proposal_number:
                    self.proposal_number = max(self.proposal_number, resp.promise_number)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Prepare to peer %s failed: %s", peer.address, exc)

        if ok_count >= self.quorum:
            return True, highest_value
        return False, b""

    def _accept_phase(self, slot: int, proposal_number: int, value: bytes) -> bool:
        ok_count = 0
        local_ok, promised = self.acceptor.accept(slot, proposal_number, value)
        if local_ok:
            ok_count += 1
        elif promised > proposal_number:
            self.proposal_number = max(self.proposal_number, promised)

        for peer in self.peers:
            try:
                resp = peer.accept(slot, proposal_number, value)
                if resp.ok:
                    ok_count += 1
                elif resp.promised_number > proposal_number:
                    self.proposal_number = max(self.proposal_number, resp.promised_number)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Accept to peer %s failed: %s", peer.address, exc)

        return ok_count >= self.quorum

    def propose(self, slot: int, value: bytes) -> bool:
        proposal_number = self.proposal_number
        if not self._lease_valid():
            ok, highest_value = self._prepare_phase(slot, proposal_number)
            if not ok:
                self.step_down()
                return False
            if highest_value:
                value = highest_value

        if self._accept_phase(slot, proposal_number, value):
            self.last_accept_time = time.time()
            self.is_head = True
            return True

        self.step_down()
        return False
