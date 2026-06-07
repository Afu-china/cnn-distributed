"""Paxos unit tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import ps_consensus_pb2 as pb2
from ps.paxos.acceptor import Acceptor
from ps.paxos.proposer import Proposer


def test_acceptor_prepare_reject_lower_proposal():
    acc = Acceptor()
    ok, _, _, promised = acc.prepare(1, 5)
    assert ok is True
    assert promised == 5
    ok2, _, _, promised2 = acc.prepare(1, 3)
    assert ok2 is False
    assert promised2 == 5


def test_acceptor_accept_requires_promise():
    acc = Acceptor()
    acc.prepare(1, 10)
    ok, _ = acc.accept(1, 10, b"value")
    assert ok is True
    ok2, promised = acc.accept(1, 9, b"other")
    assert ok2 is False
    assert promised == 10


def test_proposer_majority_accept():
    acc = Acceptor()
    peer_ok = MagicMock()
    peer_ok.prepare.return_value = pb2.PrepareResponse(ok=True, accepted_proposal=0, accepted_value=b"", promise_number=1000001)
    peer_ok.accept.return_value = pb2.AcceptResponse(ok=True, promised_number=1000001)

    proposer = Proposer(ps_id=0, acceptor=acc, peers=[peer_ok, peer_ok])
    proposer.is_head = True
    assert proposer.propose(1, b"payload") is True


def test_proposer_step_down_on_prepare_failure():
    acc = Acceptor()
    peer_fail = MagicMock()
    peer_fail.prepare.return_value = pb2.PrepareResponse(ok=False, accepted_proposal=0, accepted_value=b"", promise_number=9999999)
    peer_fail.accept.return_value = pb2.AcceptResponse(ok=False, promised_number=9999999)

    stepped = {"called": False}

    def on_step_down():
        stepped["called"] = True

    proposer = Proposer(ps_id=0, acceptor=acc, peers=[peer_fail, peer_fail], on_step_down=on_step_down)
    assert proposer.propose(1, b"x") is False
    assert stepped["called"] is True
