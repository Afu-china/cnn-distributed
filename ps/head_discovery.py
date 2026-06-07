"""Head discovery for workers."""

from __future__ import annotations

import logging

from common import config, retry
from ps.paxos.peer_client import PeerClient

logger = logging.getLogger(__name__)


def get_head_address() -> tuple[str, int] | None:
    best_term = -1
    best_address: str | None = None
    for idx, addr in enumerate(config.PS_LIST):
        client = PeerClient(idx, addr)
        try:
            def call():
                return client.query_head()

            reply = retry.retry_call(call, f"QueryHead->{addr}")
            if reply.head_address and reply.term >= best_term:
                best_term = reply.term
                best_address = reply.head_address
        except Exception as exc:  # noqa: BLE001
            logger.warning("QueryHead failed for %s: %s", addr, exc)
        finally:
            client.close()

    if not best_address:
        return None
    host, port = config.parse_host_port(best_address)
    return host, port
