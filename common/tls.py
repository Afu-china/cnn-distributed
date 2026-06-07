"""TLS credential helpers for gRPC."""

from __future__ import annotations

import logging
from pathlib import Path

import grpc

from common import config

logger = logging.getLogger(__name__)


def _read(path: Path) -> bytes:
    if not path.exists():
        logger.warning("TLS file missing: %s", path)
        return b""
    return path.read_bytes()


def get_server_credentials() -> grpc.ServerCredentials | None:
    ca = _read(config.TLS_CA_PATH)
    cert = _read(config.TLS_CERT_PATH)
    key = _read(config.TLS_KEY_PATH)
    if not cert or not key:
        return None
    if ca:
        return grpc.ssl_server_credentials([(key, cert)], root_certificates=ca, require_client_auth=False)
    return grpc.ssl_server_credentials([(key, cert)])


def get_grpc_options() -> list[tuple[str, int]]:
    """Raise gRPC message size limit for full-model PullParams (~45MB)."""
    return [
        ("grpc.max_send_message_length", config.GRPC_MAX_MESSAGE_BYTES),
        ("grpc.max_receive_message_length", config.GRPC_MAX_MESSAGE_BYTES),
    ]


def get_client_credentials() -> grpc.ChannelCredentials | None:
    ca = _read(config.TLS_CA_PATH)
    cert = _read(config.TLS_CERT_PATH)
    key = _read(config.TLS_KEY_PATH)
    if not ca:
        return None
    if cert and key:
        return grpc.ssl_channel_credentials(
            root_certificates=ca,
            private_key=key,
            certificate_chain=cert,
        )
    return grpc.ssl_channel_credentials(root_certificates=ca)
