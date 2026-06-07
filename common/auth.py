"""Bearer token authentication for gRPC."""

from __future__ import annotations

import grpc

from common import config


def auth_metadata() -> tuple[tuple[str, str], ...]:
    return (("authorization", f"Bearer {config.SHARED_TOKEN}"),)


class AuthServerInterceptor(grpc.ServerInterceptor):
    def intercept_service(self, continuation, handler_call_details):
        metadata = dict(handler_call_details.invocation_metadata or [])
        token = metadata.get("authorization", "")
        expected = f"Bearer {config.SHARED_TOKEN}"
        if token != expected:
            def abort(request, context):
                context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid token")

            return grpc.unary_unary_rpc_method_handler(abort)
        return continuation(handler_call_details)
