"""Parameter Server main entry."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from collections import OrderedDict

import bootstrap_path  # noqa: F401
import grpc
import numpy as np
from concurrent import futures

from common import auth, config, tls
from common.model import get_resnet18
from ps.aggregator import Aggregator
from ps.param_sync import ParamSync, add_param_sync_service
from ps.paxos.runtime import PaxosRuntime, add_paxos_service
from ps.ps_service import TrainingServiceServicer, add_training_service

logger = logging.getLogger(__name__)


def _state_dict_to_ordered(model_torch) -> OrderedDict[str, np.ndarray]:
    result: OrderedDict[str, np.ndarray] = OrderedDict()
    for name, tensor in model_torch.state_dict().items():
        result[name] = tensor.detach().cpu().numpy().astype(np.float32)
    return result


def _on_head_change_factory(param_sync: ParamSync, paxos: PaxosRuntime, dashboard_hook):
    def _on_head_change(is_head: bool, head_id: int) -> None:
        if dashboard_hook:
            dashboard_hook({"type": "head_change", "head_id": head_id, "is_head": is_head})
        if is_head and paxos.commit_slot > param_sync.max_synced_slot:
            try:
                param_sync.bootstrap(paxos.commit_slot)
            except Exception as exc:  # noqa: BLE001
                logger.error("Bootstrap after head election failed: %s", exc)

    return _on_head_change


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed training PS node")
    parser.add_argument("--fresh", action="store_true", help="Clear Paxos state on startup")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    ps_id = config.MY_PS_ID
    logger.info("Starting PS node %d", ps_id)

    net = get_resnet18(config.NUM_CLASSES)
    params = _state_dict_to_ordered(net)
    aggregator = Aggregator(params, num_workers=len(config.WORKER_LIST))

    paxos = PaxosRuntime(ps_id, fresh=args.fresh)
    param_sync = ParamSync(ps_id, aggregator)

    dashboard_hook = None
    dashboard_thread = None
    if ps_id == int(getattr(config, "DASHBOARD_PS_ID", 0)):
        try:
            from dashboard.server import start_dashboard_thread, update_state

            dashboard_hook = update_state
            dashboard_thread = start_dashboard_thread()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dashboard not started: %s", exc)

    on_head_change = _on_head_change_factory(param_sync, paxos, dashboard_hook)
    paxos.election.on_head_change = on_head_change
    paxos.start()

    training_servicer = TrainingServiceServicer(ps_id, aggregator, paxos, param_sync, dashboard_hook)
    training_servicer.start()
    grpc_options = tls.get_grpc_options()
    main_server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=16),
        interceptors=[auth.AuthServerInterceptor()],
        options=grpc_options,
    )
    add_paxos_service(main_server, paxos)
    add_training_service(main_server, training_servicer)

    sync_server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        interceptors=[auth.AuthServerInterceptor()],
        options=grpc_options,
    )
    add_param_sync_service(sync_server, aggregator)

    host = "0.0.0.0"
    _, main_port = config.parse_host_port(config.my_ps_address())
    _, sync_port = config.parse_host_port(config.my_ps_sync_address())

    creds = tls.get_server_credentials()
    if creds:
        main_server.add_secure_port(f"{host}:{main_port}", creds)
        sync_server.add_secure_port(f"{host}:{sync_port}", creds)
    else:
        logger.warning("TLS credentials missing; using insecure ports")
        main_server.add_insecure_port(f"{host}:{main_port}")
        sync_server.add_insecure_port(f"{host}:{sync_port}")

    main_server.start()
    sync_server.start()
    logger.info("PS%d listening on %s:%d and sync %d", ps_id, host, main_port, sync_port)

    if dashboard_hook:
        dashboard_hook({"type": "ps_start", "ps_id": ps_id, "head_id": ps_id if paxos.am_i_head() else -1})

    try:
        main_server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down PS%d", ps_id)
    finally:
        training_servicer.stop()
        paxos.stop()
        param_sync.stop()
        main_server.stop(grace=5)
        sync_server.stop(grace=5)


if __name__ == "__main__":
    main()
