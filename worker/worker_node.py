"""Worker main training loop."""

from __future__ import annotations

import argparse
import copy
import logging
import sys
import threading
import time

import bootstrap_path  # noqa: F401

from common import config, serializer
from ps.head_discovery import get_head_address
from worker.data_loader import get_cifar100_loaders
from worker.grpc_client import TrainingClient
from worker.trainer import Trainer

logger = logging.getLogger(__name__)


class WorkerNode:
    def __init__(self, worker_id: int, max_rounds: int | None = None) -> None:
        self.worker_id = worker_id
        self.max_rounds = max_rounds
        self.trainer = Trainer(config.NUM_CLASSES)
        self.loader = get_cifar100_loaders(worker_id, config.TOTAL_SHARDS, str(config.DATA_DIR / "cifar100"))
        self.client: TrainingClient | None = None
        self.head_address: str | None = None
        self.sync_round = 0
        self._last_avg_loss = 0.0
        self._stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    def _connect_head(self) -> None:
        result = get_head_address()
        if not result:
            raise RuntimeError("no head PS available")
        host, port = result
        address = f"{host}:{port}"
        if self.client is None or self.head_address != address:
            logger.info("Worker%d connecting to Head %s", self.worker_id, address)
            if self.client:
                self.client.reconnect(address)
            else:
                self.client = TrainingClient(address)
            self.head_address = address

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.client:
                    new_head = self.client.heartbeat(self.worker_id, self.sync_round, self._last_avg_loss)
                    if new_head and new_head != self.head_address:
                        logger.info("Worker%d head changed: %s -> %s", self.worker_id, self.head_address, new_head)
                        self.client.reconnect(new_head)
                        self.head_address = new_head
            except Exception as exc:  # noqa: BLE001
                logger.warning("Worker%d heartbeat failed: %s", self.worker_id, exc)
                try:
                    self._connect_head()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(config.HEARTBEAT_INTERVAL)

    def _push_until_committed(self, sync_round: int, delta_bytes: bytes) -> bool:
        assert self.client is not None
        deadline = time.time() + config.AGGREGATION_WAIT_TIMEOUT * 2
        while time.time() < deadline and not self._stop.is_set():
            resp = self.client.push_delta(self.worker_id, sync_round, delta_bytes)
            if resp.accepted and resp.message == "ok":
                return True
            if resp.accepted and resp.message == "pending":
                logger.info(
                    "Worker%d waiting for peers on sync_round=%d",
                    self.worker_id,
                    sync_round,
                )
                time.sleep(config.HEARTBEAT_INTERVAL * 2)
                continue
            logger.warning("Worker%d push rejected: %s", self.worker_id, resp.message)
            if "not head" in resp.message.lower():
                time.sleep(config.RETRY_BASE_SECONDS)
                self._connect_head()
                continue
            return False
        logger.error(
            "Worker%d gave up waiting for sync_round=%d aggregation",
            self.worker_id,
            sync_round,
        )
        return False

    def run(self) -> None:
        self._connect_head()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

        round_count = 0
        while not self._stop.is_set():
            if self.max_rounds is not None and round_count >= self.max_rounds:
                break

            next_round = self.sync_round + 1
            try:
                self._connect_head()
                assert self.client is not None
                logger.info(
                    "Worker%d pulling params for sync_round=%d from %s (may take several minutes)",
                    self.worker_id,
                    next_round,
                    self.head_address,
                )
                params_bytes = self.client.pull_params(self.worker_id, next_round)
                logger.info(
                    "Worker%d pulled %d bytes for sync_round=%d",
                    self.worker_id,
                    len(params_bytes),
                    next_round,
                )
                params = serializer.deserialize_params(params_bytes)
                self.trainer.set_params(params)
                params_before = copy.deepcopy(self.trainer.get_params_numpy())

                logger.info("Worker%d training %d local steps (sync_round=%d)", self.worker_id, config.K_STEPS, next_round)
                avg_loss = self.trainer.train_local_steps(self.loader, k=config.K_STEPS)
                delta = self.trainer.compute_delta(params_before)
                delta_bytes = serializer.serialize_params(delta, use_fp16=True)

                if not self._push_until_committed(next_round, delta_bytes):
                    continue

                self.sync_round = next_round
                self._last_avg_loss = avg_loss
                try:
                    self.client.heartbeat(self.worker_id, self.sync_round, avg_loss)
                except Exception:  # noqa: BLE001
                    pass
                round_count += 1
                logger.info(
                    "Worker%d sync_round=%d avg_loss=%.4f lr=%.6f",
                    self.worker_id,
                    self.sync_round,
                    avg_loss,
                    self.trainer.learning_rate,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Worker%d round failed: %s", self.worker_id, exc)
                time.sleep(config.RETRY_BASE_SECONDS)
                try:
                    self._connect_head()
                except Exception:  # noqa: BLE001
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self.client:
            self.client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed training Worker node")
    parser.add_argument("--max-rounds", type=int, default=None, help="Stop after N sync rounds")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    worker_id = config.MY_WORKER_ID
    node = WorkerNode(worker_id, max_rounds=args.max_rounds)
    logger.info("Starting Worker %d", worker_id)
    try:
        node.run()
    except KeyboardInterrupt:
        logger.info("Worker%d shutting down", worker_id)
    finally:
        node.stop()


if __name__ == "__main__":
    main()
