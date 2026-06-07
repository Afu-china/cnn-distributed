"""Exponential backoff retry helper."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from common import config

logger = logging.getLogger(__name__)
T = TypeVar("T")


def retry_call(fn: Callable[[], T], description: str = "rpc") -> T:
    delay = config.RETRY_BASE_SECONDS
    last_exc: Exception | None = None
    for attempt in range(config.RETRY_MAX):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("%s failed attempt %s/%s: %s", description, attempt + 1, config.RETRY_MAX, exc)
            if attempt + 1 >= config.RETRY_MAX:
                break
            time.sleep(min(delay, config.RETRY_MAX_SECONDS))
            delay = min(delay * 2, config.RETRY_MAX_SECONDS)
    assert last_exc is not None
    raise last_exc
