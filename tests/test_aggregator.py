"""Aggregator unit tests."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from common import config
from ps.aggregator import Aggregator


def _params() -> OrderedDict[str, np.ndarray]:
    return OrderedDict({"w": np.array([1.0, 2.0], dtype=np.float32)})


def test_aggregate_average():
    agg = Aggregator(_params(), num_workers=2)
    d1 = OrderedDict({"w": np.array([1.0, 1.0], dtype=np.float32)})
    d2 = OrderedDict({"w": np.array([3.0, 3.0], dtype=np.float32)})
    agg.collect(0, 1, d1)
    agg.collect(1, 1, d2)
    assert agg.received_all(1)
    avg = agg.aggregate()
    np.testing.assert_allclose(avg["w"], [2.0, 2.0])


def test_barrier_not_ready():
    agg = Aggregator(_params(), num_workers=3)
    agg.collect(0, 1, OrderedDict({"w": np.array([1.0, 1.0], dtype=np.float32)}))
    assert not agg.received_all(1)


def test_fault_tolerance_after_barrier_timeout(monkeypatch):
    monkeypatch.setattr(config, "AGGREGATION_WORKER_TIMEOUT", 0.0)
    monkeypatch.setattr(config, "MIN_WORKERS", 2)
    agg = Aggregator(_params(), num_workers=3)
    d1 = OrderedDict({"w": np.array([2.0, 2.0], dtype=np.float32)})
    d2 = OrderedDict({"w": np.array([4.0, 4.0], dtype=np.float32)})
    agg.collect(1, 1, d1)
    agg.collect(2, 1, d2)
    assert agg.ready_to_aggregate(1, {0, 1, 2})
    avg = agg.aggregate()
    np.testing.assert_allclose(avg["w"], [3.0, 3.0])


def test_apply_delta_updates_params():
    agg = Aggregator(_params(), num_workers=1)
    delta = OrderedDict({"w": np.array([0.5, -1.0], dtype=np.float32)})
    agg.apply_delta(delta)
    np.testing.assert_allclose(agg.get_params()["w"], [1.5, 1.0])
