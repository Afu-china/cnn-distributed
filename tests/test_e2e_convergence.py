"""End-to-end convergence smoke test (lightweight)."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest

from common.serializer import deserialize_params, serialize_params
from ps.aggregator import Aggregator

torch = pytest.importorskip("torch")
from worker.trainer import Trainer  # noqa: E402


def test_serializer_roundtrip_fp16():
    params = OrderedDict({"w": np.random.randn(4, 4).astype(np.float32)})
    data = serialize_params(params, use_fp16=True)
    out = deserialize_params(data)
    np.testing.assert_allclose(out["w"], params["w"], rtol=1e-3, atol=1e-3)


def test_local_training_produces_delta():
    trainer = Trainer(num_classes=100)
    before = trainer.get_params_numpy()
    # tiny fake loader
    import torch

    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))

    class _Loader:
        def __iter__(self):
            return iter([(x, y)])

    loss = trainer.train_local_steps(_Loader(), k=2)
    delta = trainer.compute_delta(before)
    assert loss >= 0
    assert len(delta) == len(before)


def test_aggregator_multi_round_commit():
    agg = Aggregator(OrderedDict({"w": np.zeros(2, dtype=np.float32)}), num_workers=1)
    d = OrderedDict({"w": np.array([1.0, 1.0], dtype=np.float32)})
    agg.collect(0, 1, d)
    avg = agg.aggregate()
    agg.apply_delta(avg)
    agg.commit_round(1, 0.1)
    assert agg.sync_round == 1
