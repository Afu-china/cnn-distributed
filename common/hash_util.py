"""Hash helpers for UpdateOperation."""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np


def hash_params(params: OrderedDict) -> str:
    digest = hashlib.sha256()
    for name in sorted(params.keys()):
        arr = np.ascontiguousarray(params[name], dtype=np.float32)
        digest.update(name.encode("utf-8"))
        digest.update(arr.tobytes())
    return digest.hexdigest()
