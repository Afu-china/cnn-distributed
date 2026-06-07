"""Parameter serialization with custom binary format."""

from __future__ import annotations

import struct
from collections import OrderedDict
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _to_numpy(value: Any) -> np.ndarray:
    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def serialize_params(params: OrderedDict, use_fp16: bool = False) -> bytes:
    """Serialize params: [num_tensors][per tensor metadata + raw data]."""
    items = list(params.items())
    chunks = [struct.pack("!I", len(items))]
    for name, tensor in items:
        arr = np.ascontiguousarray(_to_numpy(tensor), dtype=np.float32)
        if use_fp16:
            arr = arr.astype(np.float16)
        name_bytes = name.encode("utf-8")
        dtype_str = "float16" if use_fp16 else "float32"
        dtype_bytes = dtype_str.encode("utf-8")
        shape = arr.shape
        header = struct.pack(
            "!H", len(name_bytes)
        ) + name_bytes
        header += struct.pack("!H", len(dtype_bytes)) + dtype_bytes
        header += struct.pack("!B", len(shape))
        for dim in shape:
            header += struct.pack("!i", int(dim))
        chunks.append(header)
        chunks.append(arr.tobytes())
    return b"".join(chunks)


def deserialize_params(data: bytes) -> OrderedDict:
    """Deserialize params; always returns float32 arrays."""
    offset = 0
    num_tensors = struct.unpack_from("!I", data, offset)[0]
    offset += 4
    result: OrderedDict[str, np.ndarray] = OrderedDict()
    for _ in range(num_tensors):
        name_len = struct.unpack_from("!H", data, offset)[0]
        offset += 2
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        dtype_len = struct.unpack_from("!H", data, offset)[0]
        offset += 2
        dtype_str = data[offset : offset + dtype_len].decode("utf-8")
        offset += dtype_len
        ndim = struct.unpack_from("!B", data, offset)[0]
        offset += 1
        shape = []
        for _ in range(ndim):
            dim = struct.unpack_from("!i", data, offset)[0]
            offset += 4
            shape.append(dim)
        count = int(np.prod(shape)) if shape else 1
        if dtype_str == "float16":
            arr = np.frombuffer(data, dtype=np.float16, count=count, offset=offset)
            offset += count * 2
            arr = arr.astype(np.float32)
        else:
            arr = np.frombuffer(data, dtype=np.float32, count=count, offset=offset)
            offset += count * 4
        if shape:
            arr = arr.reshape(shape)
        result[name] = np.array(arr, copy=True)
    return result
