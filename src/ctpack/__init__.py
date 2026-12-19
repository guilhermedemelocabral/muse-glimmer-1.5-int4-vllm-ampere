"""Packing helpers for compressed-tensors ``pack-quantized`` int4/int8 weights and safetensors indexes.

Symmetric round-to-nearest quantization with per-channel or per-group scales, the ``pack-quantized`` int32 packing
(each signed value shifted by ``2**(bits-1)`` and packed LSB-first along the input dimension, as compressed-tensors
stores it), the inverse, and an index builder that reads only safetensors headers.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch as _torch
except ImportError:  # pragma: no cover - optional runtime dependency
    _torch = None  # type: ignore[assignment]

MAX_HEADER_BYTES = 256 * 1024 * 1024


def header_length(prefix: bytes) -> int:
    """Length of the JSON header, read from the first eight bytes of a safetensors file."""
    if len(prefix) < 8:
        raise ValueError(f"short prefix: {len(prefix)} bytes, expected 8")
    (n,) = struct.unpack("<Q", prefix[:8])
    if n <= 0 or n > MAX_HEADER_BYTES:
        raise ValueError(f"header length out of range: {n}")
    return n


def parse_header(blob: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """(tensors, metadata) from the first bytes of a safetensors file (prefix plus JSON header; extra bytes ignored)."""
    n = header_length(blob)
    raw = blob[8 : 8 + n]
    if len(raw) < n:
        raise ValueError(f"truncated header: {len(raw)} of {n} bytes")
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("the header is not a JSON object")
    metadata = doc.pop("__metadata__", None) or {}
    for name, info in doc.items():
        if not isinstance(info, dict) or "dtype" not in info or "data_offsets" not in info:
            raise ValueError(f"tensor without dtype/data_offsets: {name}")
    return doc, metadata


def tensor_nbytes(info: Mapping[str, Any]) -> int:
    start, end = info["data_offsets"]
    return int(end) - int(start)


SUPPORTED_NUM_BITS: tuple[int, ...] = (4, 8)


SUPPORTED_GROUP_SIZES: tuple[int, ...] = (-1, 32, 64, 128)


def _is_torch_tensor(value: Any) -> bool:
    return _torch is not None and isinstance(value, _torch.Tensor)


def _validate_num_bits(num_bits: int) -> int:
    if isinstance(num_bits, bool) or not isinstance(num_bits, int):
        raise ValueError(f"num_bits must be an int in {SUPPORTED_NUM_BITS}, got {num_bits!r}")
    if num_bits not in SUPPORTED_NUM_BITS:
        raise ValueError(
            f"Unsupported num_bits={num_bits}; supported values are {SUPPORTED_NUM_BITS}"
        )
    return num_bits


def _normalize_group_size(
    group_size: int | None,
    *,
    allowed_group_sizes: Sequence[int] | None = SUPPORTED_GROUP_SIZES,
) -> int:
    if group_size is None:
        gs = -1
    elif isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"group_size must be an int or None, got {group_size!r}")
    else:
        gs = group_size
    if gs != -1 and gs <= 0:
        raise ValueError(f"group_size must be -1 (per-channel) or positive, got {gs}")
    if allowed_group_sizes is not None and gs not in allowed_group_sizes:
        raise ValueError(
            f"Unsupported group_size={gs}; supported values are {tuple(allowed_group_sizes)}"
        )
    return gs


def _resolve_numpy_scale_dtype(scale_dtype: Any) -> np.dtype:
    if scale_dtype is None:
        return np.dtype(np.float16)
    if isinstance(scale_dtype, np.dtype):
        dtype = scale_dtype
    elif isinstance(scale_dtype, type) and issubclass(scale_dtype, np.generic):
        dtype = np.dtype(scale_dtype)
    elif isinstance(scale_dtype, str):
        key = scale_dtype.strip().lower().removeprefix("torch.")
        if key in ("float16", "fp16", "f16"):
            return np.dtype(np.float16)
        if key in ("float32", "fp32", "f32"):
            return np.dtype(np.float32)
        if key in ("bfloat16", "bf16"):
            try:
                import ml_dtypes  # type: ignore[import-not-found]

                return np.dtype(ml_dtypes.bfloat16)
            except ImportError as exc:
                raise ValueError(
                    "numpy does not natively support bfloat16 without torch or ml_dtypes; "
                    "pass a torch.Tensor or use scale_dtype='float16'"
                ) from exc
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}")
    else:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}")

    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)) and dtype.name != "bfloat16":
        raise ValueError(f"Unsupported numpy scale_dtype={dtype!r}")
    return dtype


def _resolve_torch_scale_dtype(scale_dtype: Any, weight_dtype: Any) -> Any:
    assert _torch is not None
    if scale_dtype is None:
        if weight_dtype in (_torch.bfloat16, _torch.float16):
            return weight_dtype
        return _torch.bfloat16
    if isinstance(scale_dtype, _torch.dtype):
        dtype = scale_dtype
    elif isinstance(scale_dtype, str):
        key = scale_dtype.strip().lower().removeprefix("torch.")
        mapping = {
            "bfloat16": _torch.bfloat16,
            "bf16": _torch.bfloat16,
            "float16": _torch.float16,
            "fp16": _torch.float16,
            "f16": _torch.float16,
            "float32": _torch.float32,
            "fp32": _torch.float32,
            "f32": _torch.float32,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}")
        dtype = mapping[key]
    elif scale_dtype is np.float16 or scale_dtype == np.dtype(np.float16):
        dtype = _torch.float16
    elif scale_dtype is np.float32 or scale_dtype == np.dtype(np.float32):
        dtype = _torch.float32
    else:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}")

    if dtype not in (_torch.bfloat16, _torch.float16, _torch.float32):
        raise ValueError(f"Unsupported torch scale_dtype={dtype!r}")
    return dtype


def _coerce_shape_2d(shape: Any) -> tuple[int, int]:
    if _is_torch_tensor(shape):
        vals = [int(v) for v in shape.detach().cpu().reshape(-1).tolist()]
    elif isinstance(shape, np.ndarray):
        vals = [int(v) for v in shape.reshape(-1).tolist()]
    else:
        vals = [int(v) for v in shape]
    if len(vals) != 2 or vals[0] <= 0 or vals[1] <= 0:
        raise ValueError(f"weight_shape must contain two positive ints, got {vals!r}")
    return vals[0], vals[1]


def quantize_symmetric_wna16(
    weight: Any,
    num_bits: int,
    group_size: int | None = -1,
    *,
    scale_dtype: Any = None,
    scales: Any | None = None,
    allowed_group_sizes: Sequence[int] | None = SUPPORTED_GROUP_SIZES,
) -> tuple[Any, Any]:
    """Quantize a 2D weight matrix ``[out_features, in_features]`` symmetrically.

    Returns ``(qweight, weight_scale)`` where:
    - ``qweight`` has dtype ``int8``, shape ``(out_features, in_features)``,
      and values clamped to ``[-2**(num_bits-1), 2**(num_bits-1) - 1]``.
    - ``weight_scale`` has shape ``(out_features, in_features // group_size)``
      or ``(out_features, 1)`` for per-channel (``group_size in (-1, None)``).
    """
    bits = _validate_num_bits(num_bits)
    gs = _normalize_group_size(group_size, allowed_group_sizes=allowed_group_sizes)
    pack_factor = 32 // bits
    offset = 1 << (bits - 1)
    qmin = -offset
    qmax = offset - 1

    if _is_torch_tensor(weight):
        assert _torch is not None
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [out, in], got shape {tuple(weight.shape)}")
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        if out_features <= 0 or in_features <= 0:
            raise ValueError(f"weight dimensions must be positive, got {(out_features, in_features)}")
        if in_features % pack_factor != 0:
            raise ValueError(
                f"in_features={in_features} must be divisible by pack_factor={pack_factor} "
                f"for num_bits={bits}"
            )
        if gs > 0 and in_features % gs != 0:
            raise ValueError(
                f"in_features={in_features} must be divisible by group_size={gs}"
            )

        w_f32 = weight.detach().to(_torch.float32)
        if not bool(_torch.isfinite(w_f32).all().item()):
            raise ValueError("weight contains non-finite values (NaN or Inf)")

        eff_gs = in_features if gs == -1 else gs
        num_groups = in_features // eff_gs
        w_grouped = w_f32.reshape(out_features, num_groups, eff_gs)

        target_dtype = _resolve_torch_scale_dtype(
            scale_dtype,
            scales.dtype if (scales is not None and _is_torch_tensor(scales)) else weight.dtype,
        )
        if scales is None:
            max_abs = w_grouped.abs().amax(dim=-1)
            weight_scale = (max_abs / float(qmax)).to(target_dtype)
        else:
            s_t = (
                scales.detach().to(device=weight.device)
                if _is_torch_tensor(scales)
                else _torch.as_tensor(scales, device=weight.device)
            )
            if tuple(s_t.shape) != (out_features, num_groups):
                raise ValueError(
                    f"scales shape {tuple(s_t.shape)} does not match expected "
                    f"{(out_features, num_groups)}"
                )
            s_check = s_t.to(_torch.float32)
            if not bool(_torch.isfinite(s_check).all().item()):
                raise ValueError("scales contains non-finite values")
            if bool((s_check < 0).any().item()):
                raise ValueError("scales must be non-negative")
            weight_scale = s_t.to(target_dtype)

        scale_f32 = weight_scale.to(_torch.float32)
        nonzero = scale_f32 > 0
        safe_scale = _torch.where(nonzero, scale_f32, _torch.ones_like(scale_f32))
        q_float = _torch.round(w_grouped / safe_scale.unsqueeze(-1))
        q_float = _torch.where(nonzero.unsqueeze(-1), q_float, _torch.zeros_like(q_float))
        qweight = q_float.clamp(qmin, qmax).to(_torch.int8).reshape(out_features, in_features)
        return qweight, weight_scale

    arr = np.asarray(weight)
    if arr.ndim != 2:
        raise ValueError(f"weight must be 2D [out, in], got shape {arr.shape}")
    out_features, in_features = int(arr.shape[0]), int(arr.shape[1])
    if out_features <= 0 or in_features <= 0:
        raise ValueError(f"weight dimensions must be positive, got {(out_features, in_features)}")
    if in_features % pack_factor != 0:
        raise ValueError(
            f"in_features={in_features} must be divisible by pack_factor={pack_factor} "
            f"for num_bits={bits}"
        )
    if gs > 0 and in_features % gs != 0:
        raise ValueError(
            f"in_features={in_features} must be divisible by group_size={gs}"
        )

    w_f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("weight contains non-finite values (NaN or Inf)")

    eff_gs = in_features if gs == -1 else gs
    num_groups = in_features // eff_gs
    w_grouped = w_f32.reshape(out_features, num_groups, eff_gs)

    np_scale_dtype = _resolve_numpy_scale_dtype(scale_dtype)
    if scales is None:
        max_abs = np.max(np.abs(w_grouped), axis=-1)
        weight_scale = (max_abs / np.float32(qmax)).astype(np_scale_dtype)
    else:
        s_arr = np.asarray(scales)
        if s_arr.shape != (out_features, num_groups):
            raise ValueError(
                f"scales shape {s_arr.shape} does not match expected {(out_features, num_groups)}"
            )
        s_check = s_arr.astype(np.float32, copy=False)
        if not np.all(np.isfinite(s_check)):
            raise ValueError("scales contains non-finite values")
        if np.any(s_check < 0):
            raise ValueError("scales must be non-negative")
        weight_scale = s_arr.astype(np_scale_dtype)

    scale_f32 = weight_scale.astype(np.float32)
    nonzero = scale_f32 > 0.0
    safe_scale = np.where(nonzero, scale_f32, np.float32(1.0))
    q_float = np.round(w_grouped / safe_scale[:, :, None])
    q_float = np.where(nonzero[:, :, None], q_float, np.float32(0.0))
    qweight = np.clip(q_float, qmin, qmax).astype(np.int8).reshape(out_features, in_features)
    return qweight, weight_scale


def pack_wna16_int32(qweight: Any, num_bits: int, *, packed_dim: int = 1) -> Any:
    """Pack signed ``int8`` quantized integers into ``int32`` (little-endian along ``packed_dim``).

    Follows ``compressed-tensors`` ``pack-quantized`` symmetric encoding:
    each signed value ``q in [-2**(b-1), 2**(b-1)-1]`` is shifted by
    ``+2**(b-1)`` to unsigned ``[0, 2**b - 1]`` and packed LSB-first so
    element ``j`` occupies bits ``[j*b, (j+1)*b)`` of each ``int32`` word.
    """
    bits = _validate_num_bits(num_bits)
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim!r}")
    pack_factor = 32 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1
    qmin, qmax = -offset, offset - 1

    if _is_torch_tensor(qweight):
        assert _torch is not None
        if qweight.ndim != 2:
            raise ValueError(f"qweight must be 2D, got shape {tuple(qweight.shape)}")
        if qweight.dtype.is_floating_point or qweight.dtype == _torch.bool:
            raise ValueError(f"qweight must have integer dtype, got {qweight.dtype}")
        if int(qweight.shape[0]) <= 0 or int(qweight.shape[1]) <= 0:
            raise ValueError(f"qweight dimensions must be positive, got {tuple(qweight.shape)}")
        if int(qweight.shape[packed_dim]) % pack_factor != 0:
            raise ValueError(
                f"qweight.shape[{packed_dim}]={int(qweight.shape[packed_dim])} must be "
                f"divisible by pack_factor={pack_factor}"
            )
        q_detached = qweight.detach()
        min_val = int(q_detached.min().item())
        max_val = int(q_detached.max().item())
        if min_val < qmin or max_val > qmax:
            raise ValueError(
                f"qweight values [{min_val}, {max_val}] outside signed {bits}-bit range "
                f"[{qmin}, {qmax}]"
            )
        q_i64 = q_detached.to(_torch.int64)
        u = (q_i64 + offset) & mask
        if packed_dim == 0:
            u = u.transpose(0, 1).contiguous()
        out_rows, in_cols = int(u.shape[0]), int(u.shape[1])
        u_grouped = u.reshape(out_rows, in_cols // pack_factor, pack_factor)
        packed_i64 = _torch.zeros(
            (out_rows, in_cols // pack_factor), dtype=_torch.int64, device=u.device
        )
        for j in range(pack_factor):
            packed_i64 |= u_grouped[:, :, j] << (j * bits)
        packed = packed_i64.to(_torch.int32)
        if packed_dim == 0:
            packed = packed.transpose(0, 1).contiguous()
        return packed

    arr = np.asarray(qweight)
    if arr.ndim != 2:
        raise ValueError(f"qweight must be 2D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"qweight must have integer dtype, got {arr.dtype}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"qweight dimensions must be positive, got {arr.shape}")
    if arr.shape[packed_dim] % pack_factor != 0:
        raise ValueError(
            f"qweight.shape[{packed_dim}]={arr.shape[packed_dim]} must be "
            f"divisible by pack_factor={pack_factor}"
        )
    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < qmin or max_val > qmax:
        raise ValueError(
            f"qweight values [{min_val}, {max_val}] outside signed {bits}-bit range "
            f"[{qmin}, {qmax}]"
        )
    q_i32 = arr.astype(np.int32, copy=False)

    u = (q_i32 + offset).astype(np.uint32)
    if packed_dim == 0:
        u = np.ascontiguousarray(u.T)
    out_rows, in_cols = u.shape
    u_grouped = u.reshape(out_rows, in_cols // pack_factor, pack_factor)
    packed_u32 = np.zeros((out_rows, in_cols // pack_factor), dtype=np.uint32)
    u_mask = np.uint32(mask)
    for j in range(pack_factor):
        packed_u32 |= (u_grouped[:, :, j] & u_mask) << np.uint32(j * bits)
    packed = packed_u32.view(np.int32)
    if packed_dim == 0:
        packed = np.ascontiguousarray(packed.T)
    return packed


def unpack_wna16_int32(
    weight_packed: Any,
    num_bits: int,
    shape: Any | None = None,
    *,
    packed_dim: int = 1,
) -> Any:
    """Unpack ``int32`` ``pack-quantized`` weights back to signed ``int8`` integers."""
    bits = _validate_num_bits(num_bits)
    if packed_dim not in (0, 1):
        raise ValueError(f"packed_dim must be 0 or 1, got {packed_dim!r}")
    pack_factor = 32 // bits
    offset = 1 << (bits - 1)
    mask = (1 << bits) - 1

    expected_shape = _coerce_shape_2d(shape) if shape is not None else None

    if _is_torch_tensor(weight_packed):
        assert _torch is not None
        if weight_packed.ndim != 2:
            raise ValueError(
                f"weight_packed must be 2D, got shape {tuple(weight_packed.shape)}"
            )
        if weight_packed.dtype != _torch.int32:
            raise ValueError(f"weight_packed must be int32, got {weight_packed.dtype}")
        p = weight_packed.detach()
        if packed_dim == 0:
            p = p.transpose(0, 1).contiguous()
        rows, packed_cols = int(p.shape[0]), int(p.shape[1])
        unpacked_cols = packed_cols * pack_factor
        parts = [((p >> (j * bits)) & mask) for j in range(pack_factor)]
        u = _torch.stack(parts, dim=-1).reshape(rows, unpacked_cols)
        q = (u.to(_torch.int16) - offset).to(_torch.int8)
        if packed_dim == 0:
            q = q.transpose(0, 1).contiguous()
        if expected_shape is not None and tuple(q.shape) != expected_shape:
            raise ValueError(
                f"Unpacked shape {tuple(q.shape)} does not match requested shape {expected_shape}"
            )
        return q

    arr = np.asarray(weight_packed)
    if arr.ndim != 2:
        raise ValueError(f"weight_packed must be 2D, got shape {arr.shape}")
    if arr.dtype != np.int32:
        raise ValueError(f"weight_packed must be int32, got {arr.dtype}")
    p = np.ascontiguousarray(arr.T) if packed_dim == 0 else np.ascontiguousarray(arr)
    p_u32 = p.view(np.uint32)
    rows, packed_cols = p_u32.shape
    unpacked_cols = packed_cols * pack_factor
    u_mask = np.uint32(mask)
    parts = [((p_u32 >> np.uint32(j * bits)) & u_mask) for j in range(pack_factor)]
    u = np.stack(parts, axis=-1).reshape(rows, unpacked_cols)
    q = (u.astype(np.int16) - offset).astype(np.int8)
    if packed_dim == 0:
        q = np.ascontiguousarray(q.T)
    if expected_shape is not None and q.shape != expected_shape:
        raise ValueError(
            f"Unpacked shape {q.shape} does not match requested shape {expected_shape}"
        )
    return q


def unpack_wna16_symmetric(
    weight_packed: Any,
    num_bits: int,
    weight_shape: Any | None = None,
    *,
    packed_dim: int = 1,
) -> Any:
    """Unpack a symmetric ``pack-quantized`` tensor back to signed ``int8`` codes."""
    return unpack_wna16_int32(
        weight_packed,
        num_bits=num_bits,
        shape=weight_shape,
        packed_dim=packed_dim,
    )


def build_safetensors_index_from_headers(
    shard_headers: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build a verified ``model.safetensors.index.json`` dict from parsed shard headers."""
    weight_map: dict[str, str] = {}
    total_size = 0
    for shard_name in sorted(shard_headers):
        tensors = shard_headers[shard_name]
        for tensor_name in sorted(tensors):
            if tensor_name in weight_map:
                raise ValueError(
                    f"Duplicate tensor key {tensor_name!r} across shards "
                    f"{weight_map[tensor_name]!r} and {shard_name!r}"
                )
            weight_map[tensor_name] = shard_name
            total_size += tensor_nbytes(tensors[tensor_name])
    return {
        "metadata": {"total_size": total_size},
        "weight_map": dict(sorted(weight_map.items())),
    }


def build_safetensors_index_from_files(shard_paths: Iterable[Path | str]) -> dict[str, Any]:
    """Read only the headers of local safetensors files and assemble a verified index."""
    shard_headers: dict[str, dict[str, Any]] = {}
    for raw_path in shard_paths:
        path = Path(raw_path)
        shard_name = path.name
        if shard_name in shard_headers:
            raise ValueError(f"Duplicate shard filename in input list: {shard_name!r}")
        with path.open("rb") as fh:
            prefix = fh.read(8)
            n = header_length(prefix)
            body = fh.read(n)
        tensors, _ = parse_header(prefix + body)
        shard_headers[shard_name] = tensors
    return build_safetensors_index_from_headers(shard_headers)
