"""Exact G=32 block quantizer for Velta (MX4, MX8, BF16)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GROUP_SIZE = 32
E8M0_BIAS = 127
FORMATS = ("mx4", "mx8", "bf16")
BITS_PER_ELEM = {"mx4": 4.25, "mx8": 8.25, "bf16": 16.0}
BLOCK_BYTES = {"mx4": 17, "mx8": 33, "bf16": 64}
FP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32
)
_FP4_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


@dataclass(frozen=True)
class QuantTensor:
    """Bit-packed tensor matching Velta DRAM/SRAM block layout."""

    fmt: str
    shape: tuple[int, ...]
    data: np.ndarray
    scales: np.ndarray | None

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes + (0 if self.scales is None else self.scales.nbytes))


def _check_fmt(fmt: str) -> str:
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported Velta format {fmt!r} (expected one of {FORMATS})")
    return fmt


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 (uint16 bit pattern)."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    bits = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        # Keep NaNs NaN: truncate, and set a mantissa bit so the result cannot be Inf.
        quiet_nan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
        bits = np.where(is_nan, quiet_nan, bits)
    return bits


def bf16_u16_to_f32(bits: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32)
    return (u32 << np.uint32(16)).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    return bf16_u16_to_f32(f32_to_bf16_u16(x))


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(f32_to_bf16_u16(x), dtype="<u2").tobytes()


def bf16_bytes_to_f32(raw: bytes | bytearray | memoryview, shape: tuple[int, ...]) -> np.ndarray:
    count = int(math.prod(shape))
    if len(raw) < count * 2:
        raise ValueError(f"BF16 buffer too short: need {count * 2} bytes, got {len(raw)}")
    return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2", count=count).reshape(shape).copy())


_RAW_DTYPES = {"fp32": "<f4", "u32": "<u4"}


def pack_array(arr: np.ndarray, dtype: str) -> bytes:
    """Pack an array as little-endian bf16, fp32, or u32 bytes."""
    if dtype == "bf16":
        return f32_to_bf16_bytes(arr)
    if dtype not in _RAW_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    return np.ascontiguousarray(arr, dtype=_RAW_DTYPES[dtype]).tobytes()


def unpack_array(raw: bytes, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Read an array that pack_array wrote. bf16 comes back as float32."""
    if dtype == "bf16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype not in _RAW_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    count = int(math.prod(shape))
    return np.frombuffer(raw, dtype=_RAW_DTYPES[dtype], count=count).reshape(shape).copy()


def row_bytes(k: int, fmt: str) -> int:
    _check_fmt(fmt)
    if k < 0:
        raise ValueError(f"Row width k must be non-negative, got {k}")
    if fmt == "bf16":
        return k * 2
    if k % GROUP_SIZE != 0:
        raise ValueError(f"Width k={k} must be divisible by {GROUP_SIZE} for {fmt}")
    return (k // GROUP_SIZE) * BLOCK_BYTES[fmt]


def tensor_nbytes(shape: tuple[int, ...], fmt: str) -> int:
    _check_fmt(fmt)
    if not shape or any(d < 0 for d in shape):
        raise ValueError(f"Invalid tensor shape: {shape}")
    return int(math.prod(shape[:-1])) * row_bytes(shape[-1], fmt)


def _e8m0_to_scale(exp: np.ndarray) -> np.ndarray:
    return (np.asarray(exp, dtype=np.uint32) << np.uint32(23)).view(np.float32)


def _e8m0_from_amax(amax: np.ndarray, max_val: float) -> tuple[np.ndarray, np.ndarray]:
    nz = amax > 0.0
    exp = np.zeros(amax.shape, dtype=np.uint8)
    if np.any(nz):
        # The smallest power-of-two scale that fits amax into max_val.
        log2_ratio = np.log2(amax[nz].astype(np.float64) / float(max_val))
        raw = np.ceil(log2_ratio).astype(np.int32) + E8M0_BIAS
        max_exp = 255 - int(math.ceil(math.log2(max_val)))
        exp[nz] = np.clip(raw, 1, max_exp).astype(np.uint8)
    return exp, np.where(nz, _e8m0_to_scale(exp), np.float32(1.0)).astype(np.float32)


def _encode_fp4_e2m1(blocks: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scaled = blocks / scale[..., None]
    sign = (scaled < 0.0).astype(np.uint8) << np.uint8(3)
    mag = np.searchsorted(_FP4_MIDPOINTS, np.abs(scaled), side="right").astype(np.uint8)
    codes = np.where(mag == 0, np.uint8(0), sign | mag)
    return codes, FP4_E2M1_LUT[codes] * scale[..., None]


def quantize(w: np.ndarray, fmt: str) -> QuantTensor:
    """Quantize a finite float array into Velta format (mx4, mx8, or bf16)."""
    _check_fmt(fmt)
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError("quantize() requires at least 1D input")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize() input contains non-finite values (NaN or Inf)")
    if fmt == "bf16":
        return QuantTensor("bf16", arr.shape, f32_to_bf16_u16(arr), None)
    if arr.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be divisible by {GROUP_SIZE}")
    blocks = arr.reshape(*arr.shape[:-1], arr.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    amax = np.max(np.abs(blocks), axis=-1)
    if fmt == "mx4":
        exp_hi, scale_hi = _e8m0_from_amax(amax, 6.0)
        codes_hi, dq_hi = _encode_fp4_e2m1(blocks, scale_hi)
        exp_lo = np.where(exp_hi > 1, exp_hi - np.uint8(1), exp_hi)
        scale_lo = np.where(exp_lo > 0, _e8m0_to_scale(exp_lo), np.float32(1.0))
        codes_lo, dq_lo = _encode_fp4_e2m1(blocks, scale_lo)
        # Use the next smaller scale where it gives a smaller squared error.
        err_lo = np.sum(((blocks - dq_lo) / scale_hi[..., None]) ** 2, axis=-1)
        err_hi = np.sum(((blocks - dq_hi) / scale_hi[..., None]) ** 2, axis=-1)
        use_lo = (exp_hi > 1) & (err_lo < err_hi)
        exp = np.where(use_lo, exp_lo, exp_hi).astype(np.uint8)
        best = np.where(use_lo[..., None], codes_lo, codes_hi)
        codes = np.where((amax > 0.0)[..., None], best, np.uint8(0))
        c = codes.astype(np.uint8) & np.uint8(0x0F)
        packed = (c[..., 0::2] | (c[..., 1::2] << np.uint8(4))).astype(np.uint8)
        return QuantTensor("mx4", arr.shape, packed, exp)
    exp, scale = _e8m0_from_amax(amax, 127.0)
    q = np.clip(np.rint(blocks / scale[..., None]), -127, 127).astype(np.int8)
    return QuantTensor("mx8", arr.shape, q.view(np.uint8), exp)


def dequantize(qt: QuantTensor) -> np.ndarray:
    _check_fmt(qt.fmt)
    if qt.fmt == "bf16":
        return bf16_u16_to_f32(qt.data).reshape(qt.shape)
    assert qt.scales is not None
    scales = _e8m0_to_scale(qt.scales)[..., None]
    if qt.fmt == "mx4":
        codes = np.empty((*qt.data.shape[:-1], qt.data.shape[-1] * 2), dtype=np.uint8)
        codes[..., 0::2] = qt.data & np.uint8(0x0F)
        codes[..., 1::2] = (qt.data >> np.uint8(4)) & np.uint8(0x0F)
        return (FP4_E2M1_LUT[codes] * scales).reshape(qt.shape)
    return (qt.data.view(np.int8).astype(np.float32) * scales).reshape(qt.shape)


GPTQ_DAMP = 0.01  # added to the Hessian diagonal, as a share of its mean


def gptq_mx4(w: np.ndarray, h: np.ndarray) -> np.ndarray:
    """MX4 values for a weight w [N, K] with a smaller output error than quantize(w, "mx4") on inputs x (GPTQ).

    h [K, K] is the mean of x x^T over the inputs. Each block keeps the scale quantize picks for w. GPTQ rounds
    one column at a time and spreads the rounding error over the columns not yet rounded (Frantar et al. 2022,
    arXiv:2210.17323). The result is on the MX4 grid, so dequantize(quantize(result, "mx4")) returns it exactly.
    """
    scale = np.repeat(_e8m0_to_scale(quantize(w, "mx4").scales), GROUP_SIZE, axis=-1)  # 0 for all-zero blocks
    w = np.array(w, dtype=np.float64)
    k = w.shape[1]
    # u is the upper Cholesky factor of the damped inverse of h.
    u = np.linalg.cholesky(np.linalg.inv(h + GPTQ_DAMP * np.mean(np.diag(h)) * np.eye(k))).T
    q = np.zeros_like(w)
    for b in range(0, k, GROUP_SIZE):
        end = b + GROUP_SIZE
        err = np.zeros((w.shape[0], GROUP_SIZE))
        for j in range(b, end):
            s = scale[:, j]
            q[:, j] = _encode_fp4_e2m1(w[:, j : j + 1], np.where(s > 0, s, 1.0))[1][:, 0] * (s > 0)
            err[:, j - b] = (w[:, j] - q[:, j]) / u[j, j]
            w[:, j:end] -= np.outer(err[:, j - b], u[j, j:end])
        w[:, end:] -= err @ u[b:end, end:]
    return q.astype(np.float32)


def pack_blocks(qt: QuantTensor) -> bytes:
    """Serialize QuantTensor into Velta's contiguous [scale | data] byte layout."""
    _check_fmt(qt.fmt)
    if qt.fmt == "bf16":
        return np.ascontiguousarray(qt.data, dtype="<u2").tobytes()
    assert qt.scales is not None
    scales = np.ascontiguousarray(qt.scales, dtype=np.uint8).reshape(-1, 1)
    data_bytes = BLOCK_BYTES[qt.fmt] - 1
    data = np.ascontiguousarray(qt.data, dtype=np.uint8).reshape(scales.shape[0], data_bytes)
    out = np.empty((scales.shape[0], 1 + data.shape[1]), dtype=np.uint8)
    out[:, :1], out[:, 1:] = scales, data
    return out.tobytes()


def unpack_blocks(raw: bytes | bytearray | memoryview, fmt: str, shape: tuple[int, ...]) -> QuantTensor:
    """Deserialize contiguous [scale | data] bytes (exact count, padded-buffer safe)."""
    nbytes = tensor_nbytes(shape, fmt)
    if len(raw) < nbytes:
        raise ValueError(f"Buffer too short for {fmt} {shape}: need {nbytes} bytes, got {len(raw)}")
    if fmt == "bf16":
        count = int(math.prod(shape))
        bits = np.frombuffer(raw, dtype="<u2", count=count).reshape(shape).copy()
        return QuantTensor("bf16", shape, bits, None)
    bbytes = BLOCK_BYTES[fmt]
    buf = np.frombuffer(raw, dtype=np.uint8, count=nbytes).reshape(nbytes // bbytes, bbytes)
    sshape = (*shape[:-1], shape[-1] // GROUP_SIZE)
    data = buf[:, 1:].copy().reshape(*sshape, bbytes - 1)
    scales = buf[:, 0].copy().reshape(sshape)
    return QuantTensor(fmt, shape, data, scales)
