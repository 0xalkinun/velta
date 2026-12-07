"""Exact G=32 block quantizer and golden accumulation math for Velta.

Supported formats (block size G=32 along the last dimension):
  - mx4  : OCP MXFP4 (4-bit E2M1 + 1-byte E8M0 shared scale)  -> 4.25 bits/elem
  - int4 : Symmetric INT4 ([-7, 7] + FP16 shared scale)       -> 4.50 bits/elem
  - mx8  : OCP MXINT8 ([-127, 127] + 1-byte E8M0 shared scale)-> 8.25 bits/elem
  - int8 : Symmetric INT8 ([-127, 127] + FP16 shared scale)   -> 8.50 bits/elem
  - bf16 : IEEE/BFloat16 (round-to-nearest-even)              -> 16.0 bits/elem
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

GROUP_SIZE = 32
E8M0_BIAS = 127
_FP16_MAX = float(np.finfo(np.float16).max)

# OCP FP4 E2M1 lookup table indexed by 4-bit code [sign(1) | exp(2) | mant(1)].
FP4_E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)
_FP4_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

BITS_PER_ELEM = {
    "mx4": 4.25,
    "int4": 4.50,
    "mx8": 8.25,
    "int8": 8.50,
    "bf16": 16.0,
}


@dataclass(frozen=True)
class QuantTensor:
    """Bit-packed tensor matching Velta DRAM/DMA block layout."""

    fmt: str
    shape: tuple[int, ...]
    data: np.ndarray          # packed uint8 (or uint16 for bf16)
    scales: np.ndarray | None # uint8 (E8M0) or float16 per G=32 block, None for bf16
    group_size: int = GROUP_SIZE

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes + (0 if self.scales is None else self.scales.nbytes))

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape))

    @property
    def bits_per_elem(self) -> float:
        return (8.0 * self.nbytes) / self.numel if self.numel else 0.0


def fp32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 (uint16 bit pattern)."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bits = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bits = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), bits)
    return bits


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Exact BF16 (uint16) -> FP32 conversion."""
    u32 = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round FP32 array to exact BF16 precision (returned as FP32)."""
    return bf16_bits_to_fp32(fp32_to_bf16_bits(x))


def _e8m0_from_amax(amax: np.ndarray, max_val: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsigned E8M0 exponent bytes and exact power-of-2 float32 scales."""
    nz = amax > 0.0
    exp = np.zeros(amax.shape, dtype=np.uint8)
    if np.any(nz):
        raw = np.ceil(np.log2(amax[nz].astype(np.float64) / float(max_val))).astype(np.int32) + E8M0_BIAS
        exp[nz] = np.clip(raw, 1, 254).astype(np.uint8)
    scale = np.where(nz, np.ldexp(np.ones_like(amax, dtype=np.float32), exp.astype(np.int32) - E8M0_BIAS), 1.0)
    return exp, scale.astype(np.float32)


def _e8m0_to_scale(exp: np.ndarray) -> np.ndarray:
    """Decode E8M0 exponent bytes to exact float32 power-of-2 scales."""
    return (np.asarray(exp, dtype=np.uint32) << np.uint32(23)).view(np.float32)


def _encode_fp4_e2m1(blocks: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode float32 blocks into canonical 4-bit E2M1 codes and return (codes, dequant)."""
    scaled = blocks / scale[..., None]
    sign = (scaled < 0.0).astype(np.uint8) << np.uint8(3)
    mag_idx = np.searchsorted(_FP4_MIDPOINTS, np.abs(scaled), side="right").astype(np.uint8)
    codes = np.where(mag_idx == 0, np.uint8(0), sign | mag_idx)
    dq = FP4_E2M1_LUT[codes] * scale[..., None]
    return codes, dq


def _pack_nibbles(codes: np.ndarray) -> np.ndarray:
    """Pack 4-bit unsigned codes along last dim: even -> low nibble, odd -> high nibble."""
    c = codes.astype(np.uint8) & np.uint8(0x0F)
    return (c[..., 0::2] | (c[..., 1::2] << np.uint8(4))).astype(np.uint8)


def _unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 bytes to 4-bit unsigned codes along last dim."""
    out = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = packed & np.uint8(0x0F)
    out[..., 1::2] = (packed >> np.uint8(4)) & np.uint8(0x0F)
    return out


def _reshape_blocks(x: np.ndarray, group_size: int) -> np.ndarray:
    if x.ndim < 1 or x.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {x.shape[-1] if x.ndim else None} must be divisible by {group_size}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)


def quantize(x: np.ndarray, fmt: str, group_size: int = GROUP_SIZE) -> QuantTensor:
    """Quantize a float array into Velta's bit-packed block format."""
    arr = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize() input contains non-finite values (NaN or Inf)")
    if fmt == "bf16":
        return QuantTensor(fmt="bf16", shape=arr.shape, data=fp32_to_bf16_bits(arr), scales=None, group_size=1)

    blocks = _reshape_blocks(arr, group_size)
    amax = np.max(np.abs(blocks), axis=-1)

    if fmt == "mx4":
        # Choose MSE-optimal power-of-2 E8M0 scale between e_ceil and e_ceil - 1
        # (offline quantizer optimization; zero hardware/dequant cost).
        exp_hi, scale_hi = _e8m0_from_amax(amax, 6.0)
        codes_hi, dq_hi = _encode_fp4_e2m1(blocks, scale_hi)
        err_hi = np.sum((blocks - dq_hi) ** 2, axis=-1)

        exp_lo = np.where(exp_hi > 1, exp_hi - np.uint8(1), exp_hi)
        scale_lo = np.where(exp_lo > 0, _e8m0_to_scale(exp_lo), 1.0)
        codes_lo, dq_lo = _encode_fp4_e2m1(blocks, scale_lo)
        err_lo = np.sum((blocks - dq_lo) ** 2, axis=-1)

        use_lo = (exp_hi > 1) & (err_lo < err_hi)
        exp = np.where(use_lo, exp_lo, exp_hi).astype(np.uint8)
        codes = np.where(use_lo[..., None], codes_lo, codes_hi)
        codes = np.where((amax > 0.0)[..., None], codes, np.uint8(0))
        return QuantTensor("mx4", arr.shape, _pack_nibbles(codes), exp, group_size)

    if fmt == "int4":
        scale_f16 = np.minimum(np.where(amax > 0.0, amax / 7.0, 0.0), _FP16_MAX).astype(np.float16)
        scale = np.where(scale_f16 > 0.0, scale_f16.astype(np.float32), 1.0)
        q = np.clip(np.rint(blocks / scale[..., None]), -7, 7).astype(np.int8)
        codes = (q.view(np.uint8) & np.uint8(0x0F))
        return QuantTensor("int4", arr.shape, _pack_nibbles(codes), scale_f16, group_size)

    if fmt == "mx8":
        exp, scale = _e8m0_from_amax(amax, 127.0)
        q = np.clip(np.rint(blocks / scale[..., None]), -127, 127).astype(np.int8)
        return QuantTensor("mx8", arr.shape, q.view(np.uint8), exp, group_size)

    if fmt == "int8":
        scale_f16 = np.minimum(np.where(amax > 0.0, amax / 127.0, 0.0), _FP16_MAX).astype(np.float16)
        scale = np.where(scale_f16 > 0.0, scale_f16.astype(np.float32), 1.0)
        q = np.clip(np.rint(blocks / scale[..., None]), -127, 127).astype(np.int8)
        return QuantTensor("int8", arr.shape, q.view(np.uint8), scale_f16, group_size)

    raise ValueError(f"Unsupported format: {fmt!r}")


def dequantize(q: QuantTensor) -> np.ndarray:
    """Bit-exact dequantization of a QuantTensor to float32."""
    if q.fmt == "bf16":
        return bf16_bits_to_fp32(q.data).reshape(q.shape)

    assert q.scales is not None
    if q.fmt == "mx4":
        codes = _unpack_nibbles(q.data)
        vals = FP4_E2M1_LUT[codes]
        scales = _e8m0_to_scale(q.scales)[..., None]
        return (vals * scales).reshape(q.shape)

    if q.fmt == "int4":
        codes = _unpack_nibbles(q.data).astype(np.int8)
        vals = np.where(codes >= 8, codes - 16, codes).astype(np.float32)
        scales = q.scales.astype(np.float32)[..., None]
        return (vals * scales).reshape(q.shape)

    if q.fmt == "mx8":
        vals = q.data.view(np.int8).astype(np.float32)
        scales = _e8m0_to_scale(q.scales)[..., None]
        return (vals * scales).reshape(q.shape)

    if q.fmt == "int8":
        vals = q.data.view(np.int8).astype(np.float32)
        scales = q.scales.astype(np.float32)[..., None]
        return (vals * scales).reshape(q.shape)

    raise ValueError(f"Unsupported format: {q.fmt!r}")


def matmul_golden(
    a: np.ndarray,
    w_q: QuantTensor,
    *,
    out_bf16: bool = True,
) -> np.ndarray:
    """Golden Velta MAC operation: A[M, K] @ W[N, K]^T with FP32 accumulation.

    Activations are rounded to BF16 (matching SRAM vector/activation precision),
    weights are dequantized bit-exact from their G=32 block representation, and
    dot products accumulate in FP32.
    """
    a_bf16 = bf16_round(np.asarray(a, dtype=np.float32))
    w_fp32 = dequantize(w_q)
    if a_bf16.ndim != 2 or w_fp32.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got {a_bf16.shape} and {w_fp32.shape}")
    if a_bf16.shape[1] != w_fp32.shape[1]:
        raise ValueError(f"K mismatch: A is {a_bf16.shape}, W is {w_fp32.shape}")
    out = a_bf16 @ w_fp32.T
    return bf16_round(out) if out_bf16 else out.astype(np.float32)


# Interleaved G=32 DRAM/SRAM block sizes: [scale | packed_data] per 32 elements.
# INT8 (34B) matches GGUF Q8_0 directly; INT4 (18B) shares the 18B block size with GGUF Q4_0
# but uses even/odd two's-complement nibbles rather than GGUF's split-half offset-8 layout.
BLOCK_NBYTES = {"mx4": 17, "int4": 18, "mx8": 33, "int8": 34}


def pack_blocks(q: QuantTensor) -> bytes:
    """Serialize QuantTensor into Velta's contiguous [scale | data] DRAM/SRAM layout."""
    if q.fmt == "bf16":
        return np.ascontiguousarray(q.data, dtype="<u2").tobytes()
    assert q.scales is not None
    scale_itemsize = q.scales.dtype.itemsize
    scale_bytes = np.ascontiguousarray(q.scales).view(np.uint8).reshape(-1, scale_itemsize)
    n_blocks = scale_bytes.shape[0]
    data_bytes = np.ascontiguousarray(q.data, dtype=np.uint8).reshape(n_blocks, -1)
    out = np.empty((n_blocks, scale_itemsize + data_bytes.shape[1]), dtype=np.uint8)
    out[:, :scale_itemsize] = scale_bytes
    out[:, scale_itemsize:] = data_bytes
    return out.tobytes()


def unpack_blocks(raw: bytes | memoryview, fmt: str, shape: tuple[int, ...], group_size: int = GROUP_SIZE) -> QuantTensor:
    """Deserialize contiguous [scale | data] bytes back into a QuantTensor."""
    if fmt == "bf16":
        data = np.frombuffer(raw, dtype="<u2", count=int(math.prod(shape))).reshape(shape).copy()
        return QuantTensor("bf16", shape, data, None, group_size=1)
    if fmt not in BLOCK_NBYTES:
        raise ValueError(f"Unsupported format: {fmt!r}")
    if not shape or shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {shape[-1] if shape else None} must be divisible by {group_size}")

    n_blocks = int(math.prod(shape)) // group_size
    scale_itemsize = 1 if fmt in ("mx4", "mx8") else 2
    data_per_block = group_size // 2 if fmt in ("mx4", "int4") else group_size
    block_bytes = scale_itemsize + data_per_block
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * block_bytes).reshape(n_blocks, block_bytes)

    scale_shape = (*shape[:-1], shape[-1] // group_size)
    scale_raw = buf[:, :scale_itemsize].copy()
    scales = scale_raw.reshape(scale_shape) if scale_itemsize == 1 else scale_raw.view("<f2").reshape(scale_shape)
    data = buf[:, scale_itemsize:].copy().reshape(*scale_shape, data_per_block)
    return QuantTensor(fmt, shape, data, scales, group_size=group_size)
