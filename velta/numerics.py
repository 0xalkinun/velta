"""Bit-exact NumPy model of the commercial RTL's arithmetic. TileSim uses it when numerics="rtl".

Inputs and outputs are float32 arrays. BF16 values are float32 arrays holding BF16 values.
"""

from __future__ import annotations

import numpy as np

from velta.isa import AluOp, ReduceOp, SfuOp
from velta.quant import FP4_E2M1_LUT, QuantTensor

_MIN_NORMAL = np.float32(2.0**-126)
_ROUND_UP_MIN = 2.0**-126 - 2.0**-151  # smaller magnitudes round to zero, larger ones to a normal number
_INF = np.float32(np.inf)
# FP4 E2M1 values times 2, as the RTL's dot unit reads them. Byte b of MX4 data holds two, low nibble first.
_FP4_X2 = 2 * FP4_E2M1_LUT
_FP4_X2_PAIRS = np.stack([np.tile(_FP4_X2, 16), np.repeat(_FP4_X2, 16)], -1)
# Seed tables: the 7 fraction bits after 0.1 (binary) of 1/x and 1/sqrt(x) at the middle of each input
# interval, rounded. RECIP covers x in [1, 2) in 64 steps; RSQRT covers [1, 2), then [2, 4), in 32 steps each.
_RECIP_LUT = np.round(256 / (1 + (np.arange(64) + 0.5) / 64) - 128).astype(np.uint32)
_RSQRT_X = (1 + (np.arange(64) % 32 + 0.5) / 32) * (1 + np.arange(64) // 32)
_RSQRT_LUT = np.round(256 / np.sqrt(_RSQRT_X) - 128).astype(np.uint32)
# EXP2 polynomial coefficients, highest power first.
_EXP2_COEFFS = np.array(
    [0x39222000, 0x3AAFA460, 0x3C1D950E, 0x3D635766, 0x3E75FDF0, 0x3F317218, 0x3F800000], np.uint32
).view(np.float32)


def _bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def _f32(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


@np.errstate(all="ignore")
def fp32_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The RTL adder: IEEE round to nearest even on normal numbers, with these differences.

    A zero or subnormal operand returns the other operand unchanged, and two of them give +0.
    Otherwise an Inf or NaN in a gives Inf with a's sign, then the same for b.
    A result below the normal range gives +0.
    """
    r = a + b
    r = np.where(np.abs(r) < _MIN_NORMAL, np.float32(0), r)
    r = np.where(np.isfinite(b), r, np.copysign(_INF, b))
    r = np.where(np.isfinite(a), r, np.copysign(_INF, a))
    a_zero = np.abs(a) < _MIN_NORMAL
    b_zero = np.abs(b) < _MIN_NORMAL
    r = np.where(b_zero, a, r)
    return np.where(a_zero, np.where(b_zero, np.float32(0), b), r)


@np.errstate(all="ignore")
def fp32_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The RTL multiplier: IEEE round to nearest even on normal numbers, with these differences.

    A zero or subnormal operand gives a signed zero, even times Inf or NaN. Otherwise an Inf or
    NaN operand gives a signed Inf. A result that rounds below the normal range gives a signed zero.
    """
    p = np.asarray(a, dtype=np.float64) * b  # exact
    neg = np.signbit(a) ^ np.signbit(b)
    zero = np.where(neg, np.float32(-0.0), np.float32(0))
    r = np.where(np.abs(p) < _ROUND_UP_MIN, zero, p.astype(np.float32))
    r = np.where(np.isfinite(a) & np.isfinite(b), r, np.where(neg, -_INF, _INF))
    return np.where((np.abs(a) < _MIN_NORMAL) | (np.abs(b) < _MIN_NORMAL), zero, r)


def _key(x: np.ndarray) -> np.ndarray:
    """Order of the RTL comparator: sign and magnitude bits, with -0 equal to +0. NaNs sort past Inf."""
    u = _bits(x).astype(np.int64)
    return np.where(u >> 31, -(u & 0x7FFFFFFF), u)


@np.errstate(all="ignore")
def alu(op: AluOp, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """The binary ALU ops. MAX and MIN return x1 when the two compare equal."""
    if op == AluOp.ADD:
        return fp32_add(x0, x1)
    if op == AluOp.SUB:
        return fp32_add(x0, -x1)
    if op == AluOp.MUL:
        return fp32_mul(x0, x1)
    if op == AluOp.MAX:
        return np.where(_key(x0) > _key(x1), x0, x1)
    if op == AluOp.MIN:
        return np.where(_key(x1) > _key(x0), x0, x1)
    raise ValueError(f"not a binary ALU op: {op!r}")


@np.errstate(all="ignore")
def fold_add(acc: np.ndarray, terms: np.ndarray) -> np.ndarray:
    """acc = fp32_add(acc, t) for each t along the last axis of terms, in order."""
    if terms.shape[-1] == 0:
        return acc
    z = np.concatenate([acc[..., None], terms], axis=-1)
    z = np.where(np.abs(z) < _MIN_NORMAL, np.float32(0), z)  # also turns -0 into +0, so no sum is -0
    run = np.cumsum(z, axis=-1, dtype=np.float32)  # sequential float32 adds
    out = run[..., -1]
    # The float32 running sum is the RTL's unless a value along the way is Inf, NaN or subnormal.
    bad = ~(np.isfinite(run) & ((np.abs(run) >= _MIN_NORMAL) | (run == 0))).all(-1)
    if bad.any():
        a = acc[bad]
        t = terms[bad]
        for i in range(t.shape[-1]):
            a = fp32_add(a, t[..., i])
        out[bad] = a
    return out


@np.errstate(all="ignore")
def reduce(op: ReduceOp, x: np.ndarray, lanes: int) -> np.ndarray:
    """REDUCE of each row of x. Lane i takes columns i, i + lanes, ... in order (lanes is 8 for BF16
    input, 4 for FP32), then a tree combines 8 lanes: lane i with i + 4, then with i + 2, then 0 with 1.
    """
    rows, cols = x.shape
    pad = -cols % lanes
    chunks = (cols + pad) // lanes
    if op == ReduceOp.SUM:
        z = np.pad(x, ((0, 0), (0, pad))).reshape(rows, chunks, lanes).transpose(0, 2, 1)
        r = np.pad(fold_add(np.zeros((rows, lanes), np.float32), z), ((0, 0), (0, 8 - lanes)))
        while r.shape[1] > 1:
            r = fp32_add(r[:, : r.shape[1] // 2], r[:, r.shape[1] // 2 :])
        return r[:, 0]
    # MAX starts each lane at -Inf and keeps the first of equal values; the tree keeps the second.
    z = np.pad(x, ((0, 0), (0, pad)), constant_values=-np.inf).reshape(rows, chunks, lanes)
    z = np.concatenate([np.full((rows, 1, lanes), -_INF), z], axis=1)
    pick = np.argmax(_key(z), axis=1)[:, None]
    r = np.pad(np.take_along_axis(z, pick, 1)[:, 0], ((0, 0), (0, 8 - lanes)), constant_values=-np.inf)
    while r.shape[1] > 1:
        lo = r[:, : r.shape[1] // 2]
        hi = r[:, r.shape[1] // 2 :]
        r = np.where(_key(lo) > _key(hi), lo, hi)
    return r[:, 0]


@np.errstate(all="ignore")
def sfu(op: SfuOp, x: np.ndarray) -> np.ndarray:
    """EXP2, RECIP and RSQRT: a seed, iterations on the RTL adder and multiplier, then the exponent."""
    u = _bits(x)
    s = u >> 31
    e = ((u >> 23) & 0xFF).astype(np.int64)
    m = u & 0x7FFFFF
    # Special inputs, in priority order: (mask, result bits).
    special = [((e == 255) & (m != 0), 0x7FC00000)]  # NaN gives a quiet NaN
    if op == SfuOp.RECIP:  # x = 1.m * 2**(e - 127); y converges to 1 / 1.m
        xn = _f32((127 << 23) | m)
        y = _f32((126 << 23) | (_RECIP_LUT[m >> 17] << 16))
        for _ in range(2):  # Newton: y = y * (2 - xn * y)
            y = np.abs(fp32_mul(y, fp32_add(np.float32(2), -fp32_mul(xn, y))))
        k = 127 - e
        sign = s
        special.append((e == 0, (s << 31) | 0x7F800000))
        special.append((e == 255, s << 31))
    elif op == SfuOp.RSQRT:  # xn is 1.m / 2 for odd e and 1.m for even e; y converges to 1 / sqrt(2 * xn)
        odd = e & 1
        xn = _f32(((127 - odd) << 23) | m)
        y = _f32((126 << 23) | (_RSQRT_LUT[((1 - odd) << 5) | (m >> 18)] << 16))
        for _ in range(2):  # Newton: y = y * (1.5 - xn * y * y)
            y = np.abs(fp32_mul(y, fp32_add(np.float32(1.5), -fp32_mul(xn, fp32_mul(y, y)))))
        k = -((e - 128 + odd) >> 1)
        sign = 0
        special.append(((u & 0x7FFFFFFF) == 0, (s << 31) | 0x7F800000))
        special.append((s == 1, 0x7FC00000))
        special.append((e == 0, 0x7F800000))
        special.append((e == 255, 0))
    else:  # EXP2: k = round(x) with halves away from zero from 7 fraction bits, then a polynomial in x - k
        top = (0x80 | (m >> 16)) >> ((133 - e) & 7)  # used only for e from 127 to 133
        k = np.where(e < 126, 0, np.where(e == 126, 1, (top >> 1) + (top & 1)))
        k = np.where(s == 1, -k, k)
        r = fp32_add(x, (-k).astype(np.float32))
        y = _EXP2_COEFFS[0]
        for c in _EXP2_COEFFS[1:]:
            y = np.abs(fp32_add(fp32_mul(y, r), c))
        sign = 0
        too_low = (s == 1) & ((e > 133) | ((e == 133) & (m > 0x7C0000)))  # x < -126
        special.append(((s == 0) & (e >= 134), 0x7F800000))
        special.append((too_low, 0))
        special.append((e < 103, 0x3F800000))
    yb = _bits(y).astype(np.int64)
    exp = ((yb >> 23) & 0xFF) + k
    out = np.where(exp >= 255, 0x7F800000, (np.clip(exp, 0, 255) << 23) | (yb & 0x7FFFFF))
    out = np.where(exp <= 0, 0, out) | (np.asarray(sign, np.int64) << 31)
    for mask, value in reversed(special):
        out = np.where(mask, value, out)
    return _f32(out.astype(np.uint32))


def _bf16_fields(x: np.ndarray, k_pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Exponent and signed 8-bit significand (0 for exponent 0) of BF16 values, as (rows, K/32, 32)."""
    u = (_bits(x) >> 16).astype(np.int32)
    u = np.pad(u, ((0, 0), (0, k_pad))) if k_pad else u
    u = u.reshape(x.shape[0], (x.shape[1] + k_pad) // 32, 32)
    e = (u >> 7) & 0xFF
    m = np.where(e > 0, (u & 0x7F) | 0x80, 0)
    return e, np.where(u >> 15, -m, m)


def _dot_exact(sa: np.ndarray, sw: np.ndarray, ep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer sum and largest exponent of RTL dot blocks over the last axis (32 lanes).

    Each nonzero product is shifted right to the largest product exponent, keeping 12 guard bits and
    rounding toward minus infinity. Products 29 or more exponent steps below it are dropped.
    """
    nz = (sa != 0) & (sw != 0)
    emax = np.where(nz, ep, 0).max(-1)
    d = emax[..., None] - ep
    al = ((sa * sw) << 12) >> (d & 31)  # lanes masked out below may shift by anything
    return np.where(nz & (d < 29), al, 0).sum(-1, dtype=np.int64), emax


def _round_dot(s: np.ndarray, e: np.ndarray) -> np.ndarray:
    """FP32 of the integer s times 2**e: nearest even, +0 below the normal range, Inf above it."""
    pow2 = ((e.astype(np.int64) + 1023) << 52).view(np.float64)  # 2**e, a normal float64
    v = s * pow2  # exact: |s| < 2**35
    return np.where(np.abs(v) < _ROUND_UP_MIN, np.float32(0), v.astype(np.float32))


def _mx_dots(a: np.ndarray, w: QuantTensor) -> np.ndarray:
    """Block dot products (M, N, K/32) of BF16 a (M, K) and MX4 or MX8 weights (N, K)."""
    (m, k), n = a.shape, w.shape[0]
    if w.fmt == "mx4":
        q = np.take(_FP4_X2_PAIRS, w.data, axis=0).reshape(n, k // 32, 32)
    else:
        q = w.data.view(np.int8).astype(np.float32)
    scale = w.scales.astype(np.int64)
    ea, sa = _bf16_fields(a, 0)
    # Usually the largest activation exponent of a block meets a nonzero weight, so it sets the shift
    # of every lane for all N. Lanes 12 or fewer steps below it shift left, so their sum is a matmul.
    amax = np.where(sa != 0, ea, 0).max(-1)
    d = amax[..., None] - ea
    f = np.where((sa != 0) & (d <= 12), sa << ((12 - d) & 15), 0)
    # Split f so each float32 sum is an integer below 2**24, so exact. The third column finds
    # the blocks where some lane with the largest exponent has a nonzero weight.
    r = np.stack([f >> 12, f & 4095, (sa != 0) & (d == 0)], -1).astype(np.float32)
    part = np.matmul(q.transpose(1, 0, 2), r.transpose(1, 2, 0, 3).reshape(-1, 32, 3 * m))
    part = part.reshape(-1, n, m, 3).transpose(2, 1, 0, 3).astype(np.int64)
    s = part[..., 0] * 4096 + part[..., 1]
    hit = part[..., 2] != 0
    # Lanes 13 to 28 steps below shift right and round down, so they are summed lane by lane.
    lm, lb, li = np.nonzero((sa != 0) & (d > 12) & (d < 29))
    if lm.size:
        low = (q[:, lb, li].astype(np.int64) * sa[lm, lb, li]) >> (d[lm, lb, li] - 12)
        np.add.at(s, (lm, slice(None), lb), low.T)
    # Elsewhere the largest exponent is lower (or the top weights cancel): redo those blocks lane by lane.
    emax = np.broadcast_to(amax[:, None, :], s.shape).copy()
    rm, rn, rb = np.nonzero(~hit & (amax > 0)[:, None, :])
    if rm.size:
        s_redo, emax_redo = _dot_exact(sa[rm, rb], q[rn, rb].astype(np.int32), ea[rm, rb])
        s[rm, rn, rb] = s_redo
        emax[rm, rn, rb] = emax_redo
    s[:, scale == 0] = 0  # a zero scale reads as zero weights
    return _round_dot(s, emax + scale + (-262 if w.fmt == "mx4" else -261) - 12)


@np.errstate(all="ignore")
def gemm(a: np.ndarray, w: np.ndarray | QuantTensor, src1_fp32: bool, acc: np.ndarray) -> np.ndarray:
    """RTL GEMM of a (M, K) and w (N, K), added into acc (M, N).

    BF16 and MX: each block of 32 K values is one exact dot product rounded to FP32 (see _dot_exact),
    then fp32_add adds the blocks into acc in K order. FP32 w (SRC1_FP32): one fp32_mul and
    fp32_add per K value, in order.
    """
    if acc.size == 0 or a.shape[1] == 0:
        return acc
    if isinstance(w, QuantTensor):
        return fold_add(acc, _mx_dots(a, w))
    pad = 0 if src1_fp32 else -a.shape[1] % 32
    if not src1_fp32:
        (ea, sa), (ew, sw) = _bf16_fields(a, pad), _bf16_fields(w, pad)
    step = max(1, (1 << 22) // (w.size + pad * len(w)))  # rows per chunk, to bound memory
    out = np.empty_like(acc)
    for i in range(0, len(a), step):
        rows = slice(i, i + step)
        if src1_fp32:
            terms = fp32_mul(a[rows, None, :], w[None])
        else:
            s, emax = _dot_exact(sa[rows, None], sw[None], ea[rows, None] + ew[None])
            terms = _round_dot(s, emax - 268 - 12)
        out[rows] = fold_add(acc[rows], terms)
    return out
