"""velta/numerics.py: rules of the RTL's arithmetic, and its fast paths against the lane-by-lane model.

The commercial RTL co-simulation checks the model byte for byte. These tests pin rules
that plain IEEE float32 gets wrong, so a change that breaks them fails here too.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from velta import numerics
from velta.isa import AluOp, GemmFlag, GemmFmt, ReduceOp, SfuOp, alu, gemm, halt, reduce, sfu
from velta.quant import pack_blocks, quantize, unpack_blocks
from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG, TileSim


@pytest.fixture(autouse=True)
def _no_fp_warnings():
    # TileSim runs the model under np.errstate too; Inf - Inf and overflow are expected here.
    with np.errstate(all="ignore"):
        yield


def f32(*bits: int) -> np.ndarray:
    return np.array(bits, dtype=np.uint32).view(np.float32)


def bits(x: np.ndarray) -> list[int]:
    return [int(b) for b in np.asarray(x, dtype=np.float32).ravel().view(np.uint32)]


NAN, INF, NEG_INF, ONE, SUBNORMAL = 0x7FC00001, 0x7F800000, 0xFF800000, 0x3F800000, 0x00000001


def test_fp32_add_special_operands() -> None:
    a = f32(0, NAN, INF, 0x80000000, SUBNORMAL, 0x00C00000, NAN)
    b = f32(NAN, ONE, NEG_INF, 0x80000000, ONE, 0x80800000, 0)
    # zero + NaN keeps the NaN; NaN + 1 is Inf; Inf - Inf takes a's sign; -0 + -0 is +0;
    # a subnormal reads as zero; a subnormal result is +0; NaN + 0 keeps the NaN.
    assert bits(numerics.fp32_add(a, b)) == [NAN, INF, INF, 0, ONE, 0, NAN]


def test_fp32_mul_rounds_below_normal_range_to_signed_zero() -> None:
    # 4095 * 4097 * 2**-150 = 2**-126 - 2**-150: IEEE float32 rounds it up to 2**-126, the RTL gives zero.
    a = np.float32(4095 * 2.0**-75)
    b = np.float32(-4097 * 2.0**-75)
    assert bits(a * b) == [0x80800000]
    assert bits(numerics.fp32_mul(np.array([a]), np.array([b]))) == [0x80000000]
    # Zero times NaN or Inf is a signed zero; NaN times 2 is Inf.
    assert bits(numerics.fp32_mul(f32(0x80000000, NAN), f32(INF, 0x40000000))) == [0x80000000, INF]


def test_alu_max_and_min_compare_bits_and_return_src1_on_ties() -> None:
    x0, x1 = f32(0, NAN, 0x80000000), f32(0x80000000, INF, 0)
    assert bits(numerics.alu(AluOp.MAX, x0, x1)) == [0x80000000, NAN, 0]
    assert bits(numerics.alu(AluOp.MIN, x0, x1)) == [0x80000000, INF, 0]


def test_sfu_special_values() -> None:
    x = f32(0xC2FC0000, NAN, 0x43000000, 0x32000000)  # -126, NaN, 128, 2**-27
    assert bits(numerics.sfu(SfuOp.EXP2, x)) == [0x00800000, 0x7FC00000, INF, ONE]
    x = f32(0, 0x80000000, 0xBF800000, SUBNORMAL, INF)
    assert bits(numerics.sfu(SfuOp.RSQRT, x)) == [INF, NEG_INF, 0x7FC00000, INF, 0]
    assert bits(numerics.sfu(SfuOp.RECIP, f32(0x80000000, NEG_INF, 0x40000000))) == [NEG_INF, 0x80000000, 0x3F000000]


def _bf16_gemm(a: list[float], w: list[float]) -> int:
    acc = np.zeros((1, 1), np.float32)
    out = numerics.gemm(np.array([a], np.float32), np.array([w], np.float32), False, acc)
    return bits(out)[0]


def test_dot_block_aligns_products_and_rounds_down() -> None:
    # 1 - 1 cancels. The third product, -(1 + 2**-7) * 2**-20, is 20 exponent steps below the largest.
    # Aligned with 12 guard bits it is -64.5 units of 2**-26, rounded toward minus infinity to -65.
    assert _bf16_gemm([1, 1, 1], [1, -1, -(1 + 2**-7) * 2**-20]) == bits(np.float32(-65 * 2.0**-26))[0]
    # 28 steps below still counts (as -2**-26); 29 steps below is dropped.
    assert _bf16_gemm([1, 1, 1], [1, -1, -(2.0**-28)]) == bits(np.float32(-(2.0**-26)))[0]
    assert _bf16_gemm([1, 1, 1], [1, -1, -(2.0**-29)]) == 0


def _mx_dots_lane_by_lane(a: np.ndarray, w) -> np.ndarray:
    ea, sa = numerics._bf16_fields(a, 0)
    if w.fmt == "mx4":
        q = np.take(numerics._FP4_X2_PAIRS, w.data, axis=0).reshape(w.shape[0], -1, 32)
    else:
        q = w.data.view(np.int8)
    s, emax = numerics._dot_exact(sa[:, None], q.astype(np.int32)[None], ea[:, None])
    s[:, w.scales == 0] = 0
    return numerics._round_dot(s, emax + w.scales.astype(np.int64) + (-262 if w.fmt == "mx4" else -261) - 12)


@pytest.mark.parametrize("fmt", ["mx4", "mx8"])
def test_mx_fast_path_matches_lane_by_lane_model(fmt: str) -> None:
    rng = np.random.default_rng(5)
    m, n, k = 5, 40, 160
    a = rng.standard_normal((m, k)).astype(np.float32) * np.float32(2.0) ** rng.integers(-24, 24, (m, k))
    a[rng.random((m, k)) < 0.1] = 0
    w = rng.standard_normal((n, k)).astype(np.float32)
    w[rng.random((n, k)) < 0.3] = 0  # zero weights on the top lanes force the slow path
    w[:3, :32] = 0  # zero scale
    qt = unpack_blocks(pack_blocks(quantize(w, fmt)), fmt, (n, k))
    a = numerics._f32(numerics._bits(a) & 0xFFFF0000)
    assert bits(numerics._mx_dots(a, qt)) == bits(_mx_dots_lane_by_lane(a, qt))


def test_fold_add_matches_one_add_at_a_time() -> None:
    rng = np.random.default_rng(6)
    terms = rng.standard_normal((300, 20)).astype(np.float32)
    terms[:100, 5] = f32(INF, NEG_INF, NAN, SUBNORMAL)[rng.integers(0, 4, 100)]
    acc = rng.standard_normal(300).astype(np.float32)
    terms[100:200] *= np.float32(2.0**-124)  # some partial sums fall below the normal range
    acc[100:200] *= np.float32(2.0**-124)
    want = acc
    for i in range(terms.shape[1]):
        want = numerics.fp32_add(want, terms[:, i])
    assert bits(numerics.fold_add(acc, terms)) == bits(want)


def test_reduce_sum_lane_order() -> None:
    # Lane 0 adds 2**24, 1, then -2**24 and loses the 1; the other lanes add 1 each.
    x = np.zeros((1, 17), np.float32)
    x[0, [0, 8, 16]] = [2.0**24, 1, -(2.0**24)]
    x[0, [1, 2, 3, 4, 5, 6, 7]] = 1
    assert numerics.reduce(ReduceOp.SUM, x, 8)[0] == 7


def test_numerics_do_not_change_cycles() -> None:
    rng = np.random.default_rng(7)
    a = rng.standard_normal((4, 64)).astype(np.float32)
    w = pack_blocks(quantize(rng.standard_normal((64, 64)).astype(np.float32), "mx4"))
    prog = [
        gemm(0x8000, 0, 0x1000, 4, 64, 64, fmt=GemmFmt.MX4),
        gemm(0x9000, 0, 0, 4, 4, 64, fmt=GemmFmt.BF16, flags=GemmFlag.OUT_FP32),
        alu(AluOp.MUL, 0xA000, 0, 0, 4, 64),
        sfu(SfuOp.EXP2, 0xB000, 0, 4, 64),
        reduce(ReduceOp.SUM, 0xC000, 0, 4, 64),
        halt(),
    ]
    for cfg in (RTL_EXACT_CFG, KINTEX7_480T_CFG, EDGE_LPDDR5X_CFG):
        counts = set()
        for num in ("rtl", "fast"):
            sim = TileSim(dram_mb=1, cfg=replace(cfg, numerics=num))
            sim.sram_write_bf16(0, a)
            sim.sram[0x1000 : 0x1000 + len(w)] = w
            st = sim.run(prog)
            counts.add((st.total_cycles, st.mac_busy_cycles, st.vec_busy_cycles, st.energy_pj))
        assert len(counts) == 1
