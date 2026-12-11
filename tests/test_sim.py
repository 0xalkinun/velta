"""TileSim: each instruction's data effect, bank conflicts, bounds checks, co-sim bundles."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from helpers import ALL_FP32, FP32_IN_OUT
from velta.isa import (
    AluOp, Bcast, GemmFlag, GemmFmt, Inst, Op, ReduceOp, SfuOp, VecFlag, alu, dma_gather, dma_load, dma_load_2d,
    dma_store, dma_store_2d, encode_program, gemm, halt, loop, reduce, sfu, wait_all, wait_dma,
)
from velta.quant import bf16_round, dequantize, pack_blocks, quantize
from velta.sim import (
    EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG, TileConfig, TileSim, TraceEvent, export_cosim_bundle,
    verify_cosim_bundle,
)


@pytest.fixture(params=["fast", "rtl"])
def sim(request) -> TileSim:
    return TileSim(dram_mb=4, cfg=replace(KINTEX7_480T_CFG, numerics=request.param))


# ---------------------------------------------------------------------------
# DMA
# ---------------------------------------------------------------------------


def test_dma_gather_and_2d_transfers(sim: TileSim) -> None:
    rng = np.random.default_rng(42)
    table = rng.standard_normal((16, 16)).astype(np.float32)
    sim.dram_write_bf16(0x0000, table)  # 16 rows of 32 bytes
    idx = np.array([15, 2, 7, 0], dtype="<u4")
    sim.dram_write(0x1000, idx.tobytes())
    prog = [
        dma_load(0x0000, 0x1000, 16, slot=0),  # the u32 indices
        wait_dma(1 << 0),
        dma_gather(0x0100, 0x0000, n_idx=4, row_bytes=32, idx_sram_addr=0x0000, slot=1),
        # Columns 4..11 of rows 0..3.
        dma_load_2d(0x0200, 0x0000 + 8, rows=4, row_bytes=16, stride=32, slot=2),
        wait_dma(0),
        dma_store(0x0100, 0x2000, 4 * 32, slot=0),
        dma_store_2d(0x0200, 0x3000 + 4, rows=4, row_bytes=16, stride=24, slot=1),
        wait_dma(0),
        halt(),
    ]
    stats = sim.run(encode_program(prog))
    assert stats.insts_executed == len(prog)
    gathered = sim.dram_read_bf16(0x2000, (4, 16))
    assert np.array_equal(gathered, bf16_round(table[idx]))
    for row in range(4):
        got_row = sim.dram_read_bf16(0x3000 + 4 + row * 24, (8,))
        assert np.array_equal(got_row, bf16_round(table[row, 4:12]))


@pytest.mark.parametrize(
    "make_dma",
    [
        pytest.param(lambda end: dma_load(0, end + 1, 0), id="load-1d"),
        pytest.param(lambda end: dma_load_2d(0, end + 1, 0, 16, 16), id="load-2d"),
        pytest.param(lambda end: dma_gather(0, end + 1, 0, 16, 0), id="gather"),
    ],
)
def test_zero_byte_dma_still_checks_dram_bounds(sim: TileSim, make_dma) -> None:
    with pytest.raises(IndexError):
        sim.run([make_dma(len(sim.dram)), halt()])


def test_zero_byte_dma_costs_nothing(sim: TileSim) -> None:
    prog = [dma_load(0, 0, 0), dma_load_2d(0, 0, 0, 16, 16), dma_gather(0, 0, 0, 16, 0), halt()]
    stats = sim.run(prog)
    assert stats.dma_busy_cycles == 0
    assert stats.total_dram_bytes == 0


def test_gather_energy_counts_index_bytes(sim: TileSim) -> None:
    sim.sram[0:16] = np.array([0, 1, 2, 3], dtype="<u4").tobytes()
    stats = sim.run([dma_gather(0x100, 0x0, 4, 16, 0x0), halt()])
    expected_pj = 64 * sim.cfg.dram_pj_per_byte + (64 + 16) * sim.cfg.sram_pj_per_byte
    assert abs(stats.energy_pj - expected_pj) < 1e-6


# ---------------------------------------------------------------------------
# GEMM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("fmt_name", "gemm_fmt"), [("mx4", GemmFmt.MX4), ("mx8", GemmFmt.MX8), ("bf16", GemmFmt.BF16)])
def test_gemm_matches_dequantized_reference(sim: TileSim, fmt_name: str, gemm_fmt) -> None:
    rng = np.random.default_rng(42)
    m, n, k = 3, 16, 64
    a = rng.standard_normal((m, k)).astype(np.float32) * 0.5
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.2
    qt = quantize(w, fmt_name)
    sim.sram_write_bf16(0x0000, a)
    packed = pack_blocks(qt)
    sim.sram[0x1000 : 0x1000 + len(packed)] = packed
    inst = gemm(0x4000, 0x0000, 0x1000, m, n, k, fmt=gemm_fmt, flags=GemmFlag.OUT_FP32)
    sim.run([inst, halt()])
    got = sim.sram_read_fp32(0x4000, (m, n))
    ref = (bf16_round(a) @ dequantize(qt).T).astype(np.float32)
    assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_gemm_k_split_accumulate_with_fp32_transposed_b(sim: TileSim) -> None:
    rng = np.random.default_rng(43)
    m, n, k = 3, 16, 64
    a = rng.standard_normal((m, k)).astype(np.float32) * 0.5
    b_kn = rng.standard_normal((k, n)).astype(np.float32) * 0.3
    sim.sram_write_bf16(0x0000, a[:, :32])
    sim.sram_write_bf16(0x0400, a[:, 32:])
    sim.sram_write_fp32(0x1000, b_kn[:32, :])
    sim.sram_write_fp32(0x2000, b_kn[32:, :])
    b_flags = GemmFlag.TRANSPOSE_B | GemmFlag.SRC1_FP32
    first_flags = b_flags | GemmFlag.OUT_FP32
    acc_flags = b_flags | GemmFlag.ACCUMULATE | GemmFlag.OUT_FP32
    sim.run([
        gemm(0x4000, 0x0000, 0x1000, m, n, 32, fmt=GemmFmt.BF16, flags=first_flags),
        gemm(0x4000, 0x0400, 0x2000, m, n, 32, fmt=GemmFmt.BF16, flags=acc_flags),
        alu(AluOp.CAST, 0x4800, 0x4000, 0, m, n, flags=VecFlag.SRC0_FP32),
        halt(),
    ])
    got = sim.sram_read_bf16(0x4800, (m, n))
    ref = bf16_round((bf16_round(a) @ b_kn).astype(np.float32))
    assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_gemm_accumulate_requires_fp32_output() -> None:
    inst = gemm(0x4000, 0, 0x1000, 3, 16, 32, fmt=GemmFmt.BF16, flags=GemmFlag.ACCUMULATE)
    with pytest.raises(ValueError):
        inst.encode()


# ---------------------------------------------------------------------------
# ALU
# ---------------------------------------------------------------------------

BINARY_REFS = {
    AluOp.ADD: lambda u, v: u + v, AluOp.SUB: lambda u, v: u - v, AluOp.MUL: lambda u, v: u * v, AluOp.MAX: np.maximum,
    AluOp.MIN: np.minimum,
}
ROWS, COLS = 4, 6
BCAST_SHAPES = {Bcast.ELEM: (ROWS, COLS), Bcast.SCALAR: (1, 1), Bcast.ROW: (ROWS, 1), Bcast.COL: (1, COLS)}


@pytest.mark.parametrize("bcast", list(BCAST_SHAPES), ids=lambda b: b.name.lower())
@pytest.mark.parametrize("op", list(BINARY_REFS), ids=lambda op: op.name.lower())
def test_alu_binary_op_with_broadcast(sim: TileSim, op: AluOp, bcast: Bcast) -> None:
    rng = np.random.default_rng(42)
    x0 = rng.standard_normal((ROWS, COLS)).astype(np.float32)
    x1 = rng.standard_normal(BCAST_SHAPES[bcast]).astype(np.float32)
    sim.sram_write_fp32(0x0000, x0)
    sim.sram_write_fp32(0x0400, x1)
    sim.run([alu(op, 0x0800, 0x0000, 0x0400, ROWS, COLS, bcast=bcast, flags=ALL_FP32), halt()])
    expected = BINARY_REFS[op](x0, x1)
    assert np.allclose(sim.sram_read_fp32(0x0800, (ROWS, COLS)), expected, atol=1e-6)


@pytest.mark.parametrize(
    ("op", "reference"), [(AluOp.NEG, np.negative), (AluOp.ABS, np.abs), (AluOp.COPY, np.copy)],
    ids=["neg", "abs", "copy"],
)
def test_alu_unary_op_ignores_src1(sim: TileSim, op: AluOp, reference) -> None:
    x0 = np.random.default_rng(42).standard_normal((ROWS, COLS)).astype(np.float32)
    sim.sram_write_fp32(0x0000, x0)
    # src1 points out of bounds on purpose: unary ops must not read it.
    sim.run([alu(op, 0x0800, 0x0000, 0xFFFFFF, ROWS, COLS, flags=FP32_IN_OUT), halt()])
    assert np.array_equal(sim.sram_read_fp32(0x0800, (ROWS, COLS)), reference(x0))


def test_alu_cast_fp32_to_bf16_and_back(sim: TileSim) -> None:
    x0 = np.random.default_rng(42).standard_normal((ROWS, COLS)).astype(np.float32)
    sim.sram_write_fp32(0x0000, x0)
    sim.run([
        alu(AluOp.CAST, 0x0800, 0x0000, 0, ROWS, COLS, flags=VecFlag.SRC0_FP32),
        alu(AluOp.CAST, 0x0C00, 0x0800, 0, ROWS, COLS, flags=VecFlag.OUT_FP32),
        halt(),
    ])
    assert np.array_equal(sim.sram_read_fp32(0x0C00, (ROWS, COLS)), bf16_round(x0))


@pytest.mark.filterwarnings("error")
def test_fp32_overflow_gives_inf_without_warnings(sim: TileSim) -> None:
    sim.sram_write_fp32(0x0000, np.full((2, 32), 1e38, dtype=np.float32))
    sim.sram_write_bf16(0x0400, np.full((2, 32), 1e30, dtype=np.float32))
    sim.sram_write_bf16(0x0800, np.full((2, 32), 1e30, dtype=np.float32))
    sim.run([
        alu(AluOp.MUL, 0x1000, 0x0000, 0x0000, 2, 32, flags=ALL_FP32),
        reduce(ReduceOp.SUM, 0x2000, 0x0000, 2, 32, flags=FP32_IN_OUT),
        gemm(0x3000, 0x0400, 0x0800, 2, 2, 32, fmt=GemmFmt.BF16, flags=GemmFlag.OUT_FP32),
        halt(),
    ])
    assert np.all(np.isposinf(sim.sram_read_fp32(0x1000, (2, 32))))
    assert np.all(np.isposinf(sim.sram_read_fp32(0x2000, (2,))))
    assert np.all(np.isposinf(sim.sram_read_fp32(0x3000, (2, 2))))


# ---------------------------------------------------------------------------
# SFU and REDUCE
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("error")
def test_sfu_exp2_recip_rsqrt(sim: TileSim) -> None:
    pos = np.array([[0.25, 1.0, 4.0, 9.0]], dtype=np.float32)
    sim.sram_write_fp32(0x0000, pos)
    sim.run([
        sfu(SfuOp.EXP2, 0x0100, 0x0000, 1, 4, flags=FP32_IN_OUT),
        sfu(SfuOp.RECIP, 0x0200, 0x0000, 1, 4, flags=FP32_IN_OUT),
        sfu(SfuOp.RSQRT, 0x0300, 0x0000, 1, 4, flags=FP32_IN_OUT),
        halt(),
    ])
    assert np.allclose(sim.sram_read_fp32(0x0100, (1, 4)), np.exp2(pos), atol=1e-6)
    assert np.allclose(sim.sram_read_fp32(0x0200, (1, 4)), 1.0 / pos, atol=1e-6)
    assert np.allclose(sim.sram_read_fp32(0x0300, (1, 4)), 1.0 / np.sqrt(pos), atol=1e-6)


@pytest.mark.filterwarnings("error")
def test_sfu_zero_and_negative_inputs_without_warnings(sim: TileSim) -> None:
    sim.sram_write_fp32(0x0000, np.array([[0.0, -1.0]], dtype=np.float32))
    sim.run([
        sfu(SfuOp.RECIP, 0x0100, 0x0000, 1, 2, flags=FP32_IN_OUT),
        sfu(SfuOp.RSQRT, 0x0200, 0x0000, 1, 2, flags=FP32_IN_OUT),
        halt(),
    ])
    recip = sim.sram_read_fp32(0x0100, (1, 2))
    rsqrt = sim.sram_read_fp32(0x0200, (1, 2))
    assert np.isposinf(recip[0, 0]) and recip[0, 1] == -1.0
    assert np.isposinf(rsqrt[0, 0]) and np.isnan(rsqrt[0, 1])


def test_reduce_sum_and_max_accumulate_in_fp32(sim: TileSim) -> None:
    x0 = np.random.default_rng(42).standard_normal((ROWS, COLS)).astype(np.float32)
    sim.sram_write_bf16(0x0000, x0)
    sim.run([
        reduce(ReduceOp.SUM, 0x0400, 0x0000, ROWS, COLS, flags=VecFlag.OUT_FP32),
        reduce(ReduceOp.MAX, 0x0500, 0x0000, ROWS, COLS, flags=VecFlag.OUT_FP32),
        halt(),
    ])
    x0_bf16 = bf16_round(x0)
    expected_sum = np.sum(x0_bf16, axis=1, dtype=np.float32)
    assert np.allclose(sim.sram_read_fp32(0x0400, (ROWS,)), expected_sum, atol=1e-6)
    assert np.array_equal(sim.sram_read_fp32(0x0500, (ROWS,)), np.max(x0_bf16, axis=1))


def test_reduce_rejects_zero_columns(sim: TileSim) -> None:
    with pytest.raises(ValueError):
        sim.run([reduce(ReduceOp.SUM, 0x0400, 0x0000, ROWS, 0), halt()])


# ---------------------------------------------------------------------------
# LOOP, HALT, WAIT
# ---------------------------------------------------------------------------


def _increment_then(*tail: Inst) -> list[Inst]:
    """Add 1.0 to SRAM[0x0000], then run `tail`."""
    return [alu(AluOp.ADD, 0x0000, 0x0000, 0x0010, 1, 1, flags=ALL_FP32), *tail]


def test_four_nested_loops_and_halt_stops_early(sim: TileSim) -> None:
    sim.sram_write_fp32(0x0000, np.array([0.0], dtype=np.float32))
    sim.sram_write_fp32(0x0010, np.array([1.0], dtype=np.float32))
    prog = _increment_then(loop(0, 2), loop(0, 3), loop(0, 2), loop(0, 2), halt())
    prog += _increment_then()  # unreachable after HALT
    sim.run(prog)
    assert sim.sram_read_fp32(0x0000, (1,))[0] == 24.0


def test_five_nested_loops_rejected(sim: TileSim) -> None:
    prog = _increment_then(*[loop(0, 2)] * 5, halt())
    with pytest.raises(RuntimeError):
        sim.run(prog)


@pytest.mark.parametrize("target_pc", [5, 99])
def test_loop_target_past_program_end_raises_index_error(sim: TileSim, target_pc: int) -> None:
    with pytest.raises(IndexError):
        sim.run([loop(target_pc, 2), halt()])


def test_loop_rejects_forward_jump(sim: TileSim) -> None:
    with pytest.raises(ValueError):
        sim.run([loop(1, 2), halt()])


@pytest.mark.parametrize(
    "wait",
    [
        pytest.param(Inst(Op.WAIT, flags=0), id="no-flags"),
        pytest.param(Inst(Op.WAIT, flags=4), id="bad-flags"),
        pytest.param(Inst(Op.WAIT, flags=1, slot=16), id="slot-mask-over-4-bits"),
    ],
)
def test_sim_validates_unencoded_wait(sim: TileSim, wait: Inst) -> None:
    with pytest.raises(ValueError):
        sim.run([wait, halt()])


# ---------------------------------------------------------------------------
# Bank conflicts and bounds (RTL_EXACT_CFG)
# ---------------------------------------------------------------------------

BANK = RTL_EXACT_CFG.sram_bank_bytes


@pytest.fixture
def rtl_sim_with_weights() -> tuple[TileSim, np.ndarray, bytes]:
    """An RTL_EXACT_CFG sim with activations at DRAM 0x0 and MX4 weights at 0x2000 and 0x8000."""
    rng = np.random.default_rng(11)
    a = rng.standard_normal((8, 64)).astype(np.float32)
    w_bytes = pack_blocks(quantize(rng.standard_normal((64, 64)).astype(np.float32), "mx4"))
    sim = TileSim(dram_mb=4, cfg=RTL_EXACT_CFG)
    sim.dram_write_bf16(0x0000, a)
    sim.dram_write(0x2000, w_bytes)
    sim.dram_write(0x8000, w_bytes)
    return sim, a, w_bytes


def _overlapped_mx4_program(a: np.ndarray, w_bytes: bytes) -> list[Inst]:
    """Load weights into bank 2 while a GEMM uses banks 0, 1, and 3, then store the result."""
    return [
        dma_load(0 * BANK, 0x0000, a.size * 2, slot=0),
        dma_load(1 * BANK, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(2 * BANK, 0x8000, len(w_bytes), slot=2),
        gemm(3 * BANK, 0 * BANK, 1 * BANK, 8, 64, 64, fmt=GemmFmt.MX4),
        wait_all(0),
        dma_store(3 * BANK, 0x10000, 8 * 64 * 2, slot=0),
        wait_dma(0),
        halt(),
    ]


def test_rtl_config_has_128_kib_banks() -> None:
    assert BANK == 128 * 1024


def test_dma_on_another_bank_overlaps_gemm_without_conflict(rtl_sim_with_weights) -> None:
    sim, a, w_bytes = rtl_sim_with_weights
    trace: list[TraceEvent] = []
    stats = sim.run(_overlapped_mx4_program(a, w_bytes), trace=trace)
    assert stats.bank_conflicts == 0
    assert stats.overlap_cycles > 0
    assert len(trace) > 0


def test_gemm_issued_before_dma_also_overlaps(rtl_sim_with_weights) -> None:
    sim, a, w_bytes = rtl_sim_with_weights
    prog = [
        dma_load(0 * BANK, 0x0000, a.size * 2, slot=0),
        dma_load(1 * BANK, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        gemm(3 * BANK, 0 * BANK, 1 * BANK, 8, 64, 64, fmt=GemmFmt.MX4),
        dma_load(2 * BANK, 0x8000, len(w_bytes), slot=2),
        wait_all(0),
        halt(),
    ]
    stats = sim.run(prog)
    assert stats.bank_conflicts == 0
    assert stats.overlap_cycles > 0


def test_dma_into_bank_read_by_gemm_conflicts(rtl_sim_with_weights) -> None:
    sim, a, w_bytes = rtl_sim_with_weights
    prog = [
        dma_load(0 * BANK, 0x0000, a.size * 2, slot=0),
        dma_load(1 * BANK, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(1 * BANK + 4096, 0x8000, len(w_bytes), slot=2),  # bank 1 again
        gemm(3 * BANK, 0 * BANK, 1 * BANK, 8, 64, 64, fmt=GemmFmt.MX4),
        wait_all(0),
        halt(),
    ]
    stats = sim.run(prog)
    assert stats.bank_conflicts >= 1
    assert stats.bank_conflict_stall_cycles > 0


def test_queued_dma_conflicts_with_later_compute(rtl_sim_with_weights) -> None:
    sim, a, w_bytes = rtl_sim_with_weights
    prog = [
        dma_load(0 * BANK, 0x0000, a.size * 2, slot=0),
        dma_load(1 * BANK, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(2 * BANK, 0x8000, len(w_bytes) * 8, slot=1),  # first queued DMA, bank 2
        dma_load(4 * BANK, 0x8000, len(w_bytes) * 8, slot=2),  # second queued DMA, bank 4
        gemm(3 * BANK, 0 * BANK, 1 * BANK, 8, 64, 64, fmt=GemmFmt.MX4),  # banks 0, 1, 3: clean
        alu(AluOp.NEG, 4 * BANK + 8192, 3 * BANK, 0, 8, 64),  # writes bank 4 during the DMA
        wait_all(0),
        halt(),
    ]
    stats = sim.run(prog)
    assert stats.bank_conflicts >= 1
    assert stats.bank_conflict_stall_cycles > 0


@pytest.mark.parametrize(
    "make_inst",
    [
        pytest.param(lambda s, d: dma_load(s - 8, 0, 16), id="dma-load-sram-end"),
        pytest.param(lambda s, d: dma_load(0, d - 8, 16), id="dma-load-dram-end"),
        pytest.param(lambda s, d: dma_store(s - 8, 0, 16), id="dma-store-sram-end"),
        pytest.param(lambda s, d: dma_load_2d(s - 4, 0, 2, 8, 8), id="dma-load-2d-sram-end"),
        pytest.param(lambda s, d: dma_gather(0, 0, 2, 16, s - 4), id="gather-index-sram-end"),
        pytest.param(lambda s, d: alu(AluOp.ADD, s - 4, 0, 0, 2, 4), id="alu-sram-end"),
        pytest.param(lambda s, d: sfu(SfuOp.EXP2, s - 4, 0, 2, 4), id="sfu-sram-end"),
        pytest.param(lambda s, d: reduce(ReduceOp.SUM, s - 2, 0, 4, 4), id="reduce-sram-end"),
        pytest.param(
            lambda s, d: gemm(s - 4, 0, 0, 4, 4, 32, fmt=GemmFmt.BF16), id="gemm-sram-end"
        ),
    ],
)
def test_out_of_bounds_access_raises(make_inst) -> None:
    sim = TileSim(dram_mb=4, cfg=RTL_EXACT_CFG)
    with pytest.raises(IndexError):
        sim.run([make_inst(len(sim.sram), len(sim.dram)), halt()])


# ---------------------------------------------------------------------------
# Timing models
# ---------------------------------------------------------------------------

GEMV_MX8 = [gemm(0, 400_000, 200_000, 1, 576, 576, fmt=GemmFmt.MX8), halt()]
EXP2_X1024 = [sfu(SfuOp.EXP2, 0, 4096, rows=1, cols=1024), halt()]


def _cycles(cfg: TileConfig, prog: list[Inst]) -> int:
    return TileSim(dram_mb=1, cfg=cfg).run(prog).total_cycles


def test_each_config_names_its_timing_and_numerics() -> None:
    assert (RTL_EXACT_CFG.timing, RTL_EXACT_CFG.numerics) == ("rtl", "rtl")
    assert (KINTEX7_480T_CFG.timing, KINTEX7_480T_CFG.numerics) == ("ideal", "fast")
    assert (EDGE_LPDDR5X_CFG.timing, EDGE_LPDDR5X_CFG.numerics) == ("ideal", "fast")


def test_timing_field_not_vec_lanes_picks_the_cost_model() -> None:
    # The RTL numbers match docs/isa.md section 4.
    assert _cycles(RTL_EXACT_CFG, GEMV_MX8) == 19584
    assert _cycles(RTL_EXACT_CFG, EXP2_X1024) == 7168
    ideal_8_lanes = replace(RTL_EXACT_CFG, timing="ideal")
    assert _cycles(ideal_8_lanes, GEMV_MX8) == 8 + 576 * 576 // 128
    assert _cycles(ideal_8_lanes, EXP2_X1024) == 4 + 1024 // 8
    rtl_32_lanes = replace(KINTEX7_480T_CFG, timing="rtl")
    assert _cycles(rtl_32_lanes, EXP2_X1024) == 1024 // 32 * 56


def test_cfg_none_means_rtl_exact_cfg() -> None:
    assert TileSim(dram_mb=1, cfg=None).cfg is RTL_EXACT_CFG


def test_unknown_timing_model_or_numerics_rejected() -> None:
    with pytest.raises(ValueError, match="timing"):
        TileConfig(timing="RTL")
    with pytest.raises(ValueError, match="numerics"):
        TileConfig(numerics="exact")


# ---------------------------------------------------------------------------
# Co-simulation bundles
# ---------------------------------------------------------------------------


def test_cosim_bundle_export_and_verify(rtl_sim_with_weights, tmp_path: Path) -> None:
    sim, a, w_bytes = rtl_sim_with_weights
    bundle = tmp_path / "vec0"
    export_cosim_bundle(
        bundle, sim=sim, program=_overlapped_mx4_program(a, w_bytes), dram_used=0x12000,
        outputs=[{"name": "y", "dram_addr": 0x10000, "size": 8 * 64 * 2}], name="mx4_overlap",
    )
    manifest = verify_cosim_bundle(bundle)
    assert manifest["isa_version"] == "v0.2"
    assert manifest["sim_stats"]["bank_conflicts"] == 0
    assert manifest["sim_stats"]["overlap_cycles"] > 0
    on_disk = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["name"] == "mx4_overlap"


COPY_16_BYTES = [dma_load(0, 0, 16), wait_dma(0), dma_store(0, 16, 16), wait_dma(0), halt()]


@pytest.fixture
def small_bundle(sim: TileSim, tmp_path: Path) -> Path:
    bundle = tmp_path / "b"
    export_cosim_bundle(
        bundle, sim=sim, program=COPY_16_BYTES, dram_used=32, outputs=[{"name": "ok", "dram_addr": 16, "size": 16}]
    )
    verify_cosim_bundle(bundle)
    return bundle


@pytest.mark.parametrize("cfg", [KINTEX7_480T_CFG, RTL_EXACT_CFG], ids=["kintex7", "rtl"])
def test_cosim_bundle_without_timing_key_still_verifies(cfg: TileConfig, tmp_path: Path) -> None:
    # Bundles written before `timing` or `numerics` existed have no such keys in tile_cfg.
    bundle = tmp_path / "old"
    sim = TileSim(dram_mb=4, cfg=replace(cfg, numerics="fast"))  # what such bundles used
    export_cosim_bundle(
        bundle, sim=sim, program=COPY_16_BYTES[:-1] + EXP2_X1024, dram_used=32,
        outputs=[{"name": "ok", "dram_addr": 16, "size": 16}],
    )
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["tile_cfg"]["timing"], manifest["tile_cfg"]["numerics"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    verify_cosim_bundle(bundle)


def test_cosim_bundle_rejects_output_past_dram_used(sim: TileSim, tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        export_cosim_bundle(
            tmp_path / "b", sim=sim, program=COPY_16_BYTES, dram_used=32,
            outputs=[{"name": "bad", "dram_addr": 24, "size": 16}],
        )


def test_cosim_bundle_detects_tampered_golden_dram(small_bundle: Path) -> None:
    golden = small_bundle / "dram_golden.bin"
    raw = golden.read_bytes()
    golden.write_bytes(bytes([raw[0] ^ 0xFF]) + raw[1:])
    # Must be a ValueError, not an assert, so it also fires under python -O.
    with pytest.raises(ValueError):
        verify_cosim_bundle(small_bundle)


def test_cosim_bundle_detects_wrong_isa_version(small_bundle: Path) -> None:
    manifest_path = small_bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["isa_version"] = "v0.1"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_cosim_bundle(small_bundle)
