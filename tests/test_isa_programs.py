"""Common layers written directly in the 8-instruction ISA and run on TileSim."""

from __future__ import annotations

import numpy as np
import pytest

from helpers import cosine
from velta.isa import (
    AluOp,
    Bcast,
    GemmFmt,
    ReduceOp,
    SfuOp,
    VecFlag,
    alu,
    dma_load,
    dma_store,
    encode_program,
    gemm,
    halt,
    reduce,
    sfu,
    wait_all,
    wait_comp,
    wait_dma,
)
from velta.quant import bf16_round, dequantize, quantize
from velta.sim import EDGE_LPDDR5X_CFG, TileSim

ALL_FP32 = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
SRC0_OUT_FP32 = VecFlag.SRC0_FP32 | VecFlag.OUT_FP32
SRC1_OUT_FP32 = VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
LOG2E = float(np.log2(np.e))
ROWS, COLS = 4, 64


@pytest.fixture
def sim() -> TileSim:
    return TileSim(dram_mb=8, cfg=EDGE_LPDDR5X_CFG)


def test_rmsnorm_in_seven_instructions(sim: TileSim) -> None:
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((ROWS, COLS)).astype(np.float32)
    w = (rng.standard_normal((COLS,)) * 0.2 + 1.0).astype(np.float32)
    eps = 1e-5
    sim.sram_write_bf16(0x0000, x)
    sim.sram_write_bf16(0x1000, w)
    sim.sram_write_fp32(0x1400, np.array([1.0 / COLS], dtype=np.float32))
    sim.sram_write_fp32(0x1404, np.array([eps], dtype=np.float32))
    sim.run([
        alu(AluOp.MUL, 0x2000, 0x0000, 0x0000, ROWS, COLS, Bcast.ELEM, VecFlag.OUT_FP32),
        reduce(ReduceOp.SUM, 0x3000, 0x2000, ROWS, COLS, SRC0_OUT_FP32),
        alu(AluOp.MUL, 0x3000, 0x3000, 0x1400, ROWS, 1, Bcast.SCALAR, ALL_FP32),
        alu(AluOp.ADD, 0x3000, 0x3000, 0x1404, ROWS, 1, Bcast.SCALAR, ALL_FP32),
        sfu(SfuOp.RSQRT, 0x3100, 0x3000, ROWS, 1, SRC0_OUT_FP32),
        alu(AluOp.MUL, 0x2000, 0x0000, 0x3100, ROWS, COLS, Bcast.ROW, SRC1_OUT_FP32),
        alu(AluOp.MUL, 0x4000, 0x2000, 0x1000, ROWS, COLS, Bcast.COL, VecFlag.SRC0_FP32),
        halt(),
    ])
    got = sim.sram_read_bf16(0x4000, (ROWS, COLS))
    ref = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w
    assert cosine(got, ref) > 0.9999


def test_softmax_in_seven_instructions(sim: TileSim) -> None:
    logits = np.random.default_rng(2027).standard_normal((ROWS, COLS)).astype(np.float32) * 2.0
    sim.sram_write_bf16(0x0000, logits)
    sim.sram_write_fp32(0x1400, np.array([LOG2E], dtype=np.float32))
    sim.run([
        reduce(ReduceOp.MAX, 0x3000, 0x0000, ROWS, COLS, VecFlag.OUT_FP32),
        alu(AluOp.SUB, 0x2000, 0x0000, 0x3000, ROWS, COLS, Bcast.ROW, SRC1_OUT_FP32),
        alu(AluOp.MUL, 0x2000, 0x2000, 0x1400, ROWS, COLS, Bcast.SCALAR, ALL_FP32),
        sfu(SfuOp.EXP2, 0x2000, 0x2000, ROWS, COLS, SRC0_OUT_FP32),
        reduce(ReduceOp.SUM, 0x3100, 0x2000, ROWS, COLS, SRC0_OUT_FP32),
        sfu(SfuOp.RECIP, 0x3100, 0x3100, ROWS, 1, SRC0_OUT_FP32),
        alu(
            AluOp.MUL, 0x4000, 0x2000, 0x3100, ROWS, COLS, Bcast.ROW,
            VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32,
        ),
        halt(),
    ])
    got = sim.sram_read_bf16(0x4000, (ROWS, COLS))
    shifted = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    ref = shifted / np.sum(shifted, axis=-1, keepdims=True)
    assert cosine(got, ref) > 0.9999
    assert np.allclose(np.sum(got, axis=-1), 1.0, atol=1e-2)


def test_silu_in_five_instructions(sim: TileSim) -> None:
    x = np.random.default_rng(2028).standard_normal((ROWS, COLS)).astype(np.float32)
    sim.sram_write_bf16(0x0000, x)
    sim.sram_write_fp32(0x1400, np.array([-LOG2E], dtype=np.float32))
    sim.sram_write_fp32(0x1404, np.array([1.0], dtype=np.float32))
    sim.run([
        alu(AluOp.MUL, 0x2000, 0x0000, 0x1400, ROWS, COLS, Bcast.SCALAR, SRC1_OUT_FP32),
        sfu(SfuOp.EXP2, 0x2000, 0x2000, ROWS, COLS, SRC0_OUT_FP32),
        alu(AluOp.ADD, 0x2000, 0x2000, 0x1404, ROWS, COLS, Bcast.SCALAR, ALL_FP32),
        sfu(SfuOp.RECIP, 0x2000, 0x2000, ROWS, COLS, SRC0_OUT_FP32),
        alu(AluOp.MUL, 0x4000, 0x0000, 0x2000, ROWS, COLS, Bcast.ELEM, VecFlag.SRC1_FP32),
        halt(),
    ])
    got = sim.sram_read_bf16(0x4000, (ROWS, COLS))
    assert cosine(got, x / (1.0 + np.exp(-x))) > 0.9999


def test_rope_split_half_in_six_instructions(sim: TileSim) -> None:
    rng = np.random.default_rng(2029)
    heads, half = 4, 32
    x0 = rng.standard_normal((heads, half)).astype(np.float32)
    x1 = rng.standard_normal((heads, half)).astype(np.float32)
    angles = np.linspace(0.0, 3.14, half, dtype=np.float32)
    cos_v, sin_v = np.cos(angles), np.sin(angles)
    sim.sram_write_bf16(0x0000, x0)
    sim.sram_write_bf16(0x0400, x1)
    sim.sram_write_bf16(0x0800, cos_v)
    sim.sram_write_bf16(0x0900, sin_v)
    both_fp32 = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32
    sim.run([
        alu(AluOp.MUL, 0x1000, 0x0000, 0x0800, heads, half, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x1400, 0x0400, 0x0900, heads, half, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.SUB, 0x2000, 0x1000, 0x1400, heads, half, Bcast.ELEM, both_fp32),
        alu(AluOp.MUL, 0x1000, 0x0000, 0x0900, heads, half, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x1400, 0x0400, 0x0800, heads, half, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.ADD, 0x2400, 0x1000, 0x1400, heads, half, Bcast.ELEM, both_fp32),
        halt(),
    ])
    y0 = sim.sram_read_bf16(0x2000, (heads, half))
    y1 = sim.sram_read_bf16(0x2400, (heads, half))
    assert cosine(y0, x0 * cos_v - x1 * sin_v) > 0.9999
    assert cosine(y1, x0 * sin_v + x1 * cos_v) > 0.9999


def _align64(n: int) -> int:
    return (n + 63) & ~63


def test_double_buffered_mx4_swiglu_mlp(sim: TileSim) -> None:
    rng = np.random.default_rng(2030)
    m, d_in, d_mid = 8, 128, 256
    x = rng.standard_normal((m, d_in)).astype(np.float32) * 0.5
    w_gate = quantize(rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.1, "mx4")
    w_up = quantize(rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.1, "mx4")
    w_down = quantize(rng.standard_normal((d_in, d_mid)).astype(np.float32) * 0.1, "mx4")

    # DRAM layout.
    d_x, d_const, d_wg = 0x0000, 0x1000, 0x2000
    d_wu = d_wg + _align64(w_gate.nbytes)
    d_wd = d_wu + _align64(w_up.nbytes)
    d_out = d_wd + _align64(w_down.nbytes)
    sim.dram_write_bf16(d_x, x)
    sim.dram_write_fp32(d_const, np.array([-LOG2E, 1.0], dtype=np.float32))
    sim.dram_write_quant(d_wg, w_gate)
    sim.dram_write_quant(d_wu, w_up)
    sim.dram_write_quant(d_wd, w_down)

    # SRAM banks: 0 = x and constants, 1 = ping weights, 2 = pong weights, 3 = activations.
    bank = sim.cfg.sram_bank_bytes
    s_x, s_neg_log2e, s_one = 0 * bank, 0 * bank + 0x1000, 0 * bank + 0x1004
    s_ping, s_pong = 1 * bank, 2 * bank
    s_gate = 3 * bank
    s_up = 3 * bank + 0x2000
    s_tmp = 3 * bank + 0x4000
    s_hidden = 3 * bank + 0x8000
    s_out = 3 * bank + 0xA000
    prog = [
        dma_load(s_x, d_x, m * d_in * 2, slot=0),
        dma_load(s_neg_log2e, d_const, 8, slot=1),
        dma_load(s_ping, d_wg, w_gate.nbytes, slot=2),
        wait_dma(0),
        # Fetch W_up into bank 2 while the gate GEMM uses banks 0, 1, 3.
        dma_load(s_pong, d_wu, w_up.nbytes, slot=1),
        gemm(s_gate, s_x, s_ping, m, d_mid, d_in, fmt=GemmFmt.MX4),
        wait_all(1 << 1),
        # Fetch W_down into bank 1 while up GEMM, SiLU, and multiply use banks 0, 2, 3.
        dma_load(s_ping, d_wd, w_down.nbytes, slot=0),
        gemm(s_up, s_x, s_pong, m, d_mid, d_in, fmt=GemmFmt.MX4),
        alu(AluOp.MUL, s_tmp, s_gate, s_neg_log2e, m, d_mid, Bcast.SCALAR, SRC1_OUT_FP32),
        sfu(SfuOp.EXP2, s_tmp, s_tmp, m, d_mid, SRC0_OUT_FP32),
        alu(AluOp.ADD, s_tmp, s_tmp, s_one, m, d_mid, Bcast.SCALAR, ALL_FP32),
        sfu(SfuOp.RECIP, s_tmp, s_tmp, m, d_mid, SRC0_OUT_FP32),
        alu(AluOp.MUL, s_tmp, s_gate, s_tmp, m, d_mid, Bcast.ELEM, SRC1_OUT_FP32),
        alu(AluOp.MUL, s_hidden, s_tmp, s_up, m, d_mid, Bcast.ELEM, VecFlag.SRC0_FP32),
        wait_dma(1 << 0),
        gemm(s_out, s_hidden, s_ping, m, d_in, d_mid, fmt=GemmFmt.MX4),
        wait_comp(),
        dma_store(s_out, d_out, m * d_in * 2, slot=0),
        wait_dma(0),
        halt(),
    ]
    stats = sim.run(encode_program(prog))
    assert stats.bank_conflicts == 0
    assert stats.overlap_cycles > 0

    got = sim.dram_read_bf16(d_out, (m, d_in))
    x_bf16 = bf16_round(x)
    gate = x_bf16 @ dequantize(w_gate).T
    up = x_bf16 @ dequantize(w_up).T
    ref = ((gate / (1.0 + np.exp(-gate))) * up) @ dequantize(w_down).T
    assert cosine(got, ref) > 0.9999
