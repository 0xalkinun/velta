"""The @velta.kernel DSL and KernelBuilder guards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from helpers import cosine, swiglu
from velta.compiler import verify_zero_bank_conflicts
from velta.dsl import KernelBuilder, kernel
from velta.isa import GemmFmt, dma_load, gemm, halt
from velta.quant import dequantize, quantize
from velta.runtime import SimBackend
from velta.sim import KINTEX7_480T_CFG, RTL_EXACT_CFG


@kernel
def mx4_swiglu_kernel(k, m=4, h=128, inter=128):
    x_a = k.arg("x", (m, h), "bf16")
    wg_a = k.arg("wg", (inter, h), "bf16", fmt="mx4")
    wu_a = k.arg("wu", (inter, h), "bf16", fmt="mx4")
    wd_a = k.arg("wd", (h, inter), "bf16", fmt="mx4")
    c_a = k.arg("consts", (4,), "fp32")  # [log2(e), 1.0, -126.0, 126.0]
    y_a = k.arg("y", (m, h), "bf16", is_output=True)
    sx = k.sram((m, h), bank=0)
    sc = k.sram((4,), bank=0, dtype="fp32")
    sg = k.sram((m, inter), bank=1, dtype="fp32")
    su = k.sram((m, inter), bank=2, dtype="bf16")
    st = k.sram((m, inter), bank=3, dtype="fp32")
    sb = k.sram((m, inter), bank=6, dtype="bf16")
    sy = k.sram((m, h), bank=7, dtype="bf16")
    wp = k.sram(wg_a.nbytes, bank=4)
    wq = k.sram(wu_a.nbytes, bank=5)
    k.load(sx, x_a, slot=0)
    k.load(sc, c_a, slot=0)
    k.load(wp, wg_a, slot=0)
    k.wait_dma(1 << 0)
    # Load wu into bank 5 while the gate GEMM reads bank 4.
    k.load(wq, wu_a, slot=1)
    k.gemm(sg, sx, wp, m, inter, h, fmt="mx4", out_fp32=True)
    k.wait_comp()
    k.wait_dma(1 << 1)
    # Load wd into bank 4 while the up GEMM and SiLU use bank 5 and others.
    k.load(wp, wd_a, slot=0)
    k.gemm(su, sx, wq, m, inter, h, fmt="mx4")
    k.neg(st, sg, rows=m, cols=inter)
    k.mul(st, st, sc, rows=m, cols=inter, bcast="scalar")
    k.exp2(st, st, rows=m, cols=inter)
    k.add(st, st, sc.offset(4), rows=m, cols=inter, bcast="scalar")
    k.recip(st, st, rows=m, cols=inter)
    k.mul(st, sg, st, rows=m, cols=inter)
    k.mul(sb, st, su, rows=m, cols=inter)
    k.wait_dma(1 << 0)
    k.gemm(sy, sb, wp, m, h, inter, fmt="mx4")
    k.wait_comp()
    k.store(sy, y_a, slot=0)
    k.wait_dma(1 << 0)


@kernel
def loop_add_kernel(k):
    xa = k.arg("x", (1, 16), "fp32")
    ya = k.arg("y", (1, 16), "fp32", is_output=True)
    sx = k.sram((1, 16), bank=0, dtype="fp32")
    k.load(sx, xa, slot=0)
    k.wait_dma(1 << 0)
    with k.loop(3):
        k.add(sx, sx, sx, rows=1, cols=16)
    k.wait_comp()
    k.store(sx, ya, slot=0)
    k.wait_dma(1 << 0)


def test_double_buffered_swiglu_kernel() -> None:
    ck = mx4_swiglu_kernel()
    assert ck.bank_proof.verified
    assert ck.bank_proof.conflicts == 0
    assert ck.bank_proof.overlap_pairs >= 2
    rng = np.random.default_rng(15)
    x = rng.standard_normal((4, 128)).astype(np.float32)
    wg = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    wu = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    wd = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    consts = np.array([1.0 / math.log(2.0), 1.0, -126.0, 126.0], dtype=np.float32)
    q_wg, q_wu, q_wd = quantize(wg, "mx4"), quantize(wu, "mx4"), quantize(wd, "mx4")
    backend = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    inputs = {"x": x, "wg": q_wg, "wu": q_wu, "wd": q_wd, "consts": consts}
    outs, res = ck.execute(backend, inputs)
    assert res.bank_conflicts == 0
    assert res.overlap_cycles > 0
    quantized_ref = swiglu(x, dequantize(q_wg), dequantize(q_wu), dequantize(q_wd))
    assert cosine(outs["y"], quantized_ref) > 0.999
    assert cosine(outs["y"], swiglu(x, wg, wu, wd)) > 0.98


def test_loop_kernel_repeats_body() -> None:
    lk = loop_add_kernel()
    assert lk.bank_proof.verified
    v = np.arange(1, 17, dtype=np.float32).reshape(1, 16)
    outs, res = lk.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": v})
    assert res.bank_conflicts == 0
    assert np.allclose(outs["y"], v * 8.0)


def test_execute_rejects_backend_with_other_cfg() -> None:
    lk = loop_add_kernel()
    backend = SimBackend(dram_mb=8, cfg=KINTEX7_480T_CFG)
    with pytest.raises(ValueError, match="'Velta-Kintex7-480T'.*'Velta-RTL-AXI4'"):
        lk.execute(backend, {"x": np.ones((1, 16), np.float32)})


def test_run_is_execute_with_keyword_inputs() -> None:
    lk = loop_add_kernel()
    v = np.arange(1, 17, dtype=np.float32).reshape(1, 16)
    out_run, res_run = lk.run(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), x=v)
    out_exec, res_exec = lk.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": v})
    assert np.array_equal(out_run["y"], out_exec["y"]) and res_run == res_exec


def test_bank_check_flags_dma_and_gemm_on_same_bank() -> None:
    prog = [
        dma_load(0, 0, 1024, slot=0),
        gemm(0, 0, 2048, 4, 32, 32, GemmFmt.BF16),  # bank 0 while DMA slot 0 is in flight
        halt(),
    ]
    proof = verify_zero_bank_conflicts(prog, RTL_EXACT_CFG)
    assert not proof.verified
    assert proof.conflicts >= 1


def test_kernel_builder_rejects_unknown_dtype() -> None:
    with pytest.raises(ValueError):
        KernelBuilder(RTL_EXACT_CFG).arg("bad", (4,), dtype="int8")


def test_kernel_builder_rejects_empty_sram_buffer() -> None:
    with pytest.raises(ValueError):
        KernelBuilder(RTL_EXACT_CFG).sram(0, bank=0)


def test_failed_sram_allocation_leaves_bank_cursor_unchanged() -> None:
    kb = KernelBuilder(RTL_EXACT_CFG)
    with pytest.raises(MemoryError):
        kb.sram(RTL_EXACT_CFG.sram_bank_bytes + 64, bank=0)
    assert kb._bank_cursor[0] == 0
