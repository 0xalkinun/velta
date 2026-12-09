"""Comprehensive pure-NumPy test suite for Velta v0.2 (M6.1)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import warnings
import numpy as np

import velta
from velta.isa import (
    INST_BYTES,
    ISA_VERSION,
    AluOp,
    Bcast,
    DmaOp,
    GemmFlag,
    GemmFmt,
    Inst,
    Op,
    ReduceOp,
    SfuOp,
    VecFlag,
    WaitFlag,
    alu,
    decode_program,
    dma_gather,
    dma_load,
    dma_load_2d,
    dma_store,
    dma_store_2d,
    encode_program,
    gemm,
    halt,
    loop,
    reduce,
    sfu,
    wait_all,
    wait_comp,
    wait_dma,
)
from velta.native import NativeBackend, ensure_libvelta
from velta.quant import (
    BITS_PER_ELEM,
    BLOCK_BYTES,
    FORMATS,
    FP4_E2M1_LUT,
    GROUP_SIZE,
    bf16_bytes_to_f32,
    bf16_round,
    bf16_u16_to_f32,
    dequantize,
    f32_to_bf16_bytes,
    f32_to_bf16_u16,
    pack_blocks,
    quantize,
    row_bytes,
    tensor_nbytes,
    unpack_blocks,
)
from velta.runtime import SimBackend
from velta.sim import (
    EDGE_LPDDR5X_CFG,
    KINTEX7_480T_CFG,
    RTL_EXACT_CFG,
    TileSim,
    TraceEvent,
    export_cosim_bundle,
    verify_cosim_bundle,
)
from velta.weights import SafetensorsStore, resolve_model_path


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0.0 else 1.0


def _expect_exc(exc_type: type[BaseException], fn) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_isa_roundtrip_and_bit_layout() -> None:
    assert ISA_VERSION == "v0.2"
    assert INST_BYTES == 16
    assert Path("docs/isa.md").read_text(encoding="utf-8").find('ISA_VERSION = "v0.2"') != -1

    # Exact bit-layout check: unified [15:0] header + Format B (40-bit DRAM addr)
    d = dma_load(sram_addr=0x123456, dram_addr=0xAB_CDEF_0123, size=0x654321, slot=3)
    raw = d.encode()
    assert len(raw) == 16
    w = int.from_bytes(raw, "little")
    assert (w & 0xF) == Op.DMA
    assert ((w >> 4) & 0xF) == 0
    assert ((w >> 8) & 0xF) == DmaOp.LOAD_1D
    assert ((w >> 12) & 0xF) == 3
    assert ((w >> 16) & 0xFFFFFF) == 0x123456
    assert ((w >> 40) & 0xFFFFFFFFFF) == 0xAB_CDEF_0123
    assert ((w >> 80) & 0xFFFFFF) == 0x654321
    assert ((w >> 104) & 0xFFFFFF) == 0
    assert Inst.decode(raw) == d

    # Exact bit-layout check: Format A
    g = gemm(
        dst=0x112233, src0=0x445566, src1=0x778899, m=0xABCD, n=0x123, k=0x456,
        fmt=GemmFmt.BF16, flags=GemmFlag.ACCUMULATE | GemmFlag.OUT_FP32 | GemmFlag.TRANSPOSE_B | GemmFlag.SRC1_FP32,
    )
    gw = int.from_bytes(g.encode(), "little")
    assert (gw & 0xF) == Op.GEMM
    assert ((gw >> 4) & 0xF) == 0xF
    assert ((gw >> 8) & 0xF) == GemmFmt.BF16
    assert ((gw >> 12) & 0xF) == 0
    assert ((gw >> 16) & 0xFFFFFF) == 0x112233
    assert ((gw >> 40) & 0xFFFFFF) == 0x445566
    assert ((gw >> 64) & 0xFFFFFF) == 0x778899
    assert ((gw >> 88) & 0xFFFF) == 0xABCD
    assert ((gw >> 104) & 0xFFF) == 0x123
    assert ((gw >> 116) & 0xFFF) == 0x456
    assert Inst.decode(g.encode()) == g

    # Exact bit-layout check: WAIT header (flags=WaitFlag, slot=4-bit DMA mask)
    wi = wait_all(0b0101)
    ww = int.from_bytes(wi.encode(), "little")
    assert (ww & 0xF) == Op.WAIT and ((ww >> 4) & 0xF) == WaitFlag.WAIT_ALL and ((ww >> 12) & 0xF) == 0b0101
    assert Inst.decode(wi.encode()) == wi

    # Round-trip EVERY opcode and subop
    insts: list[Inst] = [
        dma_load(0x100, 0x2000, 4096, slot=0),
        dma_store(0x200, 0x4000, 2048, slot=1),
        dma_load_2d(0x300, 0x8000, rows=16, row_bytes=128, stride=512, slot=2),
        dma_store_2d(0x400, 0x9000, rows=8, row_bytes=64, stride=256, slot=3),
        dma_gather(0x500, 0xA000, n_idx=12, row_bytes=64, idx_sram_addr=0x600, slot=1),
        *[gemm(0x1000, 0x2000, 0x3000, 4, 32, 64, fmt=f, flags=GemmFlag.OUT_FP32) for f in GemmFmt],
        *[alu(op, 0x100, 0x200, 0x300, rows=4, cols=8, bcast=bc, flags=VecFlag.OUT_FP32) for op in AluOp for bc in Bcast],
        *[sfu(op, 0x100, 0x200, rows=2, cols=16, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32) for op in SfuOp],
        *[reduce(op, 0x100, 0x200, rows=3, cols=32, flags=VecFlag.OUT_FP32) for op in ReduceOp],
        wait_dma(0),
        wait_dma(0b1010),
        wait_comp(),
        wait_all(0b0101),
        loop(target_pc=2, count=10),
        halt(),
    ]
    blob = encode_program(insts)
    assert len(blob) == len(insts) * INST_BYTES
    assert decode_program(blob) == insts


def test_isa_strict_validation() -> None:
    # Reject bool and float on every field
    _expect_exc(TypeError, lambda: Inst(Op.HALT, flags=True).encode())
    _expect_exc(TypeError, lambda: dma_load(True, 0, 16).encode())
    _expect_exc(TypeError, lambda: dma_load(0, 0, 16.5).encode())  # type: ignore[arg-type]
    _expect_exc(TypeError, lambda: gemm(0, 0, 0, 1, 1, 32, flags=True).encode())
    _expect_exc(TypeError, lambda: alu(AluOp.ADD, 0, 0, 0, rows=False).encode())
    _expect_exc(TypeError, lambda: dma_load_2d(0, 0, rows=True, row_bytes=16, stride=16))

    # Reject out-of-range fields, invalid opcodes/subops, and Format-A/B mixups
    _expect_exc(ValueError, lambda: Inst(Op.DMA, subop=5).encode())
    _expect_exc(ValueError, lambda: dma_load(0, 0, 16, slot=4).encode())
    _expect_exc(ValueError, lambda: dma_load(0x1000000, 0, 16).encode())
    _expect_exc(ValueError, lambda: dma_load(0, 1 << 40, 16).encode())
    _expect_exc(ValueError, lambda: dma_load_2d(0, 0, rows=0x1000, row_bytes=16, stride=16))
    _expect_exc(ValueError, lambda: Inst(Op.DMA, subop=0, dst=16).encode())
    _expect_exc(ValueError, lambda: Inst(Op.GEMM, subop=3).encode())
    _expect_exc(ValueError, lambda: gemm(0, 0, 0, 1, 1, 32, fmt=GemmFmt.MX4, flags=GemmFlag.TRANSPOSE_B).encode())
    _expect_exc(ValueError, lambda: gemm(0, 0, 0, 1, 1, 32, fmt=GemmFmt.MX8, flags=GemmFlag.SRC1_FP32).encode())
    _expect_exc(ValueError, lambda: gemm(0, 0, 0, 0x10000, 1, 32).encode())
    _expect_exc(ValueError, lambda: gemm(0, 0, 0, 1, 0x1000, 32).encode())
    _expect_exc(ValueError, lambda: Inst(Op.GEMM, sram_addr=16).encode())
    _expect_exc(ValueError, lambda: Inst(Op.ALU, subop=9).encode())
    _expect_exc(ValueError, lambda: Inst(Op.ALU, subop=0, dim2=4).encode())
    _expect_exc(ValueError, lambda: Inst(Op.SFU, subop=3).encode())
    _expect_exc(ValueError, lambda: Inst(Op.REDUCE, subop=2).encode())
    _expect_exc(ValueError, lambda: Inst(Op.WAIT, flags=0).encode())
    _expect_exc(ValueError, lambda: Inst(Op.WAIT, flags=4).encode())
    _expect_exc(ValueError, lambda: loop(0, 0).encode())
    _expect_exc(ValueError, lambda: Inst.decode(b"\x08" + b"\x00" * 15))
    _expect_exc(ValueError, lambda: Inst.decode(b"\x00" * 15))
    _expect_exc(ValueError, lambda: decode_program(b"\x00" * 17))


def test_quant_mx4_mx8_bf16_and_edge_cases() -> None:
    assert FORMATS == ("mx4", "mx8", "bf16")
    assert BITS_PER_ELEM == {"mx4": 4.25, "mx8": 8.25, "bf16": 16.0}
    assert BLOCK_BYTES == {"mx4": 17, "mx8": 33, "bf16": 64}
    assert row_bytes(64, "mx4") == 34
    assert row_bytes(64, "mx8") == 66
    assert row_bytes(64, "bf16") == 128
    assert tensor_nbytes((8, 64), "mx4") == 8 * 34
    assert tensor_nbytes((8, 64), "mx8") == 8 * 66
    assert tensor_nbytes((8, 63), "bf16") == 8 * 126

    # Reject retired INT4 / INT8 cleanly
    arr = np.zeros((4, 32), dtype=np.float32)
    for bad in ("int4", "int8", "fp8", "q4_0"):
        _expect_exc(ValueError, lambda f=bad: quantize(arr, f))
        _expect_exc(ValueError, lambda f=bad: row_bytes(32, f))
        _expect_exc(ValueError, lambda f=bad: tensor_nbytes((4, 32), f))
        _expect_exc(ValueError, lambda f=bad: unpack_blocks(b"\x00" * 128, f, (4, 32)))

    # BF16 IEEE RNE tie-to-even + specials (-0.0, inf, NaN)
    tie_u32 = np.array([0x3F808000, 0x3F818000, 0x80000000, 0x7F800000, 0x7FC00001], dtype=np.uint32)
    bits = f32_to_bf16_u16(tie_u32.view(np.float32))
    assert bits.tolist() == [0x3F80, 0x3F82, 0x8000, 0x7F80, 0x7FC0]
    raw_bf16 = f32_to_bf16_bytes(np.array([1.5, -2.25, 0.0, 3.0], dtype=np.float32))
    assert np.allclose(bf16_bytes_to_f32(raw_bf16 + b"\xFF" * 10, (4,)), [1.5, -2.25, 0.0, 3.0])
    assert np.array_equal(bf16_u16_to_f32(bits[:4]), bf16_round(tie_u32[:4].view(np.float32)))

    # Exact FP4 grid roundtrip
    grid = np.tile(FP4_E2M1_LUT, 2).reshape(1, GROUP_SIZE)
    q_grid = quantize(grid, "mx4")
    assert np.allclose(dequantize(q_grid), grid, atol=0.0)

    # Pack / unpack roundtrip including padded trailing bytes + short buffer rejection
    rng = np.random.default_rng(7)
    w = rng.standard_normal((16, 128)).astype(np.float32) * 0.1
    for fmt, min_cos in (("mx4", 0.98), ("mx8", 0.9999), ("bf16", 0.99999)):
        qt = quantize(w, fmt)
        assert qt.nbytes == tensor_nbytes(w.shape, fmt)
        assert abs(qt.bits_per_elem - BITS_PER_ELEM[fmt]) < 1e-6
        packed = pack_blocks(qt)
        assert len(packed) == qt.nbytes
        unpacked = unpack_blocks(packed + b"\xAA" * 64, fmt, w.shape)
        dq = dequantize(unpacked)
        assert np.array_equal(dq, dequantize(qt))
        assert _cos(w, dq) > min_cos
        _expect_exc(ValueError, lambda p=packed, f=fmt: unpack_blocks(p[:-1], f, w.shape))

    # Subnormals (1e-44), large finite (1e38), all-zeros — zero warnings, finite output
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for val in (0.0, 1e-44, -1e-44, 1e38, 3.3e38):
            x = np.full((2, 32), val, dtype=np.float32)
            for fmt in FORMATS:
                dq = dequantize(quantize(x, fmt))
                assert np.all(np.isfinite(dq))
        x_max = np.full((2, 32), 3.4e38, dtype=np.float32)
        for fmt in ("mx4", "mx8"):
            assert np.all(np.isfinite(dequantize(quantize(x_max, fmt))))
        _expect_exc(ValueError, lambda: quantize(np.array([np.nan] * 32, dtype=np.float32), "mx4"))
        _expect_exc(ValueError, lambda: quantize(np.array([np.inf] * 32, dtype=np.float32), "mx8"))

    # Zero-retraining real SmolLM-135M weight validation if cached locally
    smol = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if smol is not None:
        store = SafetensorsStore.open(smol)
        real_w = store.load("model.layers.0.mlp.gate_proj.weight")[:64, :256]
        x = rng.standard_normal((4, 256)).astype(np.float32)
        ref = bf16_round(x) @ real_w.T
        for fmt, min_w_cos, min_y_cos in (("mx4", 0.985, 0.985), ("mx8", 0.9999, 0.9999)):
            dq = dequantize(quantize(real_w, fmt))
            assert _cos(real_w, dq) > min_w_cos
            assert _cos(ref, bf16_round(x) @ dq.T) > min_y_cos


def test_sim_all_dma_gemm_alu_sfu_reduce_control() -> None:
    rng = np.random.default_rng(42)
    sim = TileSim(dram_mb=4, cfg=KINTEX7_480T_CFG)

    # 1. DMA: LOAD_1D, STORE_1D, LOAD_2D, STORE_2D, GATHER
    table = rng.standard_normal((16, 16)).astype(np.float32)
    sim.dram_write_bf16(0x0000, table)  # 16 rows * 32 bytes = 512 bytes
    idx = np.array([15, 2, 7, 0], dtype="<u4")
    sim.dram_write(0x1000, idx.tobytes())
    prog = [
        dma_load(0x0000, 0x1000, 16, slot=0),                            # load u32 indices
        wait_dma(1 << 0),
        dma_gather(0x0100, 0x0000, n_idx=4, row_bytes=32, idx_sram_addr=0x0000, slot=1),
        dma_load_2d(0x0200, 0x0000 + 8, rows=4, row_bytes=16, stride=32, slot=2),  # cols 4..11 of rows 0..3
        wait_dma(0),
        dma_store(0x0100, 0x2000, 4 * 32, slot=0),
        dma_store_2d(0x0200, 0x3000 + 4, rows=4, row_bytes=16, stride=24, slot=1),
        wait_dma(0),
        halt(),
    ]
    st = sim.run(encode_program(prog))
    assert st.insts_executed == len(prog)
    gathered = sim.dram_read_bf16(0x2000, (4, 16))
    assert np.array_equal(gathered, bf16_round(table[idx]))
    for r in range(4):
        got_row = sim.dram_read_bf16(0x3000 + 4 + r * 24, (8,))
        assert np.array_equal(got_row, bf16_round(table[r, 4:12]))

    # 2. GEMM: MX4, MX8, BF16, TRANSPOSE_B, SRC1_FP32, ACCUMULATE, OUT_FP32
    m, n, k = 3, 16, 64
    a = rng.standard_normal((m, k)).astype(np.float32) * 0.5
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.2
    a_bf16 = bf16_round(a)
    for fmt_name, gfmt in (("mx4", GemmFmt.MX4), ("mx8", GemmFmt.MX8), ("bf16", GemmFmt.BF16)):
        qt = quantize(w, fmt_name)
        sim.sram_write_bf16(0x0000, a)
        packed = pack_blocks(qt)
        sim.sram[0x1000 : 0x1000 + len(packed)] = packed
        sim.run([gemm(0x4000, 0x0000, 0x1000, m, n, k, fmt=gfmt, flags=GemmFlag.OUT_FP32), halt()])
        got = sim.sram_read_fp32(0x4000, (m, n))
        ref = (a_bf16 @ dequantize(qt).T).astype(np.float32)
        assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # K-split ACCUMULATE + BF16 TRANSPOSE_B + SRC1_FP32
    b_kn = rng.standard_normal((k, n)).astype(np.float32) * 0.3
    sim.sram_write_bf16(0x0000, a[:, :32])
    sim.sram_write_bf16(0x0400, a[:, 32:])
    sim.sram_write_fp32(0x1000, b_kn[:32, :])
    sim.sram_write_fp32(0x2000, b_kn[32:, :])
    f_b = GemmFlag.TRANSPOSE_B | GemmFlag.SRC1_FP32
    sim.run([
        gemm(0x4000, 0x0000, 0x1000, m, n, 32, fmt=GemmFmt.BF16, flags=f_b | GemmFlag.OUT_FP32),
        gemm(0x4000, 0x0400, 0x2000, m, n, 32, fmt=GemmFmt.BF16, flags=f_b | GemmFlag.ACCUMULATE | GemmFlag.OUT_FP32),
        alu(AluOp.CAST, 0x4800, 0x4000, 0, m, n, flags=VecFlag.SRC0_FP32),
        halt(),
    ])
    got_acc = sim.sram_read_bf16(0x4800, (m, n))
    ref_acc = bf16_round((a_bf16 @ b_kn).astype(np.float32))
    assert np.allclose(got_acc, ref_acc, atol=1e-5, rtol=1e-5)
    try:
        gemm(0x4000, 0, 0x1000, m, n, 32, fmt=GemmFmt.BF16, flags=GemmFlag.ACCUMULATE).encode()
        raise AssertionError('expected ValueError')
    except ValueError:
        pass

    # 3. ALU: ALL 9 subops x ALL 4 Bcast modes + CAST BF16<->FP32
    r, c = 4, 6
    x0 = rng.standard_normal((r, c)).astype(np.float32)
    sim.sram_write_fp32(0x0000, x0)
    bcast_inputs = {
        Bcast.ELEM: rng.standard_normal((r, c)).astype(np.float32),
        Bcast.SCALAR: np.array([[2.5]], dtype=np.float32),
        Bcast.ROW: rng.standard_normal((r, 1)).astype(np.float32),
        Bcast.COL: rng.standard_normal((1, c)).astype(np.float32),
    }
    bin_refs = {
        AluOp.ADD: lambda u, v: u + v,
        AluOp.SUB: lambda u, v: u - v,
        AluOp.MUL: lambda u, v: u * v,
        AluOp.MAX: np.maximum,
        AluOp.MIN: np.minimum,
    }
    f_all = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
    for bc, x1 in bcast_inputs.items():
        sim.sram_write_fp32(0x0400, x1)
        for op_e, fn in bin_refs.items():
            sim.run([alu(op_e, 0x0800, 0x0000, 0x0400, r, c, bcast=bc, flags=f_all), halt()])
            assert np.allclose(sim.sram_read_fp32(0x0800, (r, c)), fn(x0, x1), atol=1e-6)

    for op_e, ref_y in ((AluOp.NEG, -x0), (AluOp.ABS, np.abs(x0)), (AluOp.COPY, x0)):
        # Pass an OOB src1 intentionally to prove unary ops ignore src1 safely!
        sim.run([alu(op_e, 0x0800, 0x0000, 0xFFFFFF, r, c, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32), halt()])
        assert np.array_equal(sim.sram_read_fp32(0x0800, (r, c)), ref_y)

    # CAST FP32 -> BF16 -> FP32
    sim.run([
        alu(AluOp.CAST, 0x0800, 0x0000, 0, r, c, flags=VecFlag.SRC0_FP32),
        alu(AluOp.CAST, 0x0C00, 0x0800, 0, r, c, flags=VecFlag.OUT_FP32),
        halt(),
    ])
    assert np.array_equal(sim.sram_read_fp32(0x0C00, (r, c)), bf16_round(x0))

    # 4. SFU: EXP2, RECIP, RSQRT (normal + IEEE-754 edge values with zero warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pos = np.array([[0.25, 1.0, 4.0, 9.0]], dtype=np.float32)
        sim.sram_write_fp32(0x0000, pos)
        sim.run([
            sfu(SfuOp.EXP2, 0x0100, 0x0000, 1, 4, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            sfu(SfuOp.RECIP, 0x0200, 0x0000, 1, 4, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            sfu(SfuOp.RSQRT, 0x0300, 0x0000, 1, 4, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            halt(),
        ])
        assert np.allclose(sim.sram_read_fp32(0x0100, (1, 4)), np.exp2(pos), atol=1e-6)
        assert np.allclose(sim.sram_read_fp32(0x0200, (1, 4)), 1.0 / pos, atol=1e-6)
        assert np.allclose(sim.sram_read_fp32(0x0300, (1, 4)), 1.0 / np.sqrt(pos), atol=1e-6)
        # Edge values: zero and negative (must not emit RuntimeWarning)
        edge = np.array([[0.0, -1.0]], dtype=np.float32)
        sim.sram_write_fp32(0x0000, edge)
        sim.run([
            sfu(SfuOp.RECIP, 0x0100, 0x0000, 1, 2, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            sfu(SfuOp.RSQRT, 0x0200, 0x0000, 1, 2, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            halt(),
        ])
        rec = sim.sram_read_fp32(0x0100, (1, 2))
        rsq = sim.sram_read_fp32(0x0200, (1, 2))
        assert np.isposinf(rec[0, 0]) and rec[0, 1] == -1.0
        assert np.isposinf(rsq[0, 0]) and np.isnan(rsq[0, 1])

    # 5. REDUCE: SUM, MAX (FP32 accumulation)
    sim.sram_write_bf16(0x0000, x0)
    sim.run([
        reduce(ReduceOp.SUM, 0x0400, 0x0000, r, c, flags=VecFlag.OUT_FP32),
        reduce(ReduceOp.MAX, 0x0500, 0x0000, r, c, flags=VecFlag.OUT_FP32),
        halt(),
    ])
    x0_b = bf16_round(x0)
    assert np.allclose(sim.sram_read_fp32(0x0400, (r,)), np.sum(x0_b, axis=1, dtype=np.float32), atol=1e-6)
    assert np.array_equal(sim.sram_read_fp32(0x0500, (r,)), np.max(x0_b, axis=1))
    _expect_exc(ValueError, lambda: sim.run([reduce(ReduceOp.SUM, 0x0400, 0x0000, r, 0), halt()]))

    # 6. LOOP: 4-deep nested loops + 5-deep limit + HALT early stop
    sim.sram_write_fp32(0x0000, np.array([0.0], dtype=np.float32))
    sim.sram_write_fp32(0x0010, np.array([1.0], dtype=np.float32))
    nested4 = [
        alu(AluOp.ADD, 0x0000, 0x0000, 0x0010, 1, 1, flags=f_all),
        loop(0, 2),
        loop(0, 3),
        loop(0, 2),
        loop(0, 2),
        halt(),
        alu(AluOp.ADD, 0x0000, 0x0000, 0x0010, 1, 1, flags=f_all),  # unreachable after HALT
    ]
    sim.run(nested4)
    assert sim.sram_read_fp32(0x0000, (1,))[0] == 24.0
    nested5 = [alu(AluOp.ADD, 0x0000, 0x0000, 0x0010, 1, 1, flags=f_all), loop(0, 2), loop(0, 2), loop(0, 2), loop(0, 2), loop(0, 2), halt()]
    _expect_exc(RuntimeError, lambda: sim.run(nested5))
    _expect_exc(IndexError, lambda: sim.run([loop(99, 2), halt()]))


def test_sim_bank_conflicts_oob_and_cosim_bundle() -> None:
    sim = TileSim(dram_mb=4, cfg=RTL_EXACT_CFG)
    bank_sz = sim.cfg.sram_bank_bytes
    assert bank_sz == 128 * 1024

    # Clean 0-conflict overlap (DMA -> Bank 2 while GEMM uses Bank 0, 1, 3)
    rng = np.random.default_rng(11)
    a = rng.standard_normal((8, 64)).astype(np.float32)
    w = quantize(rng.standard_normal((64, 64)).astype(np.float32), "mx4")
    w_bytes = pack_blocks(w)
    sim.dram_write_bf16(0x0000, a)
    sim.dram_write(0x2000, w_bytes)
    sim.dram_write(0x8000, w_bytes)

    trace_ok: list[TraceEvent] = []
    prog_ok = [
        dma_load(0 * bank_sz, 0x0000, a.size * 2, slot=0),
        dma_load(1 * bank_sz, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(2 * bank_sz, 0x8000, len(w_bytes), slot=2),  # Bank 2 (disjoint!)
        gemm(3 * bank_sz, 0 * bank_sz, 1 * bank_sz, 8, 64, 64, fmt=GemmFmt.MX4),
        wait_all(0),
        dma_store(3 * bank_sz, 0x10000, 8 * 64 * 2, slot=0),
        wait_dma(0),
        halt(),
    ]
    st_ok = sim.run(prog_ok, trace=trace_ok)
    assert st_ok.bank_conflicts == 0
    assert st_ok.overlap_cycles > 0
    assert len(trace_ok) > 0

    # COMP-before-DMA order also tracks overlap with 0 conflicts
    prog_rev = [
        dma_load(0 * bank_sz, 0x0000, a.size * 2, slot=0),
        dma_load(1 * bank_sz, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        gemm(3 * bank_sz, 0 * bank_sz, 1 * bank_sz, 8, 64, 64, fmt=GemmFmt.MX4),
        dma_load(2 * bank_sz, 0x8000, len(w_bytes), slot=2),
        wait_all(0),
        halt(),
    ]
    st_rev = sim.run(prog_rev)
    assert st_rev.bank_conflicts == 0
    assert st_rev.overlap_cycles > 0

    # Deliberate same-bank conflict (DMA writes Bank 1 while GEMM reads Bank 1)
    prog_bad = [
        dma_load(0 * bank_sz, 0x0000, a.size * 2, slot=0),
        dma_load(1 * bank_sz, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(1 * bank_sz + 4096, 0x8000, len(w_bytes), slot=2),  # Same Bank 1!
        gemm(3 * bank_sz, 0 * bank_sz, 1 * bank_sz, 8, 64, 64, fmt=GemmFmt.MX4),
        wait_all(0),
        halt(),
    ]
    st_bad = sim.run(prog_bad)
    assert st_bad.bank_conflicts >= 1
    assert st_bad.bank_conflict_stall_cycles > 0

    # Non-monotonic queued DMA window test (DMA slot 2 queued behind slot 1 conflicts with 2nd compute op)
    prog_q = [
        dma_load(0 * bank_sz, 0x0000, a.size * 2, slot=0),
        dma_load(1 * bank_sz, 0x2000, len(w_bytes), slot=1),
        wait_dma(0),
        dma_load(2 * bank_sz, 0x8000, len(w_bytes) * 8, slot=1),      # Bank 2 (first queued DMA)
        dma_load(4 * bank_sz, 0x8000, len(w_bytes) * 8, slot=2),      # Bank 4 (second queued DMA)
        gemm(3 * bank_sz, 0 * bank_sz, 1 * bank_sz, 8, 64, 64, fmt=GemmFmt.MX4),  # Banks 0,1,3 (clean overlap)
        alu(AluOp.NEG, 4 * bank_sz + 8192, 3 * bank_sz, 0, 8, 64),    # Writes Bank 4 while queued DMA2 is active!
        wait_all(0),
        halt(),
    ]
    st_q = sim.run(prog_q)
    assert st_q.bank_conflicts >= 1 and st_q.bank_conflict_stall_cycles > 0

    # OOB IndexError guards across DRAM and SRAM
    sram_end = len(sim.sram)
    dram_end = len(sim.dram)
    _expect_exc(IndexError, lambda: sim.run([dma_load(sram_end - 8, 0, 16), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_load(0, dram_end - 8, 16), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_store(sram_end - 8, 0, 16), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_load_2d(sram_end - 4, 0, 2, 8, 8), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_gather(0, 0, 2, 16, sram_end - 4), halt()]))
    _expect_exc(IndexError, lambda: sim.run([alu(AluOp.ADD, sram_end - 4, 0, 0, 2, 4), halt()]))
    _expect_exc(IndexError, lambda: sim.run([sfu(SfuOp.EXP2, sram_end - 4, 0, 2, 4), halt()]))
    _expect_exc(IndexError, lambda: sim.run([reduce(ReduceOp.SUM, sram_end - 2, 0, 4, 4), halt()]))
    _expect_exc(IndexError, lambda: sim.run([gemm(sram_end - 4, 0, 0, 4, 4, 32, fmt=GemmFmt.BF16), halt()]))

    # export_cosim_bundle & verify_cosim_bundle
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "vec0"
        sim2 = TileSim(dram_mb=4, cfg=RTL_EXACT_CFG)
        sim2.dram_write_bf16(0x0000, a)
        sim2.dram_write(0x2000, w_bytes)
        sim2.dram_write(0x8000, w_bytes)
        export_cosim_bundle(
            bdir, sim=sim2, program=prog_ok, dram_used=0x12000,
            outputs=[{"name": "y", "dram_addr": 0x10000, "size": 8 * 64 * 2}], name="mx4_overlap",
        )
        manifest = verify_cosim_bundle(bdir)
        assert manifest["isa_version"] == "v0.2"
        assert manifest["sim_stats"]["bank_conflicts"] == 0
        assert manifest["sim_stats"]["overlap_cycles"] > 0
        assert json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))["name"] == "mx4_overlap"


def test_runtime_sim_and_native_backend_parity() -> None:
    so = ensure_libvelta()
    assert so.is_file()

    rng = np.random.default_rng(99)
    a = rng.standard_normal((4, 64)).astype(np.float32) * 0.5
    w = quantize(rng.standard_normal((32, 64)).astype(np.float32) * 0.2, "mx4")
    w_raw = pack_blocks(w)
    prog = encode_program([
        dma_load(0x0000, 0x0000, a.size * 2, slot=0),
        dma_load(0x1000, 0x1000, len(w_raw), slot=1),
        wait_dma(0),
        gemm(0x4000, 0x0000, 0x1000, 4, 32, 64, fmt=GemmFmt.MX4),
        wait_comp(),
        dma_store(0x4000, 0x4000, 4 * 32 * 2, slot=0),
        wait_dma(0),
        halt(),
    ])
    with SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG) as sb, NativeBackend(kind="sim", dram_mb=4, cfg=EDGE_LPDDR5X_CFG) as nb:
        sb.write_bf16(0x0000, a)
        sb.write_quant(0x1000, w)
        nb.write_bf16(0x0000, a)
        nb.write_quant(0x1000, w)
        r_sb = sb.execute(prog, dram_used=0x5000)
        r_nb = nb.execute(prog, dram_used=0x5000)
        y_sb = sb.read_bf16(0x4000, (4, 32))
        y_nb = nb.read_bf16(0x4000, (4, 32))
        assert np.array_equal(y_sb, y_nb)
        assert r_sb.cycles == r_nb.cycles and r_sb.insts == r_nb.insts
        assert r_sb.tag == "[sim]" and r_nb.tag == "[sim]"
        ref = bf16_round((bf16_round(a) @ dequantize(w).T).astype(np.float32))
        assert np.allclose(y_nb, ref, atol=1e-5)


def test_composed_neural_net_ops_pure_8_opcode_isa() -> None:
    rng = np.random.default_rng(2026)
    sim = TileSim(dram_mb=8, cfg=EDGE_LPDDR5X_CFG)
    bank = sim.cfg.sram_bank_bytes
    f_all = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
    log2e = float(np.log2(np.e))

    # --- 1. RMSNorm (7 compute instructions) ---
    r, c = 4, 64
    x = rng.standard_normal((r, c)).astype(np.float32)
    w = (rng.standard_normal((c,)) * 0.2 + 1.0).astype(np.float32)
    eps = 1e-5
    sim.sram_write_bf16(0x0000, x)
    sim.sram_write_bf16(0x1000, w)
    sim.sram_write_fp32(0x1400, np.array([1.0 / c], dtype=np.float32))
    sim.sram_write_fp32(0x1404, np.array([eps], dtype=np.float32))
    rms_prog = [
        alu(AluOp.MUL, 0x2000, 0x0000, 0x0000, r, c, Bcast.ELEM, VecFlag.OUT_FP32),
        reduce(ReduceOp.SUM, 0x3000, 0x2000, r, c, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x3000, 0x3000, 0x1400, r, 1, Bcast.SCALAR, f_all),
        alu(AluOp.ADD, 0x3000, 0x3000, 0x1404, r, 1, Bcast.SCALAR, f_all),
        sfu(SfuOp.RSQRT, 0x3100, 0x3000, r, 1, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x2000, 0x0000, 0x3100, r, c, Bcast.ROW, VecFlag.SRC1_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x4000, 0x2000, 0x1000, r, c, Bcast.COL, VecFlag.SRC0_FP32),
        halt(),
    ]
    sim.run(rms_prog)
    y_rms = sim.sram_read_bf16(0x4000, (r, c))
    ref_rms = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w
    assert _cos(y_rms, ref_rms) > 0.9999

    # --- 2. Softmax (7 compute instructions) ---
    logits = rng.standard_normal((r, c)).astype(np.float32) * 2.0
    sim.sram_write_bf16(0x0000, logits)
    sim.sram_write_fp32(0x1400, np.array([log2e], dtype=np.float32))
    sm_prog = [
        reduce(ReduceOp.MAX, 0x3000, 0x0000, r, c, VecFlag.OUT_FP32),
        alu(AluOp.SUB, 0x2000, 0x0000, 0x3000, r, c, Bcast.ROW, VecFlag.SRC1_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x2000, 0x2000, 0x1400, r, c, Bcast.SCALAR, f_all),
        sfu(SfuOp.EXP2, 0x2000, 0x2000, r, c, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        reduce(ReduceOp.SUM, 0x3100, 0x2000, r, c, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        sfu(SfuOp.RECIP, 0x3100, 0x3100, r, 1, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x4000, 0x2000, 0x3100, r, c, Bcast.ROW, VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32),
        halt(),
    ]
    sim.run(sm_prog)
    y_sm = sim.sram_read_bf16(0x4000, (r, c))
    ex = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    ref_sm = ex / np.sum(ex, axis=-1, keepdims=True)
    assert _cos(y_sm, ref_sm) > 0.9999
    assert np.allclose(np.sum(y_sm, axis=-1), 1.0, atol=1e-2)

    # --- 3. SiLU (5 compute instructions) ---
    sim.sram_write_bf16(0x0000, x)
    sim.sram_write_fp32(0x1400, np.array([-log2e], dtype=np.float32))
    sim.sram_write_fp32(0x1404, np.array([1.0], dtype=np.float32))
    silu_prog = [
        alu(AluOp.MUL, 0x2000, 0x0000, 0x1400, r, c, Bcast.SCALAR, VecFlag.SRC1_FP32 | VecFlag.OUT_FP32),
        sfu(SfuOp.EXP2, 0x2000, 0x2000, r, c, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.ADD, 0x2000, 0x2000, 0x1404, r, c, Bcast.SCALAR, f_all),
        sfu(SfuOp.RECIP, 0x2000, 0x2000, r, c, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x4000, 0x0000, 0x2000, r, c, Bcast.ELEM, VecFlag.SRC1_FP32),
        halt(),
    ]
    sim.run(silu_prog)
    y_silu = sim.sram_read_bf16(0x4000, (r, c))
    ref_silu = x / (1.0 + np.exp(-x))
    assert _cos(y_silu, ref_silu) > 0.9999

    # --- 4. RoPE (6 compute instructions, split-half NeoX layout) ---
    heads, d2 = 4, 32
    x0 = rng.standard_normal((heads, d2)).astype(np.float32)
    x1 = rng.standard_normal((heads, d2)).astype(np.float32)
    angles = np.linspace(0.0, 3.14, d2, dtype=np.float32)
    cos_v, sin_v = np.cos(angles), np.sin(angles)
    sim.sram_write_bf16(0x0000, x0)
    sim.sram_write_bf16(0x0400, x1)
    sim.sram_write_bf16(0x0800, cos_v)
    sim.sram_write_bf16(0x0900, sin_v)
    rope_prog = [
        alu(AluOp.MUL, 0x1000, 0x0000, 0x0800, heads, d2, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x1400, 0x0400, 0x0900, heads, d2, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.SUB, 0x2000, 0x1000, 0x1400, heads, d2, Bcast.ELEM, VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32),
        alu(AluOp.MUL, 0x1000, 0x0000, 0x0900, heads, d2, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.MUL, 0x1400, 0x0400, 0x0800, heads, d2, Bcast.COL, VecFlag.OUT_FP32),
        alu(AluOp.ADD, 0x2400, 0x1000, 0x1400, heads, d2, Bcast.ELEM, VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32),
        halt(),
    ]
    sim.run(rope_prog)
    y0, y1 = sim.sram_read_bf16(0x2000, (heads, d2)), sim.sram_read_bf16(0x2400, (heads, d2))
    assert _cos(y0, x0 * cos_v - x1 * sin_v) > 0.9999
    assert _cos(y1, x0 * sin_v + x1 * cos_v) > 0.9999

    # --- 5. Double-Buffered MX4 SwiGLU MLP (0 bank conflicts, overlap > 0, cos > 0.9999) ---
    m, d_in, d_mid = 8, 128, 256
    x_mlp = rng.standard_normal((m, d_in)).astype(np.float32) * 0.5
    w_gate = quantize(rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.1, "mx4")
    w_up = quantize(rng.standard_normal((d_mid, d_in)).astype(np.float32) * 0.1, "mx4")
    w_down = quantize(rng.standard_normal((d_in, d_mid)).astype(np.float32) * 0.1, "mx4")

    # DRAM layout
    d_x, d_const = 0x0000, 0x1000
    d_wg = 0x2000
    d_wu = d_wg + ((w_gate.nbytes + 63) & ~63)
    d_wd = d_wu + ((w_up.nbytes + 63) & ~63)
    d_out = d_wd + ((w_down.nbytes + 63) & ~63)
    sim.dram_write_bf16(d_x, x_mlp)
    sim.dram_write_fp32(d_const, np.array([-log2e, 1.0], dtype=np.float32))
    sim.dram_write_quant(d_wg, w_gate)
    sim.dram_write_quant(d_wu, w_up)
    sim.dram_write_quant(d_wd, w_down)

    # Bank-separated SRAM plan: Bank 0=x+consts, Bank 1=PING weights, Bank 2=PONG weights, Bank 3=acts/out
    s_x, s_neg_l2e, s_one = 0 * bank, 0 * bank + 0x1000, 0 * bank + 0x1004
    s_ping, s_pong = 1 * bank, 2 * bank
    s_gate, s_up, s_tmp, s_hid, s_out = 3 * bank, 3 * bank + 0x2000, 3 * bank + 0x4000, 3 * bank + 0x8000, 3 * bank + 0xA000
    mlp_prog = [
        dma_load(s_x, d_x, m * d_in * 2, slot=0),
        dma_load(s_neg_l2e, d_const, 8, slot=1),
        dma_load(s_ping, d_wg, w_gate.nbytes, slot=2),
        wait_dma(0),
        # Overlap W_up fetch (Bank 2) with gate GEMM (Banks 0, 1, 3)
        dma_load(s_pong, d_wu, w_up.nbytes, slot=1),
        gemm(s_gate, s_x, s_ping, m, d_mid, d_in, fmt=GemmFmt.MX4),
        wait_all(1 << 1),
        # Overlap W_down fetch (Bank 1) with up GEMM + SiLU + elementwise MUL (Banks 0, 2, 3)
        dma_load(s_ping, d_wd, w_down.nbytes, slot=0),
        gemm(s_up, s_x, s_pong, m, d_mid, d_in, fmt=GemmFmt.MX4),
        alu(AluOp.MUL, s_tmp, s_gate, s_neg_l2e, m, d_mid, Bcast.SCALAR, VecFlag.SRC1_FP32 | VecFlag.OUT_FP32),
        sfu(SfuOp.EXP2, s_tmp, s_tmp, m, d_mid, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.ADD, s_tmp, s_tmp, s_one, m, d_mid, Bcast.SCALAR, f_all),
        sfu(SfuOp.RECIP, s_tmp, s_tmp, m, d_mid, VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, s_tmp, s_gate, s_tmp, m, d_mid, Bcast.ELEM, VecFlag.SRC1_FP32 | VecFlag.OUT_FP32),
        alu(AluOp.MUL, s_hid, s_tmp, s_up, m, d_mid, Bcast.ELEM, VecFlag.SRC0_FP32),
        wait_dma(1 << 0),
        gemm(s_out, s_hid, s_ping, m, d_in, d_mid, fmt=GemmFmt.MX4),
        wait_comp(),
        dma_store(s_out, d_out, m * d_in * 2, slot=0),
        wait_dma(0),
        halt(),
    ]
    st_mlp = sim.run(encode_program(mlp_prog))
    assert st_mlp.bank_conflicts == 0
    assert st_mlp.overlap_cycles > 0

    y_mlp = sim.dram_read_bf16(d_out, (m, d_in))
    x_ref = bf16_round(x_mlp)
    g_ref = x_ref @ dequantize(w_gate).T
    u_ref = x_ref @ dequantize(w_up).T
    ref_mlp = ((g_ref / (1.0 + np.exp(-g_ref))) * u_ref) @ dequantize(w_down).T
    assert _cos(y_mlp, ref_mlp) > 0.9999


def test_public_api_exports() -> None:
    assert velta.__version__ == "0.2.0"
    assert velta.ISA_VERSION == "v0.2"
    for name in ("isa", "quant", "sim", "weights", "runtime", "native"):
        assert hasattr(velta, name)


def test_adversarial_review_regressions() -> None:
    # P1 #1: pyproject.toml version and restored [project.scripts] CLI entrypoint in M6.2
    pp = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.2.0"' in pp and "[project.scripts]" in pp and 'velta = "velta.__main__:main"' in pp

    # P1 #2 & P3 #9: zero-block pack/unpack and 0D rejection across all formats
    for fmt in FORMATS:
        empty = np.zeros((0, 32), dtype=np.float32)
        qt = quantize(empty, fmt)
        raw = pack_blocks(qt)
        assert raw == b""
        assert unpack_blocks(raw, fmt, (0, 32)).shape == (0, 32)
        _expect_exc(ValueError, lambda f=fmt: quantize(np.array(1.0, dtype=np.float32), f))

    # P2 #5: reserved non-zero header bits rejected in encode() and decode()
    bad_hdrs = [
        Inst(Op.DMA, flags=1, subop=DmaOp.LOAD_1D),
        Inst(Op.LOOP, flags=1, dst=0, dim0=1),
        Inst(Op.HALT, flags=1),
        Inst(Op.ALU, flags=8, subop=AluOp.ADD),
        Inst(Op.SFU, flags=VecFlag.SRC1_FP32, subop=SfuOp.EXP2),
        Inst(Op.REDUCE, flags=VecFlag.SRC1_FP32, subop=ReduceOp.SUM),
        Inst(Op.WAIT, flags=WaitFlag.WAIT_DMA, subop=1),
        Inst(Op.LOOP, subop=1, dst=0, dim0=1),
        Inst(Op.HALT, subop=1),
        Inst(Op.GEMM, slot=1),
        Inst(Op.ALU, slot=1),
        Inst(Op.HALT, slot=1),
    ]
    for bi in bad_hdrs:
        _expect_exc(ValueError, bi.encode)
    # Raw binary decode with reserved bits set (HALT with flags=1, GEMM with slot=1)
    _expect_exc(ValueError, lambda: Inst.decode(bytes((Op.HALT | (1 << 4), 0)) + b"\x00" * 14))
    _expect_exc(ValueError, lambda: Inst.decode(bytes((Op.GEMM, 1 << 4)) + b"\x00" * 14))

    sim = TileSim(dram_mb=4, cfg=KINTEX7_480T_CFG)

    # P1 #3: LOOP rejects forward jumps (ValueError) while OOB target_pc raises IndexError
    _expect_exc(ValueError, lambda: sim.run([loop(1, 2), halt()]))
    _expect_exc(IndexError, lambda: sim.run([loop(5, 2), halt()]))

    # P1 #4: FP32 overflow in ALU/GEMM/REDUCE emits zero warnings under -W error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = np.full((2, 32), 1e38, dtype=np.float32)
        sim.sram_write_fp32(0x0000, huge)
        sim.sram_write_bf16(0x0400, np.full((2, 32), 1e30, dtype=np.float32))
        sim.sram_write_bf16(0x0800, np.full((2, 32), 1e30, dtype=np.float32))
        f_all = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
        sim.run([
            alu(AluOp.MUL, 0x1000, 0x0000, 0x0000, 2, 32, flags=f_all),
            reduce(ReduceOp.SUM, 0x2000, 0x0000, 2, 32, flags=VecFlag.SRC0_FP32 | VecFlag.OUT_FP32),
            gemm(0x3000, 0x0400, 0x0800, 2, 2, 32, fmt=GemmFmt.BF16, flags=GemmFlag.OUT_FP32),
            halt(),
        ])
        assert np.all(np.isposinf(sim.sram_read_fp32(0x1000, (2, 32))))
        assert np.all(np.isposinf(sim.sram_read_fp32(0x2000, (2,))))
        assert np.all(np.isposinf(sim.sram_read_fp32(0x3000, (2, 2))))

    # P2 #6: _exec_wait validates unencoded Inst flags and slot
    _expect_exc(ValueError, lambda: sim.run([Inst(Op.WAIT, flags=0), halt()]))
    _expect_exc(ValueError, lambda: sim.run([Inst(Op.WAIT, flags=4), halt()]))
    _expect_exc(ValueError, lambda: sim.run([Inst(Op.WAIT, flags=1, slot=16), halt()]))

    # P2 #7 & P3 #10: zero-byte DMA checks DRAM/SRAM bounds and charges 0 DMA cycles; GATHER accounts index SRAM bytes
    _expect_exc(IndexError, lambda: sim.run([dma_load(0, len(sim.dram) + 1, 0), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_load_2d(0, len(sim.dram) + 1, 0, 16, 16), halt()]))
    _expect_exc(IndexError, lambda: sim.run([dma_gather(0, len(sim.dram) + 1, 0, 16, 0), halt()]))
    st_z = sim.run([dma_load(0, 0, 0), dma_load_2d(0, 0, 0, 16, 16), dma_gather(0, 0, 0, 16, 0), halt()])
    assert st_z.dma_busy_cycles == 0 and st_z.total_dram_bytes == 0

    sim.sram[0:16] = np.array([0, 1, 2, 3], dtype="<u4").tobytes()
    st_g = sim.run([dma_gather(0x100, 0x0, 4, 16, 0x0), halt()])
    expected_pj = 64 * sim.cfg.dram_pj_per_byte + (64 + 16) * sim.cfg.sram_pj_per_byte
    assert abs(st_g.energy_pj - expected_pj) < 1e-6

    # P2 #8: co-sim bundle output bounds checks & explicit ValueError (enforced even under python3 -O)
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "b"
        prog = [dma_load(0, 0, 16), wait_dma(0), dma_store(0, 16, 16), wait_dma(0), halt()]
        _expect_exc(
            IndexError,
            lambda: export_cosim_bundle(bdir, sim=sim, program=prog, dram_used=32, outputs=[{"name": "bad", "dram_addr": 24, "size": 16}]),
        )
        export_cosim_bundle(bdir, sim=sim, program=prog, dram_used=32, outputs=[{"name": "ok", "dram_addr": 16, "size": 16}])
        verify_cosim_bundle(bdir)
        # Tamper dram_golden.bin -> must raise ValueError even under -O
        gpath = bdir / "dram_golden.bin"
        orig_g = gpath.read_bytes()
        gpath.write_bytes(bytes([orig_g[0] ^ 0xFF]) + orig_g[1:])
        _expect_exc(ValueError, lambda: verify_cosim_bundle(bdir))
        gpath.write_bytes(orig_g)
        # Tamper isa_version -> must raise ValueError even under -O
        mpath = bdir / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        m["isa_version"] = "v0.1"
        mpath.write_text(json.dumps(m), encoding="utf-8")
        _expect_exc(ValueError, lambda: verify_cosim_bundle(bdir))


TESTS = [
    test_public_api_exports,
    test_isa_roundtrip_and_bit_layout,
    test_isa_strict_validation,
    test_quant_mx4_mx8_bf16_and_edge_cases,
    test_sim_all_dma_gemm_alu_sfu_reduce_control,
    test_sim_bank_conflicts_oob_and_cosim_bundle,
    test_runtime_sim_and_native_backend_parity,
    test_composed_neural_net_ops_pure_8_opcode_isa,
    test_adversarial_review_regressions,
]
