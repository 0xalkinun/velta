"""Core ISA, quantizer, simulator, FlashAttention, FP32 DeltaNet, and calibration tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import tempfile
import numpy as np

import velta
from bench.roofline import DEVICES, MODELS, eval_decode, eval_tile_sram_budget
from tests import ROOT
from tests.helpers import compile_dit_adaln_mlp_block, compile_tiled_gemm
from velta.models import CompiledTransformer
from velta.schedule import (
    SRAMPlan,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
    flash_attn_tile_size,
)
from velta.weights import GGUFStore, SafetensorsStore, resolve_model_path
from velta.isa import (
    FmtCode,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_TRANSPOSE_B,
    Op,
    PoolOp,
    VEC_DST_FP32,
    VEC_FP32,
    VEC_SRC0_FP32,
    VEC_SRC1_FP32,
    VecOp,
    decode_program,
    encode_program,
    wait_comp,
    wait_dma,
)
from velta.quant import (
    BITS_PER_ELEM,
    BLOCK_NBYTES,
    FP4_E2M1_LUT,
    GROUP_SIZE,
    bf16_bits_to_fp32,
    bf16_round,
    dequantize,
    fp32_to_bf16_bits,
    matmul_golden,
    pack_blocks,
    quantize,
    unpack_blocks,
)
import velta.runtime as velta_runtime
from velta.runtime import (
    DRAM_ADDR_LIMIT,
    FPGAMmioBackend,
    IMEM_MAX_INSTS,
    PROG_LEN_MAX,
    SimBackend,
    VerilatorAXIBackend,
)
from velta.sim import (
    EDGE_LPDDR5X_CFG,
    FPGA_DDR4_CFG,
    RTL_EXACT_CFG,
    TileConfig,
    TileSim,
    export_cosim_bundle,
    verify_cosim_bundle,
)


def test_package_metadata() -> None:
    assert velta.__version__ == "0.1.0"
    for sym in velta.__all__:
        assert hasattr(velta, sym), f"Missing exported symbol velta.{sym}"


def test_isa_spec_present() -> None:
    isa = (ROOT / "docs" / "isa.md").read_text(encoding="utf-8")
    required_ops = [
        "DMA_LOAD",
        "DMA_LOAD_2D",
        "DMA_GATHER",
        "DMA_STORE",
        "MATMUL_MX4",
        "MATMUL_MX8",
        "MATMUL_BF16",
        "VEC_ELEMWISE",
        "VEC_REDUCE",
        "ROPE",
        "CONV_STEP",
        "SSM_STEP",
        "RESIZE_POOL",
        "WAIT_DMA",
        "WAIT_COMP",
        "LOOP",
        "HALT",
    ]
    for op in required_ops:
        assert f"`{op}`" in isa, f"Missing {op} in docs/isa.md"


def test_bf16_round_to_nearest_even() -> None:
    # Exact tie-to-even check on BF16 boundary: 1.0 + 2^-8 rounds to even (1.0),
    # while (1.0 + 2^-7) + 2^-8 rounds up to even (1.0 + 2^-6).
    x = np.array([1.0 + 2**-8, (1.0 + 2**-7) + 2**-8, -3.5, 0.0], dtype=np.float32)
    got = bf16_round(x)
    expected = np.array([1.0, 1.0 + 2**-6, -3.5, 0.0], dtype=np.float32)
    assert np.array_equal(got, expected), f"{got} != {expected}"
    assert np.array_equal(bf16_bits_to_fp32(fp32_to_bf16_bits(expected)), expected)


def test_quant_pack_sizes_and_zeros() -> None:
    zeros = np.zeros((4, 64), dtype=np.float32)
    for fmt, expected_bpw in BITS_PER_ELEM.items():
        q = quantize(zeros, fmt)
        assert abs(q.bits_per_elem - expected_bpw) < 1e-6, (fmt, q.bits_per_elem)
        dq = dequantize(q)
        assert dq.shape == zeros.shape
        assert np.all(dq == 0.0), f"Zero block failed for {fmt}"


def test_mx4_exact_grid_roundtrip() -> None:
    # A block made strictly of exact E2M1 grid values scaled by 2^-3 must round-trip bit-exact.
    vals = np.tile(FP4_E2M1_LUT, 2).astype(np.float32) * (2.0 ** -3)
    q = quantize(vals, "mx4")
    dq = dequantize(q)
    assert np.array_equal(dq, vals), f"MX4 grid mismatch: max diff {np.max(np.abs(dq - vals))}"


def test_quant_accuracy_and_matmul_golden() -> None:
    rng = np.random.default_rng(42)
    w = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
    a = (rng.standard_normal((4, 128)) * 0.5).astype(np.float32)
    ref = a @ w.T

    cos_thresholds = {"mx4": 0.985, "int4": 0.990, "mx8": 0.9999, "int8": 0.9999, "bf16": 0.99999}
    for fmt, min_cos in cos_thresholds.items():
        w_q = quantize(w, fmt, group_size=GROUP_SIZE)
        out = matmul_golden(a, w_q, out_bf16=True)
        assert out.shape == (4, 64)
        cos = float(np.dot(out.ravel(), ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref)))
        assert cos >= min_cos, f"{fmt} cosine {cos:.6f} < {min_cos}"

    # Verify value idempotence: re-quantizing dequantized values is bit-exact.
    for fmt in ("mx4", "int4", "mx8", "int8", "bf16"):
        q1 = quantize(w, fmt)
        dq1 = dequantize(q1)
        dq2 = dequantize(quantize(dq1, fmt))
        assert np.array_equal(dq1, dq2), f"Non-idempotent values for {fmt}: max diff {np.max(np.abs(dq1 - dq2))}"


def test_roofline_analytical_invariants() -> None:
    sram = eval_tile_sram_budget()
    assert sram["total_kb"] < 512.0, f"Working set too large for 1MB FPGA BRAM: {sram}"
    for dev in DEVICES:
        if dev.tag != "[analytical]":
            continue
        for model in MODELS:
            r = eval_decode(dev, model, fmt="mx4", ctx_len=2048)
            assert r["tok_s"] > 0 and r["mem_bound"] == 1.0, (dev.name, model.name, r)


def test_quant_sweep_torch_parity() -> None:
    try:
        from bench.quant_sweep import verify_torch_matches_golden
    except ImportError:
        return
    verify_torch_matches_golden()


def test_isa_binary_roundtrip() -> None:
    prog = [
        Inst(op=Op.DMA_LOAD, slot=1, fmt=FmtCode.MX4, sram_addr=0x1000, dram_addr=0x12_3456_7890, size=17 * 1024),
        wait_dma(0x2),
        Inst(op=Op.MATMUL_MX4, flags=0x4, dst=0x20000, src0=0x0, src1=0x1000, dim0=4, dim1=128, dim2=256),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=0x30000, src0=0x20000, dim0=4, dim1=128),
        wait_comp(),
        Inst(op=Op.LOOP, dst=0, dim0=8),
        Inst(op=Op.HALT),
    ]
    blob = encode_program(prog)
    assert len(blob) == len(prog) * 16
    assert decode_program(blob) == prog


def test_quant_block_pack_roundtrip() -> None:
    rng = np.random.default_rng(123)
    w = (rng.standard_normal((16, 128)) * 0.1).astype(np.float32)
    for fmt in ("mx4", "int4", "mx8", "int8", "bf16"):
        q = quantize(w, fmt)
        raw = pack_blocks(q)
        if fmt != "bf16":
            assert len(raw) == (w.size // GROUP_SIZE) * BLOCK_NBYTES[fmt]
        q2 = unpack_blocks(raw, fmt, w.shape)
        assert np.array_equal(dequantize(q), dequantize(q2)), f"pack/unpack mismatch for {fmt}"


def test_safetensors_and_gguf_loaders() -> None:
    rng = np.random.default_rng(9)
    w_f32 = (rng.standard_normal((8, 64)) * 0.1).astype(np.float32)
    w_bf16_bits = fp32_to_bf16_bits(w_f32)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 1. Synthetic safetensors with BF16 + F32
        payload = w_bf16_bits.tobytes() + w_f32.tobytes()
        hdr = json.dumps({
            "w_bf16": {"dtype": "BF16", "shape": [8, 64], "data_offsets": [0, w_bf16_bits.nbytes]},
            "w_f32": {"dtype": "F32", "shape": [8, 64], "data_offsets": [w_bf16_bits.nbytes, len(payload)]},
        }).encode("utf-8")
        st_file = td_path / "model.safetensors"
        st_file.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

        st = SafetensorsStore.open(st_file)
        assert np.array_equal(st.load("w_bf16"), bf16_round(w_f32))
        assert np.array_equal(st.load("w_f32"), w_f32)

        # 2. Synthetic GGUF v3 with Q8_0 + Q4_0 tensors
        q8 = quantize(w_f32, "int8")
        q8_raw = pack_blocks(q8)  # 34B/block, identical to GGUF Q8_0
        # Build GGUF Q4_0 block manually: 2B f16 scale + 16B nibbles (offset +8, lo=0..15, hi=16..31)
        blk = w_f32.reshape(-1, 32)
        sc = (np.max(np.abs(blk), axis=1, keepdims=True) / 7.0).astype(np.float16)
        q4_i = np.clip(np.rint(blk / sc.astype(np.float32)), -8, 7).astype(np.int8)
        u4 = (q4_i + 8).astype(np.uint8)
        q4_qs = (u4[:, :16] | (u4[:, 16:] << np.uint8(4))).astype(np.uint8)
        q4_raw = np.concatenate([sc.view(np.uint8), q4_qs], axis=1).tobytes()

        gguf_path = td_path / "tiny.gguf"
        with gguf_path.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, 2, 1))  # v3, 2 tensors, 1 kv
            k = b"general.alignment"
            f.write(struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, 32))
            for name, gtype, off in [(b"w_q8", 8, 0), (b"w_q4", 2, len(q8_raw))]:
                f.write(struct.pack("<Q", len(name)) + name)
                f.write(struct.pack("<IQQ", 2, 64, 8))  # inner-most first
                f.write(struct.pack("<IQ", gtype, off))
            pad = (32 - (f.tell() % 32)) % 32
            f.write(b"\x00" * pad)
            f.write(q8_raw + q4_raw)

        gg = GGUFStore.open(gguf_path)
        assert gg.metadata["general.alignment"] == 32
        assert np.array_equal(gg.load("w_q8"), dequantize(q8))
        w_q4_got = gg.load("w_q4")
        cos = float(np.dot(w_q4_got.ravel(), w_f32.ravel()) / (np.linalg.norm(w_q4_got) * np.linalg.norm(w_f32)))
        assert cos > 0.99, f"GGUF Q4_0 cosine too low: {cos}"


def test_sim_dma_state_pool_and_loop() -> None:
    sim = TileSim(dram_mb=4, sram_kb=256)
    rng = np.random.default_rng(11)

    # 1. DMA_LOAD_2D: extract 4x8 bytes from stride-16 DRAM matrix
    mat = np.arange(64, dtype=np.uint8).reshape(4, 16)
    sim.dram_write(0, mat.tobytes())
    # 2. DMA_GATHER: gather rows [3, 1, 0] of 16 bytes each
    sim.sram[0x1000 : 0x100C] = np.array([3, 1, 0], dtype="<u4").tobytes()
    # 3. CONV_STEP: C=8, K=3 causal depthwise conv (2 steps via LOOP)
    x_conv = bf16_round(rng.standard_normal((8,)).astype(np.float32))
    w_conv = bf16_round(rng.standard_normal((8, 3)).astype(np.float32))
    sim.sram_write_bf16(0x2000, x_conv)
    sim.sram_write_bf16(0x2100, w_conv)
    sim.sram_write_bf16(0x2100 + 8 * 3 * 2, np.zeros((8, 2), dtype=np.float32))
    # 4. SSM_STEP: D=8 gated recurrence (2 steps)
    ssm_p = bf16_round(rng.standard_normal((4, 8)).astype(np.float32) * 0.5)
    sim.sram_write_bf16(0x3000, ssm_p)
    sim.sram_write_fp32(0x3100, np.zeros((8,), dtype=np.float32))
    # 5. RESIZE_POOL: 4x4 maxpool k=2
    img = bf16_round(rng.standard_normal((4, 4)).astype(np.float32))
    sim.sram_write_bf16(0x4000, img)

    prog = [
        Inst(op=Op.DMA_LOAD_2D, slot=0, sram_addr=0x0, dram_addr=0, size=(4 << 12) | 8, stride=16),
        Inst(op=Op.DMA_GATHER, slot=1, sram_addr=0x400, dram_addr=0, size=(3 << 12) | 16, stride=0x1000),
        wait_dma(0x3),
        # PC=3: 2-iteration loop running CONV_STEP + SSM_STEP
        Inst(op=Op.CONV_STEP, dst=0x2200, src0=0x2000, src1=0x2100, dim0=8, dim1=3),
        Inst(op=Op.SSM_STEP, dst=0x3200, src0=0x3000, src1=0x3100, dim0=8),
        Inst(op=Op.LOOP, dst=3, dim0=2),
        Inst(op=Op.RESIZE_POOL, subop=PoolOp.MAXPOOL, dst=0x4100, src0=0x4000, dim0=4, dim1=4, dim2=2),
        wait_comp(),
        Inst(op=Op.DMA_STORE, slot=0, sram_addr=0x4100, dram_addr=0x1000, size=2 * 2 * 2),
        wait_dma(0x1),
        Inst(op=Op.HALT),
    ]
    stats = sim.run(encode_program(prog))
    assert stats.insts_executed > len(prog)

    # Verify 2D load and gather
    assert bytes(sim.sram[0:32]) == mat[:, :8].tobytes()
    assert bytes(sim.sram[0x400 : 0x430]) == mat[[3, 1, 0]].tobytes()

    # Verify 2-step causal conv bit-exact
    st = np.zeros((8, 2), dtype=np.float32)
    for _ in range(2):
        win = np.concatenate([st, x_conv[:, None]], axis=1)
        y_conv_ref = bf16_round(np.sum(win * w_conv, axis=1))
        st = bf16_round(win[:, 1:])
    assert np.array_equal(sim.sram_read_bf16(0x2200, (8,)), y_conv_ref)

    # Verify 2-step SSM bit-exact
    h = np.zeros((8,), dtype=np.float32)
    for _ in range(2):
        h = ssm_p[1] * h + ssm_p[2] * ssm_p[0]
        y_ssm_ref = bf16_round(ssm_p[3] * h)
    assert np.array_equal(sim.sram_read_bf16(0x3200, (8,)), y_ssm_ref)

    # Verify MAXPOOL + DMA_STORE bit-exact
    pool_ref = bf16_round(img.reshape(2, 2, 2, 2).max(axis=(1, 3)))
    assert np.array_equal(sim.dram_read_bf16(0x1000, (2, 2)), pool_ref)

    # Strict DMA OOB bounds checks when sanitizer is None (must raise and never grow dram/sram)
    def _assert_dma_oob(bad_inst: Inst, label: str, setup_fn=None) -> None:
        s = TileSim(dram_mb=1, sram_kb=64)
        dram_len0, sram_len0 = len(s.dram), len(s.sram)
        if setup_fn is not None:
            setup_fn(s)
        try:
            s.run([bad_inst, Inst(op=Op.HALT)])
        except IndexError:
            pass
        else:
            raise AssertionError(f"Expected IndexError for {label}")
        assert len(s.dram) == dram_len0, f"{label} grew DRAM: {len(s.dram)} != {dram_len0}"
        assert len(s.sram) == sram_len0, f"{label} grew SRAM: {len(s.sram)} != {sram_len0}"

    d_lim = 1024 * 1024
    s_lim = 64 * 1024
    _assert_dma_oob(Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=d_lim - 8, size=16), "DMA_LOAD DRAM OOB")
    _assert_dma_oob(Inst(op=Op.DMA_LOAD, slot=0, sram_addr=s_lim - 8, dram_addr=0, size=16), "DMA_LOAD SRAM OOB")
    _assert_dma_oob(Inst(op=Op.DMA_STORE, slot=0, sram_addr=0, dram_addr=d_lim - 8, size=16), "DMA_STORE DRAM OOB")
    _assert_dma_oob(Inst(op=Op.DMA_STORE, slot=0, sram_addr=s_lim - 8, dram_addr=0, size=16), "DMA_STORE SRAM OOB")
    _assert_dma_oob(
        Inst(op=Op.DMA_LOAD_2D, slot=0, sram_addr=0, dram_addr=d_lim - 16, size=(4 << 12) | 8, stride=16),
        "DMA_LOAD_2D DRAM OOB",
    )
    _assert_dma_oob(
        Inst(op=Op.DMA_LOAD_2D, slot=0, sram_addr=s_lim - 16, dram_addr=0, size=(4 << 12) | 8, stride=16),
        "DMA_LOAD_2D SRAM OOB",
    )
    _assert_dma_oob(
        Inst(op=Op.DMA_GATHER, slot=0, sram_addr=0, dram_addr=0, size=(4 << 12) | 16, stride=s_lim - 8),
        "DMA_GATHER idx SRAM OOB",
    )
    _assert_dma_oob(
        Inst(op=Op.DMA_GATHER, slot=0, sram_addr=0, dram_addr=0, size=(2 << 12) | 16, stride=0x100),
        "DMA_GATHER DRAM row OOB",
        setup_fn=lambda s: s.sram.__setitem__(
            slice(0x100, 0x108), np.array([0, d_lim // 16], dtype="<u4").tobytes()
        ),
    )
    _assert_dma_oob(
        Inst(op=Op.DMA_GATHER, slot=0, sram_addr=s_lim - 16, dram_addr=0, size=(2 << 12) | 16, stride=0x100),
        "DMA_GATHER dst SRAM OOB",
        setup_fn=lambda s: s.sram.__setitem__(
            slice(0x100, 0x108), np.array([0, 1], dtype="<u4").tobytes()
        ),
    )

    # DynamicSanitizer must capture huge OOB SRAM addresses without MemoryError in bitmask math
    from velta.sanitizer import DynamicSanitizer
    for huge_addr in (0xFFFF_FFF0, 1 << 60):
        s_san = TileSim(dram_mb=1, sram_kb=64)
        dyn = DynamicSanitizer(s_san.cfg)
        s_san.run(
            [
                Inst(op=Op.DMA_LOAD, slot=0, sram_addr=huge_addr, dram_addr=0, size=16),
                Inst(op=Op.HALT),
            ],
            sanitizer=dyn,
        )
        assert dyn.oob_count >= 1
        assert any(f.kind == "sram_oob" for f in dyn.findings), f"Missing sram_oob for addr={huge_addr:#x}"


def test_cosim_bundle_export_and_verify() -> None:
    """Verify deterministic binary co-sim bundle contract for external Verilator testbenches."""
    rng = np.random.default_rng(101)
    a = bf16_round((rng.standard_normal((32, 256)) * 0.3).astype(np.float32))
    w_q = quantize((rng.standard_normal((128, 256)) * 0.05).astype(np.float32), "mx4")

    sim = TileSim(dram_mb=4, cfg=FPGA_DDR4_CFG)
    prog, y_dram, dram_used = compile_tiled_gemm(sim=sim, a=a, w_q=w_q, m_tile=32, n_tile=128, k_tile=256)
    with tempfile.TemporaryDirectory() as td:
        stats = export_cosim_bundle(
            td,
            sim=sim,
            program=prog,
            dram_used=dram_used,
            outputs=[{"name": "y", "dram_addr": y_dram, "size": 32 * 128 * 2, "shape": [32, 128], "dtype": "bf16"}],
            name="prefill_mx4_32x128x256",
        )
        manifest = verify_cosim_bundle(td)
        assert manifest["isa_version"] == "v0.1-frozen"
        assert manifest["sim_stats"]["total_cycles"] == stats.total_cycles
        assert manifest["sim_stats"]["bank_conflicts"] == 0


def test_vla_robotics_pipeline_determinism() -> None:
    """Chained Vision (Qwen3.5 ViT MX8) -> Hybrid Core -> 7-DoF Action Head hits 0-jitter & 0 bank conflicts."""
    if resolve_model_path("Qwen/Qwen3.5-2B", missing_ok=True) is None:
        return
    from bench.vla_pipeline import run_vla_benchmark

    res = run_vla_benchmark(n_layers=2, frames=2)
    assert res["jitter_cyc"] == 0 and res["bank_conflicts"] == 0
    assert res["bw_pct"] > 90.0 and res["p99_ms"] < 2.0


def test_runtime_and_cli_bounds_checks() -> None:
    """Verify strict bounds, capacity, and CLI validation across all runtime backends."""
    from velta.__main__ import _resolve_verilator_bin, build_parser

    def _expect(exc_type: type[BaseException], fn) -> None:
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"Expected {exc_type.__name__}")

    halt_prog = encode_program([Inst(op=Op.HALT)])

    # 1. SimBackend bounds & capacity checks
    _expect(ValueError, lambda: SimBackend(dram_mb=0))
    _expect(ValueError, lambda: SimBackend(dram_mb=-4))
    sb = SimBackend(dram_mb=1, cfg=FPGA_DDR4_CFG)
    lim = 1024 * 1024
    _expect(ValueError, lambda: sb.write_dram(-1, b"x"))
    _expect(MemoryError, lambda: sb.write_dram(lim, b"x"))
    _expect(ValueError, lambda: sb.read_dram(-1, 4))
    _expect(ValueError, lambda: sb.read_dram(0, -1))
    _expect(MemoryError, lambda: sb.read_dram(lim - 2, 4))
    _expect(ValueError, lambda: sb.execute(b"", 64))
    _expect(ValueError, lambda: sb.execute(b"\x00" * 15, 64))
    _expect(ValueError, lambda: sb.execute(halt_prog, -1))
    _expect(MemoryError, lambda: sb.execute(halt_prog, lim + 1))

    # 2. VerilatorAXIBackend bounds & capacity checks
    _expect(ValueError, lambda: VerilatorAXIBackend(dram_mb=0))
    _expect(ValueError, lambda: VerilatorAXIBackend(dram_mb=-1))
    import os as _os
    _old_vbin = _os.environ.pop("VELTA_VERILATOR_BIN", None)
    try:
        _expect(FileNotFoundError, lambda: VerilatorAXIBackend(dram_mb=1))
    finally:
        if _old_vbin is not None:
            _os.environ["VELTA_VERILATOR_BIN"] = _old_vbin
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        _expect(FileNotFoundError, lambda: VerilatorAXIBackend(tdp / "missing_bin", dram_mb=1))
        _expect(FileNotFoundError, lambda: VerilatorAXIBackend(tdp, dram_mb=1))
        fake_bin = tdp / "fake_axi_bin"
        fake_bin.write_bytes(b"")
        fake_bin.chmod(0o755)
        vb = VerilatorAXIBackend(fake_bin, dram_mb=1, cfg=FPGA_DDR4_CFG)
        _expect(ValueError, lambda: vb.write_dram(-4, b"abcd"))
        _expect(MemoryError, lambda: vb.write_dram(lim, b"x"))
        _expect(ValueError, lambda: vb.read_dram(-1, 4))
        _expect(ValueError, lambda: vb.read_dram(0, -4))
        _expect(MemoryError, lambda: vb.read_dram(lim, 1))
        _expect(ValueError, lambda: vb.execute(b"", 64))
        _expect(ValueError, lambda: vb.execute(b"\x00" * 12, 64))
        _expect(ValueError, lambda: vb.execute(halt_prog, -64))
        _expect(MemoryError, lambda: vb.execute(halt_prog, lim + 1))

        # 3. FPGAMmioBackend bounds, BAR alignment, and capacity checks
        ctrl_f = tdp / "ctrl.bin"
        dram_f = tdp / "dram.bin"
        ctrl_f.write_bytes(b"\x00" * 4096)
        dram_f.write_bytes(b"\x00" * 65536)
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=0, dram_size=65536))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=0x40, dram_size=65536))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=0))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, dram_offset=-1))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, dram_offset=64))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=0.0))
        fb = FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536)
        try:
            _expect(ValueError, lambda: fb.write_dram(-1, b"x"))
            _expect(MemoryError, lambda: fb.write_dram(65536, b"x"))
            _expect(ValueError, lambda: fb.read_dram(-1, 4))
            _expect(ValueError, lambda: fb.read_dram(0, -1))
            _expect(MemoryError, lambda: fb.read_dram(65535, 2))
            _expect(ValueError, lambda: fb.load_program(b""))
            _expect(ValueError, lambda: fb.load_program(b"\x00" * 15))
            _expect(ValueError, lambda: fb.load_program(b"\x00" * ((IMEM_MAX_INSTS + 1) * 16)))
            _expect(ValueError, lambda: fb.execute(b"", 64))
            _expect(ValueError, lambda: fb.execute(b"\x00" * 10, 64))
            _expect(ValueError, lambda: fb.execute(halt_prog, -1))
            _expect(MemoryError, lambda: fb.execute(halt_prog, 65537))
            _expect(MemoryError, lambda: fb.execute(halt_prog, 65536))

            # Verify PROG_LEN_MAX (24-bit) and DRAM_ADDR_LIMIT (40-bit) enforcement on execute()
            assert PROG_LEN_MAX == 0xFFFFFF and DRAM_ADDR_LIMIT == (1 << 40)
            orig_max = velta_runtime.PROG_LEN_MAX
            orig_lim = velta_runtime.DRAM_ADDR_LIMIT
            try:
                velta_runtime.PROG_LEN_MAX = 1
                two_inst = encode_program([Inst(op=Op.HALT), Inst(op=Op.HALT)])
                _expect(ValueError, lambda: sb.execute(two_inst, 64))
                _expect(ValueError, lambda: vb.execute(two_inst, 64))
                _expect(ValueError, lambda: fb.execute(two_inst, 64))
                velta_runtime.PROG_LEN_MAX = orig_max
                velta_runtime.DRAM_ADDR_LIMIT = 64
                _expect(ValueError, lambda: vb.execute(halt_prog, 64))
                _expect(ValueError, lambda: fb.execute(halt_prog, 64))
            finally:
                velta_runtime.PROG_LEN_MAX = orig_max
                velta_runtime.DRAM_ADDR_LIMIT = orig_lim
        finally:
            fb.close()

    # 4. CLI build_parser() --dram-mb, --version, precedence, and no env leak in --help
    import contextlib, io
    _old_vbin2 = _os.environ.get("VELTA_VERILATOR_BIN")
    _os.environ["VELTA_VERILATOR_BIN"] = "/tmp/secret_env_vbin"
    try:
        ap = build_parser()
        assert ap.prog == "velta"
        assert ap.parse_args(["run", "--model", "foo"]).dram_mb is None
        assert ap.parse_args(["run", "--model", "foo", "--dram-mb", "512"]).dram_mb == 512
        assert _resolve_verilator_bin(ap.parse_args(["run", "--model", "foo"])) == "/tmp/secret_env_vbin"
        assert _resolve_verilator_bin(ap.parse_args(["run", "--model", "foo", "--axi-bin", "/tmp/axi"])) == "/tmp/axi"
        assert _resolve_verilator_bin(
            ap.parse_args(["run", "--model", "foo", "--axi-bin", "/tmp/axi", "--verilator-bin", "/tmp/cli"])
        ) == "/tmp/cli"
        assert _resolve_verilator_bin(ap.parse_args(["verify", "--target", "cnn"])) == "/tmp/secret_env_vbin"
        assert _resolve_verilator_bin(ap.parse_args(["verify", "--target", "cnn", "--verilator-bin", "/tmp/cli"])) == "/tmp/cli"
        for sub_cmd in ("run", "verify"):
            hbuf = io.StringIO()
            with contextlib.redirect_stdout(hbuf):
                _expect(SystemExit, lambda c=sub_cmd: ap.parse_args([c, "--help"]))
            assert "/tmp/secret_env_vbin" not in hbuf.getvalue(), f"{sub_cmd} --help leaked VELTA_VERILATOR_BIN"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _expect(SystemExit, lambda: ap.parse_args(["--version"]))
        assert f"velta {velta.__version__}" in buf.getvalue()
        with contextlib.redirect_stderr(io.StringIO()):
            _expect(SystemExit, lambda: ap.parse_args(["run", "--model", "foo", "--dram-mb", "0"]))
            _expect(SystemExit, lambda: ap.parse_args(["run", "--model", "foo", "--dram-mb", "-1"]))
    finally:
        if _old_vbin2 is None:
            _os.environ.pop("VELTA_VERILATOR_BIN", None)
        else:
            _os.environ["VELTA_VERILATOR_BIN"] = _old_vbin2


def test_tiled_flash_attention_4k_ctx_1mb_sram() -> None:
    """Verify bank-separated ping-pong tiled FlashAttention at 4K max_ctx in 1 MB SRAM.

    Covers:
      1. Direct FlashAttention vs exact FP32 reference at seq_len=512 (hd=128) & seq_len=1024 (hd=256)
         on 1 MB FPGA_DDR4_CFG (max_ctx=4096, n_h=8, n_kv=2), plus 0-ULP VerilatorAXIBackend parity.
      2. Real-weight CompiledTransformer (SmolLM-135M) & CompiledHybridModel (Qwen3.5-2B) at
         max_ctx=4096, pos=512 (seq_len=513 partial tail tile) on 1 MB FPGA_DDR4_CFG.
    """
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    def _ref_gqa_fp32(q: np.ndarray, k_cache: np.ndarray, v_cache: np.ndarray, seq_len: int) -> np.ndarray:
        n_h, hd = q.shape
        n_kv = k_cache.shape[0]
        group = n_h // n_kv
        scale = 1.0 / math.sqrt(hd)
        out = np.zeros((n_h, hd), dtype=np.float32)
        for kvh in range(n_kv):
            k_h = k_cache[kvh, :seq_len, :].astype(np.float32)
            v_h = v_cache[kvh, :seq_len, :].astype(np.float32)
            for g in range(group):
                h = kvh * group + g
                scores = (q[h].astype(np.float32) @ k_h.T) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                out[h] = probs @ v_h
        return out

    def _run_direct_flash(seq_len: int, hd: int, *, seed: int, check_rtl: bool = False) -> None:
        rng = np.random.default_rng(seed)
        max_ctx, n_h, n_kv = 4096, 8, 2
        group = n_h // n_kv
        pos = seq_len - 1

        # Build realistic Q/K/V with varying per-head scales and sharp peaks across early/mid/late tiles
        scales_q = np.linspace(0.5, 2.0, n_h, dtype=np.float32)[:, None]
        q = bf16_round((rng.standard_normal((n_h, hd)).astype(np.float32) * 0.6) * scales_q)
        k_hist = bf16_round((rng.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.5))
        v_hist = bf16_round((rng.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.7))
        # Inject sharp softmax peaks in early (t=0), middle, and final tiles to exercise alpha rescaling
        for kvh in range(n_kv):
            q_anchor = q[kvh * group]
            k_hist[kvh, 17] = bf16_round(q_anchor * 1.4)
            k_hist[kvh, seq_len // 2 + 5] = bf16_round(q[kvh * group + 1] * 2.0)
            k_hist[kvh, seq_len - 3] = bf16_round(q[kvh * group + 2] * 2.6)
            k_hist[kvh, pos] = bf16_round(q[kvh * group + 3] * 1.8)

        b_kv = flash_attn_tile_size(FPGA_DDR4_CFG, hd)
        assert b_kv == 64
        consts_arr, consts_meta = build_flash_attn_consts(b_kv, hd)

        # Layout DRAM
        dram_ptr = 0
        def dalloc(n: int) -> int:
            nonlocal dram_ptr
            a = dram_ptr
            dram_ptr = (dram_ptr + n + 63) & ~63
            return a

        q_dram = dalloc(n_h * hd * 2)
        k_new_dram = dalloc(n_kv * hd * 2)
        v_new_dram = dalloc(n_kv * hd * 2)
        scale_dram = dalloc(64)
        consts_dram = dalloc(consts_meta["nbytes"])
        kc_dram = dalloc(n_kv * max_ctx * hd * 2)
        vc_dram = dalloc(n_kv * max_ctx * hd * 2)
        out_dram = dalloc(n_h * hd * 2)
        dram_mb = max(8, (dram_ptr + (1 << 20) - 1) >> 20) + 4

        # Build program
        sram = SRAMPlan.for_cfg(FPGA_DDR4_CFG)
        s_q = sram.alloc(n_h * hd * 2)
        s_k = sram.alloc(n_kv * hd * 2)
        s_v = sram.alloc(n_kv * hd * 2)
        s_o = sram.alloc(n_h * hd * 2)
        s_scale = sram.alloc(64)
        fa = alloc_flash_attn_sram(sram, FPGA_DDR4_CFG, hd=hd, group=group, b_kv=b_kv)
        bf16_fmt = int(FmtCode.BF16)
        prog: list[Inst] = [
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_q, dram_addr=q_dram, size=n_h * hd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_k, dram_addr=k_new_dram, size=n_kv * hd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_v, dram_addr=v_new_dram, size=n_kv * hd * 2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_scale, dram_addr=scale_dram, size=2),
            Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.consts, dram_addr=consts_dram, size=consts_meta["nbytes"]),
            wait_dma(1 << 2),
        ]
        emit_tiled_flash_attention(
            prog,
            fa=fa,
            s_q=s_q,
            s_k=s_k,
            s_v=s_v,
            s_o=s_o,
            s_scale=s_scale,
            k_cache_dram=kc_dram,
            v_cache_dram=vc_dram,
            n_h=n_h,
            n_kv=n_kv,
            hd=hd,
            pos=pos,
            max_ctx=max_ctx,
            store_kv=True,
        )
        prog.extend([
            Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=s_o, dram_addr=out_dram, size=n_h * hd * 2),
            wait_dma(1 << 2),
            Inst(op=Op.HALT),
        ])
        prog_bytes = encode_program(prog)

        def _exec_on(be) -> tuple[np.ndarray, object]:
            be.write_bf16(q_dram, q)
            be.write_bf16(k_new_dram, k_hist[:, pos, :])
            be.write_bf16(v_new_dram, v_hist[:, pos, :])
            be.write_bf16(scale_dram, np.array([1.0 / math.sqrt(hd)], dtype=np.float32))
            be.write_bf16(consts_dram, consts_arr)
            # Pre-populate history [0..pos) in DRAM KV cache; pos itself is written via DMA_STORE
            kv_stride = max_ctx * hd * 2
            for kvh in range(n_kv):
                be.write_bf16(kc_dram + kvh * kv_stride, k_hist[kvh, :pos, :])
                be.write_bf16(vc_dram + kvh * kv_stride, v_hist[kvh, :pos, :])
            res = be.execute(prog_bytes, dram_ptr)
            return be.read_bf16(out_dram, (n_h, hd)), res

        sb = SimBackend(dram_mb=dram_mb, cfg=FPGA_DDR4_CFG)
        out_sim, res_sim = _exec_on(sb)
        ref = _ref_gqa_fp32(q, k_hist, v_hist, seq_len)

        assert res_sim.bank_conflicts == 0, f"seq={seq_len}, hd={hd}: bank_conflicts={res_sim.bank_conflicts}"
        assert res_sim.overlap_cycles > 0, f"seq={seq_len}, hd={hd}: expected ping-pong DMA overlap"
        assert np.all(np.isfinite(out_sim)), f"Non-finite output for seq={seq_len}, hd={hd}"
        cos = _cos(out_sim, ref)
        max_err = float(np.max(np.abs(out_sim - ref)))
        assert cos > 0.9999, f"FlashAttn seq={seq_len}, hd={hd}: cosine {cos:.6f} <= 0.9999"
        assert max_err < 0.02, f"FlashAttn seq={seq_len}, hd={hd}: max_err {max_err:.5f} >= 0.02"

        if check_rtl:
            axi_env = os.environ.get("VELTA_VERILATOR_BIN")
            axi_bin = Path(axi_env) if axi_env else None
            if axi_bin is not None and axi_bin.is_file():
                vb = VerilatorAXIBackend(axi_bin, dram_mb=dram_mb, cfg=FPGA_DDR4_CFG)
                out_rtl, res_rtl = _exec_on(vb)
                assert res_rtl.tag == "[verilator-axi4]" and res_rtl.bank_conflicts == 0
                assert np.array_equal(out_rtl, out_sim), (
                    f"FlashAttn Verilator-AXI4 vs Sim mismatch (max={np.max(np.abs(out_rtl - out_sim))})"
                )

    # 1. Direct FlashAttention at seq_len=512 (hd=128, +RTL 0-ULP check) & seq_len=1024 (hd=256)
    _run_direct_flash(512, 128, seed=1010, check_rtl=True)
    _run_direct_flash(1024, 256, seed=1011, check_rtl=False)

    # 2a. Real-weight SmolLM-135M CompiledTransformer at max_ctx=4096, pos=512 (seq_len=513 tail tile!) on 1 MB FPGA
    smol_snap = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if smol_snap is not None:
        store_s = SafetensorsStore.open(smol_snap)
        pos_test = 512  # seq_len=513 = 8*64 + 1 (exercises partial tail tile b_t=1)
        cm = CompiledTransformer(
            store_s, cfg=FPGA_DDR4_CFG, linear_fmt="mx4", head_fmt="mx8", max_ctx=4096, n_layers=2, n_tile=256
        )
        rng_s = np.random.default_rng(1012)
        kv_hist_k: list[np.ndarray] = []
        kv_hist_v: list[np.ndarray] = []
        kv_stride_s = cm.max_ctx * cm.hd * 2
        for ly in cm.layers:
            kh = bf16_round((rng_s.standard_normal((cm.n_kv, pos_test, cm.hd)).astype(np.float32) * 0.4))
            vh = bf16_round((rng_s.standard_normal((cm.n_kv, pos_test, cm.hd)).astype(np.float32) * 0.4))
            for kvh in range(cm.n_kv):
                cm.backend.write_bf16(ly.k_cache_dram + kvh * kv_stride_s, kh[kvh])
                cm.backend.write_bf16(ly.v_cache_dram + kvh * kv_stride_s, vh[kvh])
            kv_hist_k.append(kh)
            kv_hist_v.append(vh)

        logits_smol, stats_smol = cm.run_token(504, pos=pos_test)
        assert stats_smol.bank_conflicts == 0, f"SmolLM 4K bank_conflicts={stats_smol.bank_conflicts}"
        assert np.all(np.isfinite(logits_smol)) and np.linalg.norm(logits_smol) > 1.0

        # Direct FP32 full-context reference using identical quantized weights and KV cache
        def _rmsnorm_f32(x_in: np.ndarray, w_in: np.ndarray, eps: float) -> np.ndarray:
            return x_in * (1.0 / np.sqrt(np.mean(x_in * x_in, axis=-1, keepdims=True) + eps)) * w_in

        def _rope_f32(x_in: np.ndarray, pos_i: int, theta: float) -> np.ndarray:
            hd_i = x_in.shape[-1]
            half = hd_i // 2
            inv_f = 1.0 / (theta ** (np.arange(0, hd_i, 2, dtype=np.float32) / hd_i))
            ang = pos_i * inv_f
            c_t, s_t = np.cos(ang)[None, :], np.sin(ang)[None, :]
            return np.concatenate([x_in[:, :half] * c_t - x_in[:, half:] * s_t, x_in[:, half:] * c_t + x_in[:, :half] * s_t], axis=-1)

        eps_s = 10.0 ** (-cm.eps_pow)
        xr = cm.embed_table[504 : 505].astype(np.float32)
        for li in range(cm.n_layers):
            wd = cm.quant_weights[li]
            h_in = _rmsnorm_f32(xr, wd["norm1"].astype(np.float32), eps_s)
            q_r = matmul_golden(h_in, wd["q_proj"], out_bf16=False).reshape(cm.n_h, cm.hd)
            k_r = matmul_golden(h_in, wd["k_proj"], out_bf16=False).reshape(cm.n_kv, cm.hd)
            v_r = matmul_golden(h_in, wd["v_proj"], out_bf16=False).reshape(cm.n_kv, cm.hd)
            q_r = _rope_f32(q_r, pos_test, cm.rope_theta)
            k_r = _rope_f32(k_r, pos_test, cm.rope_theta)
            k_all = np.concatenate([kv_hist_k[li], k_r[:, None, :]], axis=1)
            v_all = np.concatenate([kv_hist_v[li], v_r[:, None, :]], axis=1)
            attn_r = _ref_gqa_fp32(q_r, k_all, v_all, pos_test + 1).reshape(1, cm.d)
            o_r = matmul_golden(attn_r, wd["o_proj"], out_bf16=False)
            xr = xr + o_r
            h2 = _rmsnorm_f32(xr, wd["norm2"].astype(np.float32), eps_s)
            g_r = matmul_golden(h2, wd["gate_proj"], out_bf16=False)
            u_r = matmul_golden(h2, wd["up_proj"], out_bf16=False)
            mlp_r = matmul_golden((g_r / (1.0 + np.exp(-g_r))) * u_r, wd["down_proj"], out_bf16=False)
            xr = xr + mlp_r
        fn_w = store_s.load("model.norm.weight").astype(np.float32)
        logits_ref = matmul_golden(_rmsnorm_f32(xr, fn_w, eps_s), cm.lm_head_q, out_bf16=False).ravel()
        cos_smol = _cos(logits_smol, logits_ref)
        assert cos_smol > 0.999, f"SmolLM-135M 4K (pos=512) cosine vs FP32 ref too low: {cos_smol:.6f}"

    # 2b. Real-weight Qwen/Qwen3.5-2B CompiledHybridModel at max_ctx=4096, pos=512 (seq_len=513) on 1 MB FPGA
    qwen_snap = resolve_model_path("Qwen/Qwen3.5-2B", missing_ok=True)
    if qwen_snap is not None:
        from velta.models import CompiledHybridModel, _FullAttnAddr

        store_q = SafetensorsStore.open(qwen_snap)
        pos_test = 512
        mh = CompiledHybridModel(
            store_q, cfg=FPGA_DDR4_CFG, n_layers=4, linear_fmt="mx4", gate_fmt="mx8",
            include_lm_head=False, max_ctx=4096,
        )
        rng_q = np.random.default_rng(1013)
        fa_layer = mh.layers[3]
        assert isinstance(fa_layer, _FullAttnAddr)
        kh_q = bf16_round((rng_q.standard_normal((mh.n_kv, pos_test, mh.hd)).astype(np.float32) * 0.4))
        vh_q = bf16_round((rng_q.standard_normal((mh.n_kv, pos_test, mh.hd)).astype(np.float32) * 0.4))
        kv_stride_q = mh.max_ctx * mh.hd * 2
        for kvh in range(mh.n_kv):
            mh.backend.write_bf16(fa_layer.k_cache_dram + kvh * kv_stride_q, kh_q[kvh])
            mh.backend.write_bf16(fa_layer.v_cache_dram + kvh * kv_stride_q, vh_q[kvh])

        out_q, res_q = mh.decode_step(760, pos=pos_test)
        assert out_q.shape == (mh.d,) and np.all(np.isfinite(out_q)) and np.linalg.norm(out_q) > 1.0
        assert res_q.bank_conflicts == 0, f"Qwen3.5-2B 4K bank_conflicts={res_q.bank_conflicts}"

        # Compare against single-pass full-context attention (seq_len=513 in 1 tile on larger test SRAM)
        wide_cfg = TileConfig(name="wide-ref", sram_kb=16384, sram_banks=8)
        mh_ref = CompiledHybridModel(
            store_q, cfg=wide_cfg, n_layers=4, linear_fmt="mx4", gate_fmt="mx8",
            include_lm_head=False, max_ctx=4096,
        )
        mh_ref.fa_b_kv = 1024  # Forces single-pass non-tiled SOFTMAX path at seq_len=513
        consts_wide, consts_wide_meta = build_flash_attn_consts(1024, mh_ref.hd)
        mh_ref.fa_consts_dram = mh_ref._write_bf16(consts_wide)
        mh_ref.fa_consts_bytes = int(consts_wide_meta["nbytes"])
        mh_ref.dram_used = mh_ref._dram_ptr
        fa_ref = mh_ref.layers[3]
        assert isinstance(fa_ref, _FullAttnAddr)
        for kvh in range(mh_ref.n_kv):
            mh_ref.backend.write_bf16(fa_ref.k_cache_dram + kvh * kv_stride_q, kh_q[kvh])
            mh_ref.backend.write_bf16(fa_ref.v_cache_dram + kvh * kv_stride_q, vh_q[kvh])
        out_q_ref, res_q_ref = mh_ref.decode_step(760, pos=pos_test)
        assert res_q_ref.bank_conflicts == 0
        cos_qwen = _cos(out_q, out_q_ref)
        assert cos_qwen > 0.999, f"Qwen3.5-2B 4K (pos=512) cosine vs single-pass ref too low: {cos_qwen:.6f}"


def test_fp32_deltanet_state_and_pytorch_parity() -> None:
    """VEL-10 Slice 2: Orthogonal FP32 ISA flags + 512-step DeltaNet drift + Qwen3.5-2B parity."""
    # 1. Unit tests for orthogonal FP32 flags on MATMUL_BF16 and VEC_ELEMWISE
    assert MM_SRC1_FP32 == 0x1
    assert VEC_SRC0_FP32 == 0x1 and VEC_SRC1_FP32 == 0x2 and VEC_DST_FP32 == 0x4 and VEC_FP32 == 0x7

    rng = np.random.default_rng(2026)
    sim = TileSim(dram_mb=4, cfg=FPGA_DDR4_CFG)
    bank = FPGA_DDR4_CFG.sram_bank_bytes

    # 1a. MATMUL_BF16 with MM_SRC1_FP32 (non-transposed, transposed, BF16/FP32 out, and MM_ACCUMULATE)
    a_nt = bf16_round((rng.standard_normal((2, 16)) * 0.5).astype(np.float32))
    b_nt = (rng.standard_normal((8, 16)) * 0.3 + 1e-4).astype(np.float32)
    a_tr = bf16_round((rng.standard_normal((1, 16)) * 0.5).astype(np.float32))
    b_tr = (rng.standard_normal((16, 8)) * 0.3 + 1e-4).astype(np.float32)
    k_vec = bf16_round((rng.standard_normal((16, 1)) * 0.4).astype(np.float32))
    d_vec = bf16_round((rng.standard_normal((8, 1)) * 0.4).astype(np.float32))
    s_init = (rng.standard_normal((16, 8)) * 0.25 + 1e-4).astype(np.float32)

    sim.sram_write_bf16(0x0000, a_nt)
    sim.sram_write_fp32(0x0200, b_nt)
    sim.sram_write_bf16(0x0600, a_tr)
    sim.sram_write_fp32(0x0800, b_tr)
    sim.sram_write_bf16(0x0C00, k_vec)
    sim.sram_write_bf16(0x0D00, d_vec)
    sim.sram_write_fp32(bank, s_init)

    prog_mm = [
        Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_OUT_FP32, dst=0x1000, src0=0x0000, src1=0x0200, dim0=2, dim1=8, dim2=16),
        Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32, dst=0x1100, src0=0x0000, src1=0x0200, dim0=2, dim1=8, dim2=16),
        Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_TRANSPOSE_B | MM_OUT_FP32, dst=0x1200, src0=0x0600, src1=0x0800, dim0=1, dim1=8, dim2=16),
        Inst(op=Op.MATMUL_BF16, flags=MM_ACCUMULATE | MM_OUT_FP32, dst=bank, src0=0x0C00, src1=0x0D00, dim0=16, dim1=8, dim2=1),
        wait_comp(),
        Inst(op=Op.HALT),
    ]
    st_mm = sim.run(prog_mm)
    assert st_mm.bank_conflicts == 0
    ref_nt = (a_nt @ b_nt.T).astype(np.float32)
    ref_tr = (a_tr @ b_tr).astype(np.float32)
    ref_acc = (s_init + (k_vec @ d_vec.T)).astype(np.float32)
    assert np.array_equal(sim.sram_read_fp32(0x1000, (2, 8)), ref_nt)
    assert np.array_equal(sim.sram_read_bf16(0x1100, (2, 8)), bf16_round(ref_nt))
    assert np.array_equal(sim.sram_read_fp32(0x1200, (1, 8)), ref_tr)
    assert np.array_equal(sim.sram_read_fp32(bank, (16, 8)), ref_acc)

    # 1b. VEC_ELEMWISE FP32 flag combinations (ADD, SUB, MUL, SCALE, COPY, EXP)
    v0_f32 = (rng.standard_normal((32,)) * 0.7 + 1e-4).astype(np.float32)
    v1_f32 = (rng.standard_normal((32,)) * 0.5 - 2e-4).astype(np.float32)
    v0_bf16 = bf16_round(v0_f32)
    sc_bf16 = bf16_round(np.array([0.9921875], dtype=np.float32))
    sc_f32 = np.array([0.9975123], dtype=np.float32)

    sim.sram_write_fp32(0x2000, v0_f32)
    sim.sram_write_fp32(0x2100, v1_f32)
    sim.sram_write_bf16(0x2200, v0_bf16)
    sim.sram_write_bf16(0x2300, sc_bf16)
    sim.sram_write_fp32(0x2340, sc_f32)

    prog_vec = [
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_FP32, subop=VecOp.ADD, dst=0x3000, src0=0x2000, src1=0x2100, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC1_FP32 | VEC_DST_FP32, subop=VecOp.SUB, dst=0x3100, src0=0x2200, src1=0x2100, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_SRC1_FP32, subop=VecOp.MUL, dst=0x3200, src0=0x2000, src1=0x2100, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_DST_FP32, subop=VecOp.SCALE, dst=0x3300, src0=0x2000, src1=0x2300, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_FP32, subop=VecOp.SCALE, dst=0x3400, src0=0x2000, src1=0x2340, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_DST_FP32, subop=VecOp.COPY, dst=0x3500, src0=0x2000, dim0=1, dim1=32),
        Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_DST_FP32, subop=VecOp.EXP, dst=0x3600, src0=0x2000, dim0=1, dim1=32),
        wait_comp(),
        Inst(op=Op.HALT),
    ]
    st_vec = sim.run(prog_vec)
    assert st_vec.bank_conflicts == 0
    assert np.array_equal(sim.sram_read_fp32(0x3000, (32,)), (v0_f32 + v1_f32).astype(np.float32))
    assert np.array_equal(sim.sram_read_fp32(0x3100, (32,)), (v0_bf16 - v1_f32).astype(np.float32))
    assert np.array_equal(sim.sram_read_bf16(0x3200, (32,)), bf16_round((v0_f32 * v1_f32).astype(np.float32)))
    assert np.array_equal(sim.sram_read_fp32(0x3300, (32,)), (v0_f32 * sc_bf16[0]).astype(np.float32))
    assert np.array_equal(sim.sram_read_fp32(0x3400, (32,)), (v0_f32 * sc_f32[0]).astype(np.float32))
    assert np.array_equal(sim.sram_read_fp32(0x3500, (32,)), v0_f32)
    assert np.allclose(sim.sram_read_fp32(0x3600, (32,)), np.exp(v0_f32), rtol=0.0, atol=1e-6)

    # 2. Long-sequence (seq_len=512) Gated DeltaNet FP32 vs BF16 state drift vs exact FP32 reference
    seq_len, kd = 512, 64
    rng_seq = np.random.default_rng(7331)
    q_seq = rng_seq.standard_normal((seq_len, kd)).astype(np.float32)
    k_seq = rng_seq.standard_normal((seq_len, kd)).astype(np.float32)
    q_seq = (q_seq / (np.linalg.norm(q_seq, axis=-1, keepdims=True) + 1e-6)) / math.sqrt(kd)
    k_seq = k_seq / (np.linalg.norm(k_seq, axis=-1, keepdims=True) + 1e-6)
    v_seq = (rng_seq.standard_normal((seq_len, kd)) * 0.5).astype(np.float32)
    g_seq = -rng_seq.uniform(0.001, 0.008, size=(seq_len,)).astype(np.float32)
    decay_seq = np.exp(g_seq).astype(np.float32)
    beta_seq = rng_seq.uniform(0.04, 0.16, size=(seq_len,)).astype(np.float32)

    # Exact FP32 reference recurrence (matches PyTorch torch_recurrent_gated_delta_rule)
    s_ref = np.zeros((kd, kd), dtype=np.float32)
    out_ref = np.zeros((seq_len, kd), dtype=np.float32)
    for t in range(seq_len):
        s_ref = s_ref * decay_seq[t]
        kv_mem = k_seq[t : t + 1] @ s_ref
        delta = (v_seq[t : t + 1] - kv_mem) * beta_seq[t]
        s_ref = s_ref + k_seq[t : t + 1].T @ delta
        out_ref[t] = (q_seq[t : t + 1] @ s_ref)[0]

    def _run_deltanet_sim(use_fp32_state: bool) -> tuple[np.ndarray, int]:
        tsim = TileSim(dram_mb=4, cfg=FPGA_DDR4_CFG)
        s_q_a, s_k_a, s_v_a, s_o_a = 0x0000, 0x0200, 0x0400, 0x0600
        s_dec_a, s_bet_a = 0x0800, 0x0840
        s_kv_a, s_del_a, s_del32_a = 0x0900, 0x0B00, 0x0D00
        s_st_a = 4 * bank  # w_ping bank
        s_st_tmp_a = bank  # Bank 1 (BF16 mode only)
        if use_fp32_state:
            tsim.sram_write_fp32(s_st_a, np.zeros((kd, kd), dtype=np.float32))
            step_prog = encode_program([
                Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32 | VEC_DST_FP32, subop=VecOp.SCALE, dst=s_st_a, src0=s_st_a, src1=s_dec_a, dim0=kd, dim1=kd),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_TRANSPOSE_B | MM_OUT_FP32, dst=s_kv_a, src0=s_k_a, src1=s_st_a, dim0=1, dim1=kd, dim2=kd),
                wait_comp(),
                Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC1_FP32 | VEC_DST_FP32, subop=VecOp.SUB, dst=s_del32_a, src0=s_v_a, src1=s_kv_a, dim0=1, dim1=kd),
                Inst(op=Op.VEC_ELEMWISE, flags=VEC_SRC0_FP32, subop=VecOp.SCALE, dst=s_del_a, src0=s_del32_a, src1=s_bet_a, dim0=1, dim1=kd),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_ACCUMULATE | MM_OUT_FP32, dst=s_st_a, src0=s_k_a, src1=s_del_a, dim0=kd, dim1=kd, dim2=1),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32 | MM_TRANSPOSE_B, dst=s_o_a, src0=s_q_a, src1=s_st_a, dim0=1, dim1=kd, dim2=kd),
                wait_comp(),
                Inst(op=Op.HALT),
            ])
        else:
            tsim.sram_write_bf16(s_st_a, np.zeros((kd, kd), dtype=np.float32))
            step_prog = encode_program([
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_st_a, src0=s_st_a, src1=s_dec_a, dim0=kd, dim1=kd),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=s_kv_a, src0=s_k_a, src1=s_st_a, dim0=1, dim1=kd, dim2=kd),
                wait_comp(),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=s_del_a, src0=s_v_a, src1=s_kv_a, dim0=1, dim1=kd),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_del_a, src0=s_del_a, src1=s_bet_a, dim0=1, dim1=kd),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, dst=s_st_tmp_a, src0=s_k_a, src1=s_del_a, dim0=kd, dim1=kd, dim2=1),
                wait_comp(),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_st_a, src0=s_st_a, src1=s_st_tmp_a, dim0=kd, dim1=kd),
                wait_comp(),
                Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=s_o_a, src0=s_q_a, src1=s_st_a, dim0=1, dim1=kd, dim2=kd),
                wait_comp(),
                Inst(op=Op.HALT),
            ])
        outs = np.zeros((seq_len, kd), dtype=np.float32)
        conflicts = 0
        for t in range(seq_len):
            tsim.sram_write_bf16(s_q_a, q_seq[t : t + 1])
            tsim.sram_write_bf16(s_k_a, k_seq[t : t + 1])
            tsim.sram_write_bf16(s_v_a, v_seq[t : t + 1])
            tsim.sram_write_bf16(s_dec_a, decay_seq[t : t + 1])
            tsim.sram_write_bf16(s_bet_a, beta_seq[t : t + 1])
            st = tsim.run(step_prog)
            conflicts += st.bank_conflicts
            outs[t] = tsim.sram_read_bf16(s_o_a, (kd,))
        return outs, conflicts

    out_fp32_st, conf_fp32 = _run_deltanet_sim(True)
    out_bf16_st, conf_bf16 = _run_deltanet_sim(False)
    assert conf_fp32 == 0 and conf_bf16 == 0

    def _cos(x: np.ndarray, y: np.ndarray) -> float:
        xf, yf = x.ravel().astype(np.float64), y.ravel().astype(np.float64)
        return float(np.dot(xf, yf) / (np.linalg.norm(xf) * np.linalg.norm(yf) + 1e-12))

    cos_fp32_512 = _cos(out_fp32_st[-1], out_ref[-1])
    cos_bf16_512 = _cos(out_bf16_st[-1], out_ref[-1])
    err_fp32_all = float(np.linalg.norm(out_fp32_st - out_ref))
    err_bf16_all = float(np.linalg.norm(out_bf16_st - out_ref))
    assert cos_fp32_512 > 0.999, f"512-step FP32 DeltaNet state cos too low: {cos_fp32_512:.6f}"
    assert err_fp32_all < err_bf16_all and cos_fp32_512 > cos_bf16_512, (
        f"Expected FP32 state to beat BF16 state at seq_len=512: "
        f"fp32(cos={cos_fp32_512:.6f}, err={err_fp32_all:.4f}) vs bf16(cos={cos_bf16_512:.6f}, err={err_bf16_all:.4f})"
    )

    # 3. Real-weight Qwen/Qwen3.5-2B multi-token CompiledHybridModel(..., state_dtype="fp32") on 1 MB FPGA
    qwen_snap = resolve_model_path("Qwen/Qwen3.5-2B", missing_ok=True)
    if qwen_snap is not None:
        from velta.models import CompiledHybridModel

        store_q = SafetensorsStore.open(qwen_snap)
        try:
            CompiledHybridModel(store_q, n_layers=1, include_lm_head=False, state_dtype="fp16")
            raise AssertionError("Expected ValueError for invalid state_dtype")
        except ValueError:
            pass

        # 3a. 4-layer (3 linear_attention + 1 full_attention) max_ctx=4096 on 1 MB FPGA + reset_state() + PyTorch FP32 parity
        toks = [760, 1234, 567, 890, 42, 999, 2048, 13]
        mh = CompiledHybridModel(
            store_q, cfg=FPGA_DDR4_CFG, n_layers=4, linear_fmt="bf16", gate_fmt="bf16",
            include_lm_head=False, max_ctx=4096,
        )
        assert mh.state_dtype == "fp32", f"Expected default state_dtype='fp32', got {mh.state_dtype!r}"
        # Keep explicit state_dtype="bf16" mode covered as well
        mh_bf16 = CompiledHybridModel(
            store_q, cfg=FPGA_DDR4_CFG, n_layers=1, linear_fmt="mx4", gate_fmt="mx8",
            include_lm_head=False, max_ctx=16, state_dtype="bf16",
        )
        for pos, tid in enumerate(toks[:2]):
            yb, resb = mh_bf16.decode_step(tid, pos=pos)
            assert resb.bank_conflicts == 0 and yb.shape == (mh_bf16.d,) and np.all(np.isfinite(yb))
        outs_a = []
        for pos, tid in enumerate(toks):
            y, res = mh.decode_step(tid, pos=pos)
            assert res.bank_conflicts == 0, f"Qwen3.5-2B fp32-state pos={pos} bank_conflicts={res.bank_conflicts}"
            assert y.shape == (mh.d,) and np.all(np.isfinite(y)) and np.linalg.norm(y) > 1.0
            outs_a.append(y)
        mh.reset_state()
        for pos, tid in enumerate(toks[:2]):
            y2, res2 = mh.decode_step(tid, pos=pos)
            assert res2.bank_conflicts == 0
            assert np.array_equal(y2, outs_a[pos]), f"reset_state() non-deterministic at pos={pos}"

        # 3b. Exact pure-PyTorch FP32 4-layer reference parity across all 8 tokens
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:
            torch = None  # type: ignore[assignment]

        if torch is not None:
            pref = mh.prefix
            eps = 10.0 ** (-mh.eps_pow)

            def _t(name: str) -> torch.Tensor:
                return torch.from_numpy(store_q.load(name).astype(np.float32))

            def _rms(x: torch.Tensor, w: torch.Tensor, e: float = eps) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + e) * w

            w_emb = _t(f"{pref}.embed_tokens.weight")
            w_fn = 1.0 + _t(f"{pref}.norm.weight")
            lin_d = mh.lin_kh * mh.lin_kd
            inv_freq = 1.0 / (mh.rope_theta ** (torch.arange(0, mh.rot_dim, 2, dtype=torch.float32) / mh.rot_dim))

            with torch.no_grad():
                xs = w_emb[torch.tensor(toks, dtype=torch.long)]  # [T, d]
                for li in range(mh.n_layers):
                    lp = f"{pref}.layers.{li}"
                    w_n1 = 1.0 + _t(f"{lp}.input_layernorm.weight")
                    w_n2 = 1.0 + _t(f"{lp}.post_attention_layernorm.weight")
                    h1 = _rms(xs, w_n1)
                    if mh.layer_types[li] == "linear_attention":
                        qkv_all = F.linear(h1, _t(f"{lp}.linear_attn.in_proj_qkv.weight"))
                        z_all = F.linear(h1, _t(f"{lp}.linear_attn.in_proj_z.weight"))
                        a_all = F.linear(h1, _t(f"{lp}.linear_attn.in_proj_a.weight"))
                        b_all = F.linear(h1, _t(f"{lp}.linear_attn.in_proj_b.weight"))
                        w_conv = _t(f"{lp}.linear_attn.conv1d.weight").squeeze(1)
                        neg_a = -torch.exp(_t(f"{lp}.linear_attn.A_log"))
                        dt_b = _t(f"{lp}.linear_attn.dt_bias")
                        w_gn = _t(f"{lp}.linear_attn.norm.weight")
                        conv_st = torch.zeros((mh.lin_qkv_dim, mh.conv_k - 1), dtype=torch.float32)
                        rec_st = torch.zeros((mh.lin_vh, mh.lin_kd, mh.lin_vd), dtype=torch.float32)
                        o_steps = []
                        for t in range(len(toks)):
                            win = torch.cat([conv_st, qkv_all[t : t + 1].T], dim=1)
                            conv_st = win[:, 1:]
                            qkv_c = F.silu((win * w_conv).sum(dim=1))
                            q_t = qkv_c[:lin_d].view(mh.lin_kh, mh.lin_kd)
                            k_t = qkv_c[lin_d : 2 * lin_d].view(mh.lin_kh, mh.lin_kd)
                            v_t = qkv_c[2 * lin_d :].view(mh.lin_vh, mh.lin_vd)
                            q_t = (q_t * torch.rsqrt(q_t.pow(2).sum(dim=-1, keepdim=True) + 1e-6)) / math.sqrt(mh.lin_kd)
                            k_t = k_t * torch.rsqrt(k_t.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                            beta_t = torch.sigmoid(b_all[t])
                            decay_t = torch.exp(neg_a * F.softplus(a_all[t] + dt_b))
                            rec_st = rec_st * decay_t[:, None, None]
                            kv_mem = torch.einsum("hk,hkv->hv", k_t, rec_st)
                            delta = (v_t - kv_mem) * beta_t[:, None]
                            rec_st = rec_st + torch.einsum("hk,hv->hkv", k_t, delta)
                            o_t = torch.einsum("hk,hkv->hv", q_t, rec_st)
                            o_t = (_rms(o_t, w_gn) * F.silu(z_all[t].view(mh.lin_vh, mh.lin_vd))).reshape(-1)
                            o_steps.append(o_t)
                        xs = xs + F.linear(torch.stack(o_steps, dim=0), _t(f"{lp}.linear_attn.out_proj.weight"))
                    else:
                        qp = F.linear(h1, _t(f"{lp}.self_attn.q_proj.weight")).view(len(toks), mh.n_h, 2, mh.hd)
                        q_f = _rms(qp[:, :, 0, :], 1.0 + _t(f"{lp}.self_attn.q_norm.weight"))
                        g_f = qp[:, :, 1, :].reshape(len(toks), mh.n_h * mh.hd)
                        k_f = _rms(F.linear(h1, _t(f"{lp}.self_attn.k_proj.weight")).view(len(toks), mh.n_kv, mh.hd), 1.0 + _t(f"{lp}.self_attn.k_norm.weight"))
                        v_f = F.linear(h1, _t(f"{lp}.self_attn.v_proj.weight")).view(len(toks), mh.n_kv, mh.hd)
                        ang = torch.arange(len(toks), dtype=torch.float32)[:, None] * inv_freq[None, :]
                        ct, st_r = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
                        half = mh.rot_dim // 2
                        q_rot = torch.cat([q_f[..., :half] * ct - q_f[..., half : mh.rot_dim] * st_r, q_f[..., half : mh.rot_dim] * ct + q_f[..., :half] * st_r], dim=-1)
                        k_rot = torch.cat([k_f[..., :half] * ct - k_f[..., half : mh.rot_dim] * st_r, k_f[..., half : mh.rot_dim] * ct + k_f[..., :half] * st_r], dim=-1)
                        q_f = torch.cat([q_rot, q_f[..., mh.rot_dim :]], dim=-1)
                        k_f = torch.cat([k_rot, k_f[..., mh.rot_dim :]], dim=-1)
                        grp = mh.n_h // mh.n_kv
                        k_rep = k_f.repeat_interleave(grp, dim=1)
                        v_rep = v_f.repeat_interleave(grp, dim=1)
                        scores = torch.einsum("th d,sh d->hts", q_f, k_rep) / math.sqrt(mh.hd)
                        mask = torch.triu(torch.full((len(toks), len(toks)), float("-inf")), diagonal=1)
                        probs = torch.softmax(scores + mask[None, :, :], dim=-1)
                        o_f = torch.einsum("hts,shd->thd", probs, v_rep).reshape(len(toks), mh.n_h * mh.hd) * torch.sigmoid(g_f)
                        xs = xs + F.linear(o_f, _t(f"{lp}.self_attn.o_proj.weight"))
                    h2 = _rms(xs, w_n2)
                    xs = xs + F.linear(F.silu(F.linear(h2, _t(f"{lp}.mlp.gate_proj.weight"))) * F.linear(h2, _t(f"{lp}.mlp.up_proj.weight")), _t(f"{lp}.mlp.down_proj.weight"))
                ys_ref = _rms(xs, w_fn).numpy()

            for pos in range(len(toks)):
                c_tok = _cos(outs_a[pos], ys_ref[pos])
                assert c_tok > 0.999, f"Qwen3.5-2B 4-layer fp32-state pos={pos} cos vs PyTorch FP32 too low: {c_tok:.6f}"


def test_rtl_exact_calibration_and_bank_conflict_stalls() -> None:
    """Verify real SRAM bank-conflict DMA stalls, CLI --profile rtl-exact, and RTL_EXACT_CFG calibration."""
    from contextlib import redirect_stderr
    import io
    from velta.__main__ import build_parser
    from velta.models import CompiledHybridModel

    # 0. TileConfig write-BW fallback & RTL_EXACT_CFG parameters
    assert EDGE_LPDDR5X_CFG.dram_wr_bytes_per_cyc == EDGE_LPDDR5X_CFG.dram_bytes_per_cyc
    assert FPGA_DDR4_CFG.dram_wr_bytes_per_cyc == FPGA_DDR4_CFG.dram_bytes_per_cyc
    assert math.isclose(RTL_EXACT_CFG.dram_bytes_per_cyc, 13.5, rel_tol=1e-9)
    assert math.isclose(RTL_EXACT_CFG.dram_wr_bytes_per_cyc, 7.3, rel_tol=1e-9)
    assert RTL_EXACT_CFG.rtl_exact and RTL_EXACT_CFG.issue_cyc == 2

    # 1. Real SRAM bank-conflict stall accounting (clean ping/pong vs same-bank contention)
    rng = np.random.default_rng(1337)
    x_bf16 = bf16_round((rng.standard_normal((2, 256)) * 0.5).astype(np.float32))
    w0_q = quantize((rng.standard_normal((128, 256)) * 0.1).astype(np.float32), "mx8")
    w1_q = quantize((rng.standard_normal((128, 256)) * 0.1).astype(np.float32), "mx8")

    for cfg in (FPGA_DDR4_CFG, RTL_EXACT_CFG):
        bank = cfg.sram_bank_bytes
        s_x, s_y = 0x0000, 0x1000
        w_ping = 4 * bank
        w_pong = 6 * bank
        w_same_bank = w_ping + 0x10000  # Same bank as w_ping, disjoint byte range (both < 128 KB)

        def _run_conflict_case(prefetch_dst: int) -> tuple[np.ndarray, object]:
            sim = TileSim(dram_mb=4, cfg=cfg)
            d_x = 0x0000
            sim.dram_write_bf16(d_x, x_bf16)
            d_w0 = 0x2000
            w0_sz = sim.dram_write_quant(d_w0, w0_q)
            d_w1 = (d_w0 + w0_sz + 63) & ~63
            w1_sz = sim.dram_write_quant(d_w1, w1_q)
            prog = [
                Inst(op=Op.DMA_LOAD, slot=0, fmt=int(FmtCode.BF16), sram_addr=s_x, dram_addr=d_x, size=x_bf16.size * 2),
                Inst(op=Op.DMA_LOAD, slot=0, fmt=int(FmtCode.MX8), sram_addr=w_ping, dram_addr=d_w0, size=w0_sz),
                wait_dma(1 << 0),
                # Concurrent prefetch into either separate bank (clean) or same bank (contended)
                Inst(op=Op.DMA_LOAD, slot=1, fmt=int(FmtCode.MX8), sram_addr=prefetch_dst, dram_addr=d_w1, size=w1_sz),
                Inst(op=Op.MATMUL_MX8, dst=s_y, src0=s_x, src1=w_ping, dim0=2, dim1=128, dim2=256),
                wait_dma(1 << 1),
                wait_comp(),
                Inst(op=Op.HALT),
            ]
            st = sim.run(prog)
            return sim.sram_read_bf16(s_y, (2, 128)), st

        out_clean, clean = _run_conflict_case(w_pong)
        out_stalled, stalled = _run_conflict_case(w_same_bank)
        assert np.array_equal(out_clean, out_stalled), "Bank conflict altered functional output"
        assert clean.bank_conflicts == 0 and clean.bank_conflict_stall_cycles == 0
        assert clean.overlap_cycles > 0
        assert stalled.bank_conflicts > 0, f"{cfg.name}: expected bank_conflicts > 0"
        assert stalled.bank_conflict_stall_cycles > 0, f"{cfg.name}: expected bank_conflict_stall_cycles > 0"
        assert stalled.total_cycles > clean.total_cycles, (
            f"{cfg.name}: stalled cycles ({stalled.total_cycles}) <= clean ({clean.total_cycles})"
        )
        assert stalled.dma_busy_cycles == clean.dma_busy_cycles + stalled.bank_conflict_stall_cycles
        assert stalled.overlap_cycles < clean.overlap_cycles

        # 1a. Multi-DMA stall propagation: stalling slot=0 (bank 4) must shift queued slot=1 (bank 6)
        v_a = bf16_round((rng.standard_normal((4096,)) * 0.5).astype(np.float32))
        v_b = bf16_round((rng.standard_normal((4096,)) * 0.5).astype(np.float32))

        def _run_multi_dma(vec_src0: int) -> tuple[np.ndarray, object]:
            sim_m = TileSim(dram_mb=4, cfg=cfg)
            sim_m.sram_write_bf16(vec_src0, v_a)
            sim_m.sram_write_bf16(0x4000, v_b)
            prog_m = [
                Inst(op=Op.DMA_LOAD, slot=0, fmt=int(FmtCode.BF16), sram_addr=4 * bank, dram_addr=0x00000, size=32768),
                Inst(op=Op.DMA_LOAD, slot=1, fmt=int(FmtCode.BF16), sram_addr=6 * bank, dram_addr=0x10000, size=32768),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=0x8000, src0=vec_src0, src1=0x4000, dim0=1, dim1=4096),
                wait_dma(1 << 1),
                wait_comp(),
                Inst(op=Op.HALT),
            ]
            st_m = sim_m.run(prog_m)
            return sim_m.sram_read_bf16(0x8000, (4096,)), st_m

        m_clean_out, m_clean = _run_multi_dma(0x0000)
        m_stalled_out, m_stalled = _run_multi_dma(4 * bank + 0x10000)
        assert np.array_equal(m_clean_out, m_stalled_out)
        assert m_clean.bank_conflicts == 0 and m_clean.bank_conflict_stall_cycles == 0
        assert m_stalled.bank_conflicts > 0 and m_stalled.bank_conflict_stall_cycles > 0
        assert m_stalled.total_cycles > m_clean.total_cycles, (
            f"{cfg.name} multi-DMA: stalled ({m_stalled.total_cycles}) <= clean ({m_clean.total_cycles})"
        )
        assert m_stalled.dma_busy_cycles <= m_stalled.total_cycles, (
            f"{cfg.name} multi-DMA: dma_busy_cycles ({m_stalled.dma_busy_cycles}) > total_cycles ({m_stalled.total_cycles})"
        )
        assert m_stalled.dma_busy_cycles == m_clean.dma_busy_cycles + m_stalled.bank_conflict_stall_cycles

    # 1b. Backward-compatible cosim manifest verification (legacy manifest lacking optional TileConfig fields)
    with tempfile.TemporaryDirectory() as td:
        sim_b = TileSim(dram_mb=4, cfg=FPGA_DDR4_CFG)
        sim_b.dram_write_bf16(0, x_bf16)
        prog_b = [
            Inst(op=Op.DMA_LOAD, slot=0, fmt=int(FmtCode.BF16), sram_addr=0, dram_addr=0, size=x_bf16.size * 2),
            wait_dma(1 << 0),
            Inst(op=Op.DMA_STORE, slot=0, fmt=int(FmtCode.BF16), sram_addr=0, dram_addr=0x2000, size=x_bf16.size * 2),
            wait_dma(1 << 0),
            Inst(op=Op.HALT),
        ]
        export_cosim_bundle(
            td, sim=sim_b, program=prog_b, dram_used=0x4000,
            outputs=[{"name": "x_copy", "dram_addr": 0x2000, "size": x_bf16.size * 2}], name="legacy_cfg_compat"
        )
        mpath = Path(td) / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for opt_k in ("dram_wr_bw_gbs", "rtl_exact", "issue_cyc"):
            m["tile_cfg"].pop(opt_k, None)
        mpath.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        verify_cosim_bundle(td)

    # 2. CLI --profile rtl-exact parsing
    ap = build_parser()
    parsed = ap.parse_args(["run", "--model", "foo", "--profile", "rtl-exact"])
    assert parsed.profile == "rtl-exact"
    assert ap.parse_args(["run", "--model", "foo", "--profile", "edge"]).profile == "edge"
    assert ap.parse_args(["run", "--model", "foo", "--profile", "fpga"]).profile == "fpga"
    with redirect_stderr(io.StringIO()):
        try:
            ap.parse_args(["run", "--model", "foo", "--profile", "invalid"])
        except SystemExit:
            pass
        else:
            raise AssertionError("Expected SystemExit for invalid --profile")

    # 3. Live RTL_EXACT_CFG vs Vvelta_axi_top calibration across 3+ real workloads (<= 10% cycle error)
    axi_env = os.environ.get("VELTA_VERILATOR_BIN")
    axi_bin = Path(axi_env) if axi_env else None
    if axi_bin is None or not axi_bin.is_file():
        return

    def _assert_calibrated(label: str, out_sim: np.ndarray, res_sim, out_rtl: np.ndarray, res_rtl) -> None:
        assert res_rtl.tag == "[verilator-axi4]"
        assert res_sim.bank_conflicts == 0 and res_rtl.bank_conflicts == 0, (
            f"{label}: bank_conflicts sim={res_sim.bank_conflicts} rtl={res_rtl.bank_conflicts}"
        )
        assert np.array_equal(out_sim, out_rtl), (
            f"{label}: RTL vs Sim output mismatch (max={np.max(np.abs(out_sim - out_rtl))})"
        )
        rel_err = abs(res_sim.cycles - res_rtl.cycles) / res_rtl.cycles
        assert rel_err <= 0.10, (
            f"{label}: RTL_EXACT_CFG cycle error {rel_err * 100:.2f}% > 10% "
            f"(sim={res_sim.cycles}, rtl={res_rtl.cycles})"
        )

    # 3a. DiT AdaLN-Zero MX8 block
    rng_d = np.random.default_rng(2027)
    tok = bf16_round((rng_d.standard_normal((16, 64)) * 0.4).astype(np.float32))
    nw = bf16_round((rng_d.standard_normal((64,)) * 0.2 + 1.0).astype(np.float32))
    sc = bf16_round((rng_d.standard_normal((1, 64)) * 0.2 + 1.0).astype(np.float32))
    sh = bf16_round((rng_d.standard_normal((1, 64)) * 0.1).astype(np.float32))
    gt = bf16_round((rng_d.standard_normal((1, 64)) * 0.3).astype(np.float32))
    w1_q = quantize((rng_d.standard_normal((128, 64)) * 0.1).astype(np.float32), "mx8")
    w2_q = quantize((rng_d.standard_normal((64, 128)) * 0.1).astype(np.float32), "mx8")

    sb_d = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    prog_d, y_d, dram_used_d = compile_dit_adaln_mlp_block(
        sim=sb_d.sim, tokens=tok, norm_w=nw, scale_mod=sc, shift_mod=sh, gate_mod=gt, w_fc1_q=w1_q, w_fc2_q=w2_q
    )
    dram_init_d = bytes(sb_d.sim.dram[:dram_used_d])
    res_d_sim = sb_d.execute(prog_d, dram_used_d)
    out_d_sim = sb_d.read_bf16(y_d, (16, 64))

    vb_d = VerilatorAXIBackend(axi_bin, dram_mb=4, cfg=RTL_EXACT_CFG)
    vb_d.write_dram(0, dram_init_d)
    res_d_rtl = vb_d.execute(prog_d, dram_used_d)
    out_d_rtl = vb_d.read_bf16(y_d, (16, 64))
    _assert_calibrated("DiT-AdaLN-MX8", out_d_sim, res_d_sim, out_d_rtl, res_d_rtl)

    # 3b. Tiled FlashAttention (seq_len=512, hd=128 in 1 MB SRAM)
    rng_f = np.random.default_rng(1010)
    seq_len, hd, max_ctx, n_h, n_kv = 512, 128, 4096, 8, 2
    group, pos = n_h // n_kv, 511
    q_fa = bf16_round((rng_f.standard_normal((n_h, hd)).astype(np.float32) * 0.6))
    k_fa = bf16_round((rng_f.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.5))
    v_fa = bf16_round((rng_f.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.7))
    b_kv = flash_attn_tile_size(RTL_EXACT_CFG, hd)
    consts_arr, consts_meta = build_flash_attn_consts(b_kv, hd)

    dram_ptr = 0
    def _dalloc(n: int) -> int:
        nonlocal dram_ptr
        a = dram_ptr
        dram_ptr = (dram_ptr + n + 63) & ~63
        return a

    q_dram = _dalloc(n_h * hd * 2)
    k_new_dram = _dalloc(n_kv * hd * 2)
    v_new_dram = _dalloc(n_kv * hd * 2)
    scale_dram = _dalloc(64)
    consts_dram = _dalloc(consts_meta["nbytes"])
    kc_dram = _dalloc(n_kv * max_ctx * hd * 2)
    vc_dram = _dalloc(n_kv * max_ctx * hd * 2)
    out_dram = _dalloc(n_h * hd * 2)
    dram_mb_fa = max(8, (dram_ptr + (1 << 20) - 1) >> 20) + 4

    sram_fa = SRAMPlan.for_cfg(RTL_EXACT_CFG)
    s_q = sram_fa.alloc(n_h * hd * 2)
    s_k = sram_fa.alloc(n_kv * hd * 2)
    s_v = sram_fa.alloc(n_kv * hd * 2)
    s_o = sram_fa.alloc(n_h * hd * 2)
    s_scale = sram_fa.alloc(64)
    fa = alloc_flash_attn_sram(sram_fa, RTL_EXACT_CFG, hd=hd, group=group, b_kv=b_kv)
    bf16_fmt = int(FmtCode.BF16)
    prog_fa: list[Inst] = [
        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_q, dram_addr=q_dram, size=n_h * hd * 2),
        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_k, dram_addr=k_new_dram, size=n_kv * hd * 2),
        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_v, dram_addr=v_new_dram, size=n_kv * hd * 2),
        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=s_scale, dram_addr=scale_dram, size=2),
        Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.consts, dram_addr=consts_dram, size=consts_meta["nbytes"]),
        wait_dma(1 << 2),
    ]
    emit_tiled_flash_attention(
        prog_fa, fa=fa, s_q=s_q, s_k=s_k, s_v=s_v, s_o=s_o, s_scale=s_scale,
        k_cache_dram=kc_dram, v_cache_dram=vc_dram, n_h=n_h, n_kv=n_kv, hd=hd, pos=pos, max_ctx=max_ctx, store_kv=True
    )
    prog_fa.extend([
        Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=s_o, dram_addr=out_dram, size=n_h * hd * 2),
        wait_dma(1 << 2),
        Inst(op=Op.HALT),
    ])
    prog_fa_bytes = encode_program(prog_fa)

    def _run_fa(be):
        be.write_bf16(q_dram, q_fa)
        be.write_bf16(k_new_dram, k_fa[:, pos, :])
        be.write_bf16(v_new_dram, v_fa[:, pos, :])
        be.write_bf16(scale_dram, np.array([1.0 / math.sqrt(hd)], dtype=np.float32))
        be.write_bf16(consts_dram, consts_arr)
        kv_stride = max_ctx * hd * 2
        for kvh in range(n_kv):
            be.write_bf16(kc_dram + kvh * kv_stride, k_fa[kvh, :pos, :])
            be.write_bf16(vc_dram + kvh * kv_stride, v_fa[kvh, :pos, :])
        res = be.execute(prog_fa_bytes, dram_ptr)
        return be.read_bf16(out_dram, (n_h, hd)), res

    out_fa_sim, res_fa_sim = _run_fa(SimBackend(dram_mb=dram_mb_fa, cfg=RTL_EXACT_CFG))
    out_fa_rtl, res_fa_rtl = _run_fa(VerilatorAXIBackend(axi_bin, dram_mb=dram_mb_fa, cfg=RTL_EXACT_CFG))
    _assert_calibrated("FlashAttn-512-hd128", out_fa_sim, res_fa_sim, out_fa_rtl, res_fa_rtl)

    # 3c. Real Qwen/Qwen3.5-2B 2-layer hybrid (if cached)
    qwen_snap = resolve_model_path("Qwen/Qwen3.5-2B", missing_ok=True)
    if qwen_snap is not None:
        store_q = SafetensorsStore.open(qwen_snap)
        m_sim = CompiledHybridModel(
            store_q, backend=SimBackend(dram_mb=256, cfg=RTL_EXACT_CFG),
            n_layers=2, linear_fmt="mx4", gate_fmt="mx8", include_lm_head=False, max_ctx=16
        )
        m_rtl = CompiledHybridModel(
            store_q, backend=VerilatorAXIBackend(axi_bin, dram_mb=256, cfg=RTL_EXACT_CFG),
            n_layers=2, linear_fmt="mx4", gate_fmt="mx8", include_lm_head=False, max_ctx=16
        )
        out_q_sim, res_q_sim = m_sim.decode_step(760, 0)
        out_q_rtl, res_q_rtl = m_rtl.decode_step(760, 0)
        _assert_calibrated("Qwen3.5-2B-2L", out_q_sim, res_q_sim, out_q_rtl, res_q_rtl)

    # 3d. Real SmolLM-135M layer 0 (if cached)
    smol_snap = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if smol_snap is not None:
        store_s = SafetensorsStore.open(smol_snap)
        c_sim = CompiledTransformer(
            store_s, backend=SimBackend(dram_mb=128, cfg=RTL_EXACT_CFG),
            n_layers=1, linear_fmt="mx4", head_fmt="mx8", max_ctx=16, n_tile=256
        )
        c_rtl = CompiledTransformer(
            store_s, backend=VerilatorAXIBackend(axi_bin, dram_mb=128, cfg=RTL_EXACT_CFG),
            n_layers=1, linear_fmt="mx4", head_fmt="mx8", max_ctx=16, n_tile=256
        )
        out_s_sim, res_s_sim = c_sim.run_token_exec(504, 0)
        out_s_rtl, res_s_rtl = c_rtl.run_token_exec(504, 0)
        _assert_calibrated("SmolLM-135M-1L", out_s_sim, res_s_sim, out_s_rtl, res_s_rtl)


def test_vel28_slice2_core_cli_regressions() -> None:
    """VEL-28 Slice 2: quant, weights (HF_HUB_CACHE/GGUF validation), and CLI guard regressions."""
    import subprocess
    import sys
    from velta.__main__ import build_parser
    from velta.weights import _gguf_nbytes

    # 1. quant.py: unpack_blocks validation + quantize() non-finite rejection
    for bad_call in (
        lambda: unpack_blocks(b"\x00" * 64, "fp8", (1, 32)),
        lambda: unpack_blocks(b"\x00" * 64, "mx4", (1, 30)),
        lambda: unpack_blocks(b"\x00" * 64, "mx8", ()),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError from unpack_blocks")
        except ValueError:
            pass

    for fmt in ("mx4", "int4", "mx8", "int8", "bf16"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            a = np.zeros((1, 32), dtype=np.float32)
            a[0, 5] = bad_val
            try:
                quantize(a, fmt)
                raise AssertionError(f"Expected ValueError from quantize({bad_val}, {fmt!r})")
            except ValueError:
                pass

    # 2. weights.py: HF_HUB_CACHE / HF_HOME resolution, Q4_0/Q8_0 % 32 check, general.alignment > 0 check
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        snap_dir = tdp / "models--FakeOrg--FakeModel" / "snapshots" / "rev1"
        snap_dir.mkdir(parents=True)
        old_hub = os.environ.get("HF_HUB_CACHE")
        old_home = os.environ.get("HF_HOME")
        try:
            os.environ["HF_HUB_CACHE"] = str(tdp)
            os.environ.pop("HF_HOME", None)
            assert resolve_model_path("FakeOrg/FakeModel") == snap_dir

            os.environ.pop("HF_HUB_CACHE", None)
            hf_home = tdp / "hf_home_root"
            snap2 = hf_home / "hub" / "models--FakeOrg--HomeModel" / "snapshots" / "rev2"
            snap2.mkdir(parents=True)
            os.environ["HF_HOME"] = str(hf_home)
            assert resolve_model_path("FakeOrg/HomeModel") == snap2
        finally:
            if old_hub is not None:
                os.environ["HF_HUB_CACHE"] = old_hub
            else:
                os.environ.pop("HF_HUB_CACHE", None)
            if old_home is not None:
                os.environ["HF_HOME"] = old_home
            else:
                os.environ.pop("HF_HOME", None)

        for gtype in (2, 8):
            try:
                _gguf_nbytes(gtype, 30)
                raise AssertionError(f"Expected ValueError for GGUF type {gtype} numel=30")
            except ValueError:
                pass

        bad_gguf = tdp / "bad_align.gguf"
        k_bytes = b"general.alignment"
        bad_gguf.write_bytes(
            b"GGUF"
            + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(k_bytes)) + k_bytes
            + struct.pack("<II", 4, 0)
        )
        try:
            GGUFStore.open(bad_gguf)
            raise AssertionError("Expected ValueError for general.alignment=0")
        except ValueError:
            pass

        # 3. CLI: --tokens -1, --layers 0, missing GGUF sibling tokenizer, empty prompt, int4/int8 choices
        ap = build_parser()
        for sub in ("profile", "sanitize", "verify"):
            for fmt in ("int4", "int8"):
                ns = ap.parse_args([sub, "--target", "dit", "--fmt", fmt])
                assert ns.fmt == fmt

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        r_neg = subprocess.run(
            [sys.executable, "-m", "velta", "run", "--model", str(tdp), "--tokens", "-1"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_neg.returncode == 2 and "--tokens" in r_neg.stderr

        r_lay = subprocess.run(
            [sys.executable, "-m", "velta", "run", "--model", str(tdp), "--layers", "0"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_lay.returncode == 2 and "--layers" in r_lay.stderr

        # Standalone GGUF missing sibling tokenizer reports clear error
        solo_gguf = tdp / "solo.gguf"
        solo_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
        r_gg = subprocess.run(
            [sys.executable, "-m", "velta", "run", "--model", str(solo_gguf), "--tokens", "1"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_gg.returncode != 0
        if r_gg.returncode == 2:
            assert "sibling tokenizer" in r_gg.stderr

        # Empty prompt rejected when cached SmolLM-135M + transformers are available
        smol = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
        if smol is not None:
            r_emp = subprocess.run(
                [sys.executable, "-m", "velta", "run", "--model", str(smol), "--prompt", "", "--tokens", "1", "--layers", "1"],
                capture_output=True, text=True, check=False, env=env,
            )
            assert r_emp.returncode == 2 and "0 tokens" in r_emp.stderr



def test_flash_attn_prefill_bkv_override_autosizing() -> None:
    """Verify flash_attn_prefill_tile_sizes and alloc_flash_attn_prefill_sram b_kv override auto-sizing."""
    from velta.schedule import alloc_flash_attn_prefill_sram, flash_attn_prefill_tile_sizes

    cfg = TileConfig(name="fa-prefill-128k", sram_kb=128, sram_banks=8)  # 16 KB/bank
    bq_small, bkv_small = flash_attn_prefill_tile_sizes(cfg, hd=64, max_sq=64, b_kv=16)
    bq_large, bkv_large = flash_attn_prefill_tile_sizes(cfg, hd=64, max_sq=64, b_kv=60)
    assert bkv_small == 16 and bkv_large == 60
    assert bq_small >= bq_large >= 1

    sram = SRAMPlan.for_cfg(cfg)
    fa = alloc_flash_attn_prefill_sram(sram, cfg, hd=64, max_sq=64, b_q=None, b_kv=60)
    assert fa.b_kv == 60 and fa.b_q == bq_large
    assert sram._cursor <= cfg.sram_bank_bytes - 64

    try:
        flash_attn_prefill_tile_sizes(cfg, hd=64, max_sq=16, b_kv=0)
        raise AssertionError("Expected ValueError for b_kv=0")
    except ValueError:
        pass
    try:
        flash_attn_prefill_tile_sizes(cfg, hd=64, max_sq=16, b_kv=128)
        raise AssertionError("Expected MemoryError when custom b_kv overflows bank guard")
    except MemoryError:
        pass

def test_sim_dma_conflict_bounds_isa_quant_and_weights_safety() -> None:
    """Verify non-monotonic DMA conflict tracking, TileSim OOB reads, ISA field bounds, quant extremes, and weight EOF."""
    import warnings

    # 1. Non-monotonic DMA window bank-conflict detection:
    #    VEC #1 occupies VEC engine [0..long]; DMA_LOAD on bank 0 runs [1..short];
    #    VEC #2 on bank 2 waits for VEC #1 (c_start = long > d_e); MATMUL on bank 0
    #    starts earlier at _issue_cyc = 3 < d_e and MUST collide with the live DMA window!
    cfg = EDGE_LPDDR5X_CFG
    bank = cfg.sram_bank_bytes
    sim = TileSim(dram_mb=1, cfg=cfg)
    prog = encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=3 * bank, src0=2 * bank, dim0=16, dim1=1024),
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=4096),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=4 * bank, src0=2 * bank, dim0=1, dim1=128),
        Inst(op=Op.MATMUL_BF16, dst=5 * bank, src0=0, src1=bank, dim0=4, dim1=32, dim2=32),
        Inst(op=Op.HALT),
    ])
    st = sim.run(prog)
    assert st.bank_conflicts >= 1, f"Missed bank conflict across non-monotonic VEC/MATMUL start: {st}"
    assert st.bank_conflict_stall_cycles > 0

    # 2. TileSim read helpers raise IndexError on OOB (matching write helpers)
    for bad_read in (
        lambda: sim.dram_read_bf16(-2, (4,)),
        lambda: sim.dram_read_bf16(len(sim.dram) - 2, (4,)),
        lambda: sim.sram_read_bf16(-2, (4,)),
        lambda: sim.sram_read_bf16(len(sim.sram) - 2, (4,)),
        lambda: sim.sram_read_fp32(-4, (4,)),
        lambda: sim.sram_read_fp32(len(sim.sram) - 4, (4,)),
    ):
        try:
            bad_read()
            raise AssertionError("Expected IndexError on TileSim OOB read")
        except IndexError:
            pass

    # 3. Inst.encode() rejects negative and overflowing fields for Format A & Format B
    bad_insts = (
        Inst(op=Op.DMA_LOAD, flags=-1),
        Inst(op=Op.DMA_LOAD, flags=0x10),
        Inst(op=Op.DMA_LOAD, slot=-1),
        Inst(op=Op.DMA_LOAD, slot=0x10),
        Inst(op=Op.DMA_LOAD, fmt=-1),
        Inst(op=Op.DMA_LOAD, fmt=0x10),
        Inst(op=Op.DMA_LOAD, sram_addr=-1),
        Inst(op=Op.DMA_LOAD, sram_addr=0x1000000),
        Inst(op=Op.DMA_LOAD, dram_addr=-1),
        Inst(op=Op.DMA_LOAD, dram_addr=1 << 40),
        Inst(op=Op.DMA_LOAD, size=-1),
        Inst(op=Op.DMA_LOAD, size=0x1000000),
        Inst(op=Op.DMA_LOAD, stride=-1),
        Inst(op=Op.DMA_LOAD, stride=0x1000000),
        Inst(op=Op.VEC_ELEMWISE, flags=0x10),
        Inst(op=Op.VEC_ELEMWISE, subop=-1),
        Inst(op=Op.VEC_ELEMWISE, subop=0x100),
        Inst(op=Op.VEC_ELEMWISE, dst=-1),
        Inst(op=Op.VEC_ELEMWISE, dst=0x1000000),
        Inst(op=Op.VEC_ELEMWISE, src0=0x1000000),
        Inst(op=Op.VEC_ELEMWISE, src1=-1),
        Inst(op=Op.MATMUL_BF16, dim0=0x10000),
        Inst(op=Op.MATMUL_BF16, dim1=0x1000),
        Inst(op=Op.MATMUL_BF16, dim2=-1),
    )
    for bad in bad_insts:
        try:
            bad.encode()
            raise AssertionError(f"Expected ValueError encoding out-of-range {bad}")
        except ValueError:
            pass
    for bad_ty in (Inst(op=Op.DMA_LOAD, size=True), Inst(op=Op.VEC_ELEMWISE, dst=1.5)):  # type: ignore[arg-type]
        try:
            bad_ty.encode()
            raise AssertionError(f"Expected TypeError encoding non-int {bad_ty}")
        except TypeError:
            pass
    assert Inst.decode(Inst(op=Op.DMA_LOAD, size=np.int64(64), sram_addr=np.uint32(128)).encode()).size == 64  # type: ignore[arg-type]

    # 4. Quantizer FP16 scale clamp (no inf/NaN on large int4/int8), FP32 subnormal mx4/mx8, bf16 padded unpack
    big = np.zeros((2, 32), dtype=np.float32)
    big[0, 0], big[0, 1], big[1, 0] = 1e6, -1e6, 1e12
    for fmt in ("int4", "int8"):
        qt = quantize(big, fmt)
        assert qt.scales is not None and np.all(np.isfinite(qt.scales)), f"{fmt} scale overflowed: {qt.scales}"
        dq = dequantize(qt)
        assert np.all(np.isfinite(dq)), f"{fmt} dequantize produced NaN/Inf on large finite input"
        assert dq[0, 2] == 0.0

    sub = np.zeros((1, 32), dtype=np.float32)
    sub[0, 0] = np.float32(1e-44)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fmt in ("mx4", "mx8"):
            dq_sub = dequantize(quantize(sub, fmt))
            assert np.all(np.isfinite(dq_sub)), f"{fmt} subnormal produced NaN/Inf"
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)], f"Unexpected RuntimeWarning: {caught}"

    bf_arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    bf_raw = pack_blocks(quantize(bf_arr, "bf16")) + b"\x00" * 16
    bf_unpacked = unpack_blocks(bf_raw, "bf16", (3, 4))
    assert np.array_equal(dequantize(bf_unpacked), bf16_round(bf_arr))

    # 5. GGUFStore.__contains__ and truncated safetensors/GGUF EOFError
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        t_name = b"w"
        gguf_hdr = (
            b"GGUF"
            + struct.pack("<IQQ", 3, 1, 0)
            + struct.pack("<Q", len(t_name)) + t_name
            + struct.pack("<IQ", 1, 4)
            + struct.pack("<IQ", 0, 0)
        )
        pad = (-len(gguf_hdr)) % 32
        gguf_ok = tdp / "ok.gguf"
        gguf_ok.write_bytes(gguf_hdr + b"\x00" * pad + np.arange(4, dtype="<f4").tobytes())
        gs = GGUFStore.open(gguf_ok)
        assert "w" in gs and "missing" not in gs
        assert np.array_equal(gs.load("w"), np.arange(4, dtype=np.float32))

        gguf_trunc = tdp / "trunc.gguf"
        gguf_trunc.write_bytes(gguf_hdr + b"\x00" * pad + b"\x00" * 4)
        gs_t = GGUFStore.open(gguf_trunc)
        try:
            gs_t.load("w")
            raise AssertionError("Expected EOFError on truncated GGUF tensor")
        except EOFError:
            pass

        st_hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
        st_trunc = tdp / "trunc.safetensors"
        st_trunc.write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + b"\x00" * 4)
        ss_t = SafetensorsStore.open(st_trunc)
        try:
            ss_t.load("w")
            raise AssertionError("Expected EOFError on truncated safetensors tensor")
        except EOFError:
            pass

        st_inv_hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [16, 8]}}).encode("utf-8")
        st_inv = tdp / "inv.safetensors"
        st_inv.write_bytes(struct.pack("<Q", len(st_inv_hdr)) + st_inv_hdr + b"\x00" * 32)
        ss_inv = SafetensorsStore.open(st_inv)
        try:
            ss_inv.load("w")
            raise AssertionError("Expected ValueError on inverted safetensors data_offsets")
        except ValueError:
            pass

    # 6. VLA pipeline invalid arg validation
    from bench.vla_pipeline import run_vla_benchmark

    for bad_call in (lambda: run_vla_benchmark(n_layers=0, frames=1), lambda: run_vla_benchmark(n_layers=1, frames=0)):
        try:
            bad_call()
            raise AssertionError("Expected ValueError for non-positive VLA args")
        except ValueError:
            pass


TESTS = (
    test_package_metadata,
    test_isa_spec_present,
    test_bf16_round_to_nearest_even,
    test_quant_pack_sizes_and_zeros,
    test_mx4_exact_grid_roundtrip,
    test_quant_accuracy_and_matmul_golden,
    test_roofline_analytical_invariants,
    test_quant_sweep_torch_parity,
    test_isa_binary_roundtrip,
    test_quant_block_pack_roundtrip,
    test_safetensors_and_gguf_loaders,
    test_sim_dma_state_pool_and_loop,
    test_cosim_bundle_export_and_verify,
    test_vla_robotics_pipeline_determinism,
    test_runtime_and_cli_bounds_checks,
    test_tiled_flash_attention_4k_ctx_1mb_sram,
    test_fp32_deltanet_state_and_pytorch_parity,
    test_rtl_exact_calibration_and_bank_conflict_stalls,
    test_vel28_slice2_core_cli_regressions,
    test_flash_attn_prefill_bkv_override_autosizing,
    test_sim_dma_conflict_bounds_isa_quant_and_weights_safety,
)
