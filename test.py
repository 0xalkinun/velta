"""Fast end-to-end regression suite for Velta."""

from pathlib import Path
import numpy as np
import velta
from bench.roofline import DEVICES, MODELS, eval_decode, eval_tile_sram_budget
from velta.isa import FmtCode, Inst, Op, VecOp, decode_program, encode_program, wait_comp, wait_dma
from velta.quant import (
    BLOCK_NBYTES,
    pack_blocks,
    unpack_blocks,
    BITS_PER_ELEM,
    FP4_E2M1_LUT,
    GROUP_SIZE,
    bf16_bits_to_fp32,
    bf16_round,
    dequantize,
    fp32_to_bf16_bits,
    matmul_golden,
    quantize,
)


ROOT = Path(__file__).resolve().parent


def test_package_metadata() -> None:
    assert velta.__version__ == "0.1.0"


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


def main() -> None:
    tests = [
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
    ]
    for fn in tests:
        fn()
    print(f"OK ({len(tests)} tests passed)")


if __name__ == "__main__":
    main()
