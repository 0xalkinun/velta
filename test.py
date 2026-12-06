"""Fast end-to-end regression suite for Velta."""

import json
import math
from pathlib import Path
import struct
import tempfile
import numpy as np
import velta
from bench.roofline import DEVICES, MODELS, eval_decode, eval_tile_sram_budget
from velta.ir import CANONICAL_OPS, FUSED_OPS, GGUFStore, IRGraph, SafetensorsStore
from velta.compiler import compile_graph, pass_allocate_sram, pass_fuse_and_quantize, verify_program_zero_bank_conflicts
from velta.mesh import MeshConfig, run_sharded_swiglu_mlp
from velta.isa import (
    FmtCode,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_TRANSPOSE_B,
    Op,
    PoolOp,
    ReduceOp,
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
from velta.compile import (
    CompiledTransformer,
    DoubleBufferScheduler,
    SRAMPlan,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
    flash_attn_tile_size,
    compile_hybrid_shortconv_block,
    compile_paged_kv_attention,
    compile_tiled_gemm,
    compile_conv2d_im2col,
    compile_dit_adaln_mlp_block,
    compile_sparse_moe_block,
    compile_vision_mlp_and_pool,
)
import velta.runtime as velta_runtime
from velta.runtime import (
    DRAM_ADDR_LIMIT,
    FPGAMmioBackend,
    IMEM_MAX_INSTS,
    PROG_LEN_MAX,
    REG_CYCLE_COUNT,
    REG_ICACHE_MISSES,
    REG_IMEM_W3,
    REG_PROG_BASE_HI,
    REG_PROG_BASE_LO,
    REG_PROG_LEN,
    REG_STATUS,
    SimBackend,
    VerilatorAXIBackend,
)
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, RTL_EXACT_CFG, TileConfig, TileSim, export_cosim_bundle, verify_cosim_bundle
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


def _build_smollm_layer_ir(store: SafetensorsStore, layer_idx: int = 0, *, pos: int = 3, max_ctx: int = 8) -> IRGraph:
    cfg = store.config
    pfx = f"model.layers.{layer_idx}"
    d = int(cfg["hidden_size"])
    n_h = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_h))
    hd = int(cfg.get("head_dim", d // n_h))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    g = IRGraph(f"transformer_layer_{layer_idx}")
    x = g.input("x", (1, d))
    n1_w = g.weight("input_layernorm.weight", store.load(f"{pfx}.input_layernorm.weight"))
    n2_w = g.weight("post_attention_layernorm.weight", store.load(f"{pfx}.post_attention_layernorm.weight"))
    projs = {}
    for short, sub in (
        ("q_proj", "self_attn.q_proj"), ("k_proj", "self_attn.k_proj"),
        ("v_proj", "self_attn.v_proj"), ("o_proj", "self_attn.o_proj"),
        ("gate_proj", "mlp.gate_proj"), ("up_proj", "mlp.up_proj"), ("down_proj", "mlp.down_proj"),
    ):
        projs[short] = g.weight(short, store.load(f"{pfx}.{sub}.weight"))

    inv_freq = 1.0 / (rope_theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    angles = pos * inv_freq
    rope_cs = g.const("rope_cs", np.stack([np.cos(angles), np.sin(angles)], axis=0))
    k_cache = g.state("k_cache", (n_kv, max_ctx, hd), dtype="bf16")
    v_cache = g.state("v_cache", (n_kv, hd, max_ctx), dtype="bf16")

    h1 = g.rmsnorm(x, n1_w, eps=eps)
    q = g.rope(g.view(g.linear(h1, projs["q_proj"]), (n_h, hd)), rope_cs)
    k = g.rope(g.view(g.linear(h1, projs["k_proj"]), (n_kv, hd)), rope_cs)
    v = g.view(g.linear(h1, projs["v_proj"]), (n_kv, hd))
    attn = g.flash_attn(q, k, v, k_cache, v_cache, n_heads=n_h, n_kv_heads=n_kv, head_dim=hd, pos=pos, max_ctx=max_ctx)
    o = g.linear(g.view(attn, (1, d)), projs["o_proj"])
    x1 = g.add(x, o)
    h2 = g.rmsnorm(x1, n2_w, eps=eps)
    gate = g.silu(g.linear(h2, projs["gate_proj"]))
    up = g.linear(h2, projs["up_proj"])
    mlp = g.linear(g.mul(gate, up), projs["down_proj"])
    y = g.add(x1, mlp)
    g.mark_output(y)
    return g


def test_real_cached_safetensors_ir() -> None:
    # Opportunistically verify against real cached SmolLM-135M weights if present on host.
    hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    if not hub.exists():
        return
    snaps = sorted(hub.iterdir())
    if not snaps:
        return
    store = SafetensorsStore.open(snaps[0])
    g = _build_smollm_layer_ir(store, layer_idx=0)
    g.validate_ssa()
    assert int(store.config["hidden_size"]) == 576
    assert len(g.nodes) >= 16
    fg = pass_fuse_and_quantize(g, linear_fmt="mx4")
    fg.validate_ssa()
    assert fg.data["q_proj"].fmt == "mx4"
    assert any(n.op == "fused_swiglu" for n in fg.nodes)
    cg = compile_graph(g, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx4")
    assert cg.bank_proof.verified and cg.dram_used > 0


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


def test_sim_full_real_transformer_layer_bit_exact() -> None:
    """Week-2 exit gate: full real Transformer layer via 16-opcode binary ISA -> TileSim, bit-exact."""
    hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    assert hub.exists(), "Expected cached SmolLM-135M snapshot for real-weight layer verification"
    snap = sorted(hub.iterdir())[0]
    store = SafetensorsStore.open(snap)
    cfg = store.config
    ir_g = _build_smollm_layer_ir(store, layer_idx=0, pos=3, max_ctx=4)
    ir_g.validate_ssa()
    fg = pass_fuse_and_quantize(ir_g, linear_fmt="mx4")
    weights = fg.data

    d = int(cfg["hidden_size"])               # 576
    n_h = int(cfg["num_attention_heads"])     # 9
    n_kv = int(cfg.get("num_key_value_heads", n_h))  # 3
    hd = int(cfg.get("head_dim", d // n_h))   # 64
    kv_dim = n_kv * hd                        # 192
    inter = weights["gate_proj"].shape[0]     # 1536
    eps_pow = 5                               # 1e-5
    eps = 10.0 ** (-eps_pow)

    rng = np.random.default_rng(2026)
    x = bf16_round((rng.standard_normal((1, d)) * 0.5).astype(np.float32))
    # Single-token decode with a 4-token KV cache (3 cached + 1 current = 4 total)
    seq_len = 4
    pos = seq_len - 1
    k_cache_prev = bf16_round((rng.standard_normal((n_kv, seq_len - 1, hd)) * 0.3).astype(np.float32))
    v_cache_prev = bf16_round((rng.standard_normal((n_kv, seq_len - 1, hd)) * 0.3).astype(np.float32))

    # Precompute RoPE [cos, sin] for current pos
    inv_freq = 1.0 / (float(cfg.get("rope_theta", 10000.0)) ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    angles = pos * inv_freq
    rope_cs = bf16_round(np.stack([np.cos(angles), np.sin(angles)], axis=0))
    inv_sqrt_hd = bf16_round(np.array([1.0 / np.sqrt(hd)], dtype=np.float32))

    # --- Place weights + inputs in DRAM ---
    sim = TileSim(dram_mb=16, sram_kb=4096)
    dram_ptr = 0
    def alloc_dram_bytes(n: int) -> int:
        nonlocal dram_ptr
        addr = dram_ptr
        dram_ptr = (dram_ptr + n + 63) & ~63
        return addr

    x_dram = alloc_dram_bytes(d * 2)
    sim.dram_write_bf16(x_dram, x)
    y_dram = alloc_dram_bytes(d * 2)

    w_dram: dict[str, tuple[int, int]] = {}
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        raw = pack_blocks(weights[k])
        addr = alloc_dram_bytes(len(raw))
        sim.dram_write(addr, raw)
        w_dram[k] = (addr, len(raw))

    # Small norms, RoPE table, and scale placed in DRAM and DMA-loaded into SRAM
    norm1_dram = alloc_dram_bytes(d * 2); sim.dram_write_bf16(norm1_dram, weights["input_layernorm.weight"])
    norm2_dram = alloc_dram_bytes(d * 2); sim.dram_write_bf16(norm2_dram, weights["post_attention_layernorm.weight"])
    rope_dram = alloc_dram_bytes(rope_cs.size * 2); sim.dram_write_bf16(rope_dram, rope_cs)
    scale_dram = alloc_dram_bytes(2); sim.dram_write_bf16(scale_dram, inv_sqrt_hd)

    # --- Static SRAM scratchpad map ---
    S_X      = 0x00000
    S_HNORM  = 0x01000
    S_NORM1  = 0x02000
    S_NORM2  = 0x03000
    S_ROPE   = 0x04000
    S_SCALE  = 0x04200
    S_Q      = 0x05000
    S_K      = 0x06000
    S_V      = 0x07000
    S_ATTN   = 0x08000
    S_OOUT   = 0x09000
    S_X1     = 0x0A000
    S_H2     = 0x0B000
    S_GATE   = 0x0C000
    S_UP     = 0x0E000
    S_MID    = 0x10000
    S_MLPOUT = 0x12000
    S_Y      = 0x13000
    S_KCACHE = 0x20000  # [n_kv, seq_len, hd] BF16 (resident KV slice for attention)
    S_VCACHE = 0x30000  # [n_kv, seq_len, hd] BF16 (transposed [n_kv, hd, seq_len] for MATMUL_BF16)
    S_SCORES = 0x40000
    S_WBUF   = 0x100000 # 1 MB+ weight streaming buffer in SRAM

    # Seed previous KV cache entries in SRAM (for pos 0..seq_len-2)
    for h_kv in range(n_kv):
        sim.sram_write_bf16(S_KCACHE + h_kv * seq_len * hd * 2, k_cache_prev[h_kv])
        # V stored per head as [hd, seq_len] for direct MATMUL_BF16(probs[1, L], V_T[hd, L]^T)
        v_t = np.zeros((hd, seq_len), dtype=np.float32)
        v_t[:, : seq_len - 1] = v_cache_prev[h_kv].T
        sim.sram_write_bf16(S_VCACHE + h_kv * hd * seq_len * 2, v_t)

    # --- Emit pure 16-opcode ISA program (ZERO host CPU ops) ---
    prog: list[Inst] = [
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.BF16, sram_addr=S_X, dram_addr=x_dram, size=d * 2),
        Inst(op=Op.DMA_LOAD, slot=1, fmt=FmtCode.BF16, sram_addr=S_NORM1, dram_addr=norm1_dram, size=d * 2),
        Inst(op=Op.DMA_LOAD, slot=2, fmt=FmtCode.BF16, sram_addr=S_NORM2, dram_addr=norm2_dram, size=d * 2),
        Inst(op=Op.DMA_LOAD, slot=3, fmt=FmtCode.BF16, sram_addr=S_ROPE, dram_addr=rope_dram, size=rope_cs.size * 2),
        wait_dma(0xF),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.BF16, sram_addr=S_SCALE, dram_addr=scale_dram, size=2),
        wait_dma(0x1),
        # RMSNorm 1
        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=S_HNORM, src0=S_X, src1=S_NORM1, dim0=1, dim1=d, dim2=eps_pow),
        # Q, K, V projections (MX4)
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["q_proj"][0], size=w_dram["q_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_Q, src0=S_HNORM, src1=S_WBUF, dim0=1, dim1=d, dim2=d),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["k_proj"][0], size=w_dram["k_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_K, src0=S_HNORM, src1=S_WBUF, dim0=1, dim1=kv_dim, dim2=d),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["v_proj"][0], size=w_dram["v_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_V, src0=S_HNORM, src1=S_WBUF, dim0=1, dim1=kv_dim, dim2=d),
        # RoPE on Q and K
        Inst(op=Op.ROPE, dst=S_Q, src0=S_Q, src1=S_ROPE, dim0=n_h, dim1=hd, dim2=pos),
        Inst(op=Op.ROPE, dst=S_K, src0=S_K, src1=S_ROPE, dim0=n_kv, dim1=hd, dim2=pos),
    ]
    # Append new K and V into resident KV cache slots using VEC COPY
    for h_kv in range(n_kv):
        k_dst = S_KCACHE + (h_kv * seq_len + pos) * hd * 2
        prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=k_dst, src0=S_K + h_kv * hd * 2, dim0=1, dim1=hd))
    # GQA Attention over all heads (using K_cache and V_cache_T in SRAM; for pos=3, copy new V via strided writes)
    # Write new V into V_T[:, pos] via DMA_STORE -> DMA_LOAD_2D or exact 1-elem copies (kept in ISA!)
    for h_kv in range(n_kv):
        for j in range(hd):
            v_src = S_V + (h_kv * hd + j) * 2
            v_dst = S_VCACHE + (h_kv * hd * seq_len + j * seq_len + pos) * 2
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=v_dst, src0=v_src, dim0=1, dim1=1))
    group = n_h // n_kv
    for h in range(n_h):
        h_kv = h // group
        q_addr = S_Q + h * hd * 2
        kc_addr = S_KCACHE + h_kv * seq_len * hd * 2
        vc_addr = S_VCACHE + h_kv * hd * seq_len * 2
        out_addr = S_ATTN + h * hd * 2
        prog.extend([
            Inst(op=Op.MATMUL_BF16, dst=S_SCORES, src0=q_addr, src1=kc_addr, dim0=1, dim1=seq_len, dim2=hd),
            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=S_SCORES, src0=S_SCORES, src1=S_SCALE, dim0=1, dim1=seq_len),
            Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=S_SCORES, src0=S_SCORES, dim0=1, dim1=seq_len),
            Inst(op=Op.MATMUL_BF16, dst=out_addr, src0=S_SCORES, src1=vc_addr, dim0=1, dim1=hd, dim2=seq_len),
        ])
    # O_proj + Residual + RMSNorm2 + SwiGLU MLP + Residual + DMA_STORE + HALT
    prog.extend([
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["o_proj"][0], size=w_dram["o_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_OOUT, src0=S_ATTN, src1=S_WBUF, dim0=1, dim1=d, dim2=d),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=S_X1, src0=S_X, src1=S_OOUT, dim0=1, dim1=d),
        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=S_H2, src0=S_X1, src1=S_NORM2, dim0=1, dim1=d, dim2=eps_pow),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["gate_proj"][0], size=w_dram["gate_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_GATE, src0=S_H2, src1=S_WBUF, dim0=1, dim1=inter, dim2=d),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["up_proj"][0], size=w_dram["up_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_UP, src0=S_H2, src1=S_WBUF, dim0=1, dim1=inter, dim2=d),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=S_GATE, src0=S_GATE, dim0=1, dim1=inter),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=S_MID, src0=S_GATE, src1=S_UP, dim0=1, dim1=inter),
        Inst(op=Op.DMA_LOAD, slot=0, fmt=FmtCode.MX4, sram_addr=S_WBUF, dram_addr=w_dram["down_proj"][0], size=w_dram["down_proj"][1]),
        wait_dma(0x1),
        Inst(op=Op.MATMUL_MX4, dst=S_MLPOUT, src0=S_MID, src1=S_WBUF, dim0=1, dim1=d, dim2=inter),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=S_Y, src0=S_X1, src1=S_MLPOUT, dim0=1, dim1=d),
        wait_comp(),
        Inst(op=Op.DMA_STORE, slot=0, sram_addr=S_Y, dram_addr=y_dram, size=d * 2),
        wait_dma(0x1),
        Inst(op=Op.HALT),
    ])

    stats = sim.run(encode_program(prog))
    y_sim = sim.dram_read_bf16(y_dram, (1, d))

    # --- Independent golden NumPy reference for the exact quantized layer ---
    def rmsnorm(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        return bf16_round(v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps) * bf16_round(w))

    def apply_rope(v: np.ndarray) -> np.ndarray:
        half = hd // 2
        return bf16_round(np.concatenate([v[:, :half] * rope_cs[0] - v[:, half:] * rope_cs[1], v[:, half:] * rope_cs[0] + v[:, :half] * rope_cs[1]], axis=-1))

    h1 = rmsnorm(x, weights["input_layernorm.weight"])
    q = apply_rope(matmul_golden(h1, weights["q_proj"]).reshape(n_h, hd))
    k = apply_rope(matmul_golden(h1, weights["k_proj"]).reshape(n_kv, hd))
    v = matmul_golden(h1, weights["v_proj"]).reshape(n_kv, hd)
    k_all = np.concatenate([k_cache_prev, k[:, None, :]], axis=1)
    v_all = np.concatenate([v_cache_prev, v[:, None, :]], axis=1)
    attn_heads = []
    for h in range(n_h):
        h_kv = h // group
        sc = bf16_round((q[h : h + 1] @ k_all[h_kv].T) * inv_sqrt_hd[0])
        sc = bf16_round(np.exp(sc - np.max(sc)) / np.sum(np.exp(sc - np.max(sc))))
        attn_heads.append(bf16_round(sc @ v_all[h_kv]))
    attn_cat = np.concatenate(attn_heads, axis=-1)
    x1 = bf16_round(x + matmul_golden(attn_cat, weights["o_proj"]))
    h2 = rmsnorm(x1, weights["post_attention_layernorm.weight"])
    gate = matmul_golden(h2, weights["gate_proj"])
    up = matmul_golden(h2, weights["up_proj"])
    silu = bf16_round(gate / (1.0 + np.exp(-gate)))
    mid = bf16_round(silu * up)
    y_ref = bf16_round(x1 + matmul_golden(mid, weights["down_proj"]))

    assert np.array_equal(y_sim, y_ref), f"NOT BIT-EXACT! max diff = {np.max(np.abs(y_sim - y_ref))}"
    assert stats.dma_bytes_read > 1_000_000 and stats.mac_ops > 3_000_000


def test_compile_tiled_gemm_prefill_bit_exact() -> None:
    """Verify dual-regime prefill GEMM (M=32, K=512 > k_tile=256) with K-accumulation and zero bank conflicts."""
    rng = np.random.default_rng(77)
    a = bf16_round((rng.standard_normal((32, 512)) * 0.3).astype(np.float32))
    w = (rng.standard_normal((256, 512)) * 0.05).astype(np.float32)
    w_q = quantize(w, "mx4")

    sim = TileSim(dram_mb=8, cfg=EDGE_LPDDR5X_CFG)
    prog, y_dram, _ = compile_tiled_gemm(sim=sim, a=a, w_q=w_q, m_tile=32, n_tile=128, k_tile=256)
    stats = sim.run(prog)
    y_got = sim.dram_read_bf16(y_dram, (32, 256))
    y_ref = matmul_golden(a, w_q, out_bf16=True)

    # K-tiling splits FP32 dot product into two partial sums -> allow <=1 ULP BF16 rounding
    cos = float(np.dot(y_got.ravel(), y_ref.ravel()) / (np.linalg.norm(y_got) * np.linalg.norm(y_ref)))
    assert cos > 0.99999, f"Prefill GEMM cosine {cos}"
    assert stats.bank_conflicts == 0, f"Unexpected bank conflicts: {stats.bank_conflicts}"
    assert stats.overlap_cycles > 0, "Expected non-zero DMA/MAC overlap in tiled GEMM"


def test_compile_full_real_model_decode_bw_gate() -> None:
    """Week-3 exit gate: full 30-layer real SmolLM-135M decode hits >80% DRAM BW, 0 conflicts, real tokens."""
    hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    if not hub.exists():
        return
    snap = sorted(hub.iterdir())[0]
    store = SafetensorsStore.open(snap)

    # Prompt: "The capital of France is" -> [504, 3575, 282, 4649, 314]; expect " Paris" (7042)
    prompt_ids = [504, 3575, 282, 4649, 314]
    cm = CompiledTransformer(store, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx4", head_fmt="mx8", max_ctx=16, n_tile=256)
    for pos, tid in enumerate(prompt_ids):
        logits, stats = cm.run_token(tid, pos)
    next_tok = int(np.argmax(logits))
    assert next_tok == 7042, f"Expected token 7042 (' Paris'), got {next_tok}"
    assert stats.dram_bw_util_pct >= 80.0, f"DRAM BW {stats.dram_bw_util_pct:.1f}% < 80%"
    assert stats.bank_conflicts == 0, f"Bank conflicts: {stats.bank_conflicts}"
    assert stats.overlap_cycles > 0

    # Verify determinism: same input on FPGA profile produces bit-exact identical logits and >80% BW
    cm_fpga = CompiledTransformer(store, cfg=FPGA_DDR4_CFG, linear_fmt="mx4", head_fmt="mx8", max_ctx=16, n_tile=256)
    for pos, tid in enumerate(prompt_ids):
        logits_fpga, stats_fpga = cm_fpga.run_token(tid, pos)
    assert np.array_equal(logits, logits_fpga), "Edge vs FPGA logits not bit-exact!"
    assert stats_fpga.dram_bw_util_pct >= 80.0, f"FPGA DRAM BW {stats_fpga.dram_bw_util_pct:.1f}% < 80%"
    assert stats_fpga.bank_conflicts == 0


def test_compile_paged_kv_gather_bit_exact() -> None:
    rng = np.random.default_rng(31)
    hd, num_pages = 64, 32
    q = bf16_round((rng.standard_normal((1, hd)) * 0.4).astype(np.float32))
    k_pool = bf16_round((rng.standard_normal((num_pages, hd)) * 0.3).astype(np.float32))
    v_pool = bf16_round((rng.standard_normal((num_pages, hd)) * 0.3).astype(np.float32))
    pages = np.array([17, 3, 29, 0, 11, 24], dtype=np.uint32)

    sim = TileSim(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    prog, out_dram, _ = compile_paged_kv_attention(sim=sim, q=q, k_pool=k_pool, v_pool=v_pool, page_indices=pages)
    stats = sim.run(prog)
    got = sim.dram_read_bf16(out_dram, (1, hd))

    # Golden reference
    k_g = k_pool[pages]
    v_g = v_pool[pages]
    sc = bf16_round((q @ k_g.T) * bf16_round(np.array([1.0 / np.sqrt(hd)], dtype=np.float32))[0])
    sc = bf16_round(np.exp(sc - np.max(sc)) / np.sum(np.exp(sc - np.max(sc))))
    ref = bf16_round(sc @ v_g)
    assert np.array_equal(got, ref), f"Paged KV gather mismatch: max={np.max(np.abs(got - ref))}"
    assert stats.bank_conflicts == 0


def test_compile_real_vision_and_hybrid_ssm_blocks() -> None:
    """Week-4 ISA completeness gate: real Qwen3.5-2B ViT vision (MX8+2D+Pool) & hybrid short-conv (MX4+CONV_STEP)."""
    hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if not hub.exists():
        return
    snap = sorted(hub.iterdir())[0]
    st = SafetensorsStore.open(snap)
    rng = np.random.default_rng(55)

    # 1. Real Vision block (model.visual.blocks.0.mlp.linear_fc1, first 512 out channels x 1024 in, M=16 patches)
    w_vis = st.load("model.visual.blocks.0.mlp.linear_fc1.weight")[:512, :]
    w_vis_q = quantize(w_vis, "mx8")
    patches = bf16_round((rng.standard_normal((16, 1024)) * 0.25).astype(np.float32))
    sim_v = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    prog_v, fc1_dram, pool_dram, _ = compile_vision_mlp_and_pool(sim=sim_v, patches=patches, w_fc1_q=w_vis_q, pool_k=2)
    stats_v = sim_v.run(prog_v)
    fc1_got = sim_v.dram_read_bf16(fc1_dram, (16, 512))
    pool_got = sim_v.dram_read_bf16(pool_dram, (8, 256))

    ref_lin = matmul_golden(patches, w_vis_q, out_bf16=True)
    ref_gelu = bf16_round(0.5 * ref_lin * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (ref_lin + 0.044715 * (ref_lin ** 3)))))
    ref_pool = bf16_round(ref_gelu.reshape(8, 2, 256, 2).mean(axis=(1, 3)))
    cos_v = float(np.dot(fc1_got.ravel(), ref_gelu.ravel()) / (np.linalg.norm(fc1_got) * np.linalg.norm(ref_gelu)))
    assert cos_v > 0.9999, f"Vision MX8+GELU cosine {cos_v}"
    cos_p = float(np.dot(pool_got.ravel(), ref_pool.ravel()) / (np.linalg.norm(pool_got) * np.linalg.norm(ref_pool)))
    assert cos_p > 0.9999, f"Vision AVGPOOL cosine {cos_p}"
    assert stats_v.bank_conflicts == 0 and stats_v.overlap_cycles > 0

    # 2. Real Hybrid Short-Conv block (Qwen3.5-2B layer 0: in_proj_z [2048,2048] + conv1d[:2048] + out_proj [2048,2048])
    norm_w = st.load("model.language_model.layers.0.input_layernorm.weight")
    in_q = quantize(st.load("model.language_model.layers.0.linear_attn.in_proj_z.weight"), "mx4")
    conv_w = st.load("model.language_model.layers.0.linear_attn.conv1d.weight")[:2048, 0, :]
    out_q = quantize(st.load("model.language_model.layers.0.linear_attn.out_proj.weight"), "mx4")
    x = bf16_round((rng.standard_normal((1, 2048)) * 0.3).astype(np.float32))

    sim_h = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    prog_h, y_dram, _ = compile_hybrid_shortconv_block(
        sim=sim_h, x=x, norm_w=norm_w, in_proj_q=in_q, conv_w=conv_w, out_proj_q=out_q, eps_pow=6
    )
    stats_h = sim_h.run(prog_h)
    y_got = sim_h.dram_read_bf16(y_dram, (1, 2048))

    # Golden reference matching exact n_tile=256 reduction order (bit-exact!)
    w_in_raw = st.load("model.language_model.layers.0.linear_attn.in_proj_z.weight")
    w_out_raw = st.load("model.language_model.layers.0.linear_attn.out_proj.weight")
    def tiled_mm(a: np.ndarray, w_raw: np.ndarray, nt: int = 256) -> np.ndarray:
        return np.concatenate([matmul_golden(a, quantize(w_raw[i : i + nt], "mx4")) for i in range(0, w_raw.shape[0], nt)], axis=1)

    h1 = bf16_round(x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * bf16_round(norm_w))
    mid = tiled_mm(h1, w_in_raw)
    mid = bf16_round(mid * bf16_round(conv_w)[:, -1])
    mid = bf16_round(mid / (1.0 + np.exp(-mid)))
    y_ref = bf16_round(x + tiled_mm(mid, w_out_raw))
    assert np.array_equal(y_got, y_ref), f"Hybrid short-conv NOT BIT-EXACT: max={np.max(np.abs(y_got - y_ref))}"
    assert stats_h.dram_bw_util_pct >= 80.0, f"Hybrid short-conv DRAM BW {stats_h.dram_bw_util_pct:.1f}% < 80%"
    assert stats_h.bank_conflicts == 0


def test_cosim_bundle_export_and_verify() -> None:
    """Verify deterministic binary co-sim bundle contract for velta-rtl Verilator testbenches."""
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


def test_compile_yolo_conv2d_and_dit_adaln_bit_exact() -> None:
    rng = np.random.default_rng(2027)
    # 1. YOLO/CNN Conv2D 3x3 (H=6, W=6, Cin=4 -> Oh=4, Ow=4, Cout=16, MX8 via DMA_LOAD_2D im2col)
    x_img = bf16_round((rng.standard_normal((6, 6, 4)) * 0.5).astype(np.float32))
    w_conv = (rng.standard_normal((16, 3, 3, 4)) * 0.1).astype(np.float32)
    sim_c = TileSim(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    prog_c, y_c, _, (oh, ow, cout) = compile_conv2d_im2col(sim=sim_c, x_nhwc=x_img, w_conv=w_conv, fmt="mx8")
    stats_c = sim_c.run(prog_c)
    got_c = sim_c.dram_read_bf16(y_c, (oh * ow, cout))

    # Golden Conv2D reference
    k_raw = 3 * 3 * 4
    w_2d = np.zeros((16, 64), dtype=np.float32); w_2d[:, :k_raw] = w_conv.reshape(16, k_raw)
    w_q = quantize(w_2d, "mx8")
    im2col = np.zeros((oh * ow, 64), dtype=np.float32)
    for oy in range(oh):
        for ox in range(ow):
            im2col[oy * ow + ox, :k_raw] = x_img[oy : oy + 3, ox : ox + 3, :].ravel()
    ref_c = bf16_round(np.maximum(matmul_golden(im2col, w_q), 0.0))
    assert np.array_equal(got_c, ref_c), f"YOLO Conv2D mismatch: max={np.max(np.abs(got_c - ref_c))}"
    assert stats_c.bank_conflicts == 0

    # 2. DiT / World-Model AdaLN-Zero MLP block (M=16 latent tokens, d=64, h=128, MX8)
    tok = bf16_round((rng.standard_normal((16, 64)) * 0.4).astype(np.float32))
    nw = bf16_round((rng.standard_normal((64,)) * 0.2 + 1.0).astype(np.float32))
    sc = bf16_round((rng.standard_normal((1, 64)) * 0.2 + 1.0).astype(np.float32))
    sh = bf16_round((rng.standard_normal((1, 64)) * 0.1).astype(np.float32))
    gt = bf16_round((rng.standard_normal((1, 64)) * 0.3).astype(np.float32))
    w1_q = quantize((rng.standard_normal((128, 64)) * 0.1).astype(np.float32), "mx8")
    w2_q = quantize((rng.standard_normal((64, 128)) * 0.1).astype(np.float32), "mx8")

    sim_d = TileSim(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    prog_d, y_d, _ = compile_dit_adaln_mlp_block(
        sim=sim_d, tokens=tok, norm_w=nw, scale_mod=sc, shift_mod=sh, gate_mod=gt, w_fc1_q=w1_q, w_fc2_q=w2_q
    )
    stats_d = sim_d.run(prog_d)
    got_d = sim_d.dram_read_bf16(y_d, (16, 64))

    h = bf16_round(tok * (1.0 / np.sqrt(np.mean(tok * tok, axis=-1, keepdims=True) + 1e-6)) * nw)
    h = bf16_round(bf16_round(h * sc) + sh)
    mid = matmul_golden(h, w1_q)
    mid = bf16_round(0.5 * mid * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (mid + 0.044715 * (mid ** 3)))))
    out = bf16_round(tok + bf16_round(matmul_golden(mid, w2_q) * gt))
    assert np.array_equal(got_d, out), f"DiT AdaLN mismatch: max={np.max(np.abs(got_d - out))}"
    assert stats_d.bank_conflicts == 0 and stats_d.overlap_cycles > 0


def test_fpga_mmio_backend_and_gguf_compiled_decode() -> None:
    """Verify FPGAMmioBackend register map via mmap file + end-to-end GGUF CompiledTransformer."""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 1. Test FPGAMmioBackend mmap register offsets & IMEM loader
        ctrl_f = tdp / "ctrl.bin"
        dram_f = tdp / "dram.bin"
        ctrl_f.write_bytes(b"\x00" * 4096)
        dram_f.write_bytes(b"\x00" * 65536)
        fpga = FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536)
        try:
            # Pre-populate STATUS.halted=1 and CYCLE_COUNT=12345 to test execute() readback
            fpga._reg_w(REG_STATUS, 1)
            fpga._reg_w(REG_CYCLE_COUNT, 12345)
            payload = b"VeltaFPGA!!"
            fpga.write_dram(64, payload)
            assert fpga.read_dram(64, len(payload)) == payload
            prog = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.HALT)])
            res = fpga.execute(prog, 100)  # aligns to 128 (0x80)
            assert res.tag == "[fpga]" and res.cycles == 12345
            assert fpga.read_dram(128, len(prog)) == prog
            assert fpga._reg_r(REG_PROG_BASE_LO) == 128
            assert fpga._reg_r(REG_PROG_BASE_HI) == 0
            assert fpga._reg_r(REG_PROG_LEN) == 2
            assert fpga._reg_r(REG_ICACHE_MISSES) == 0

            # Verify DRAM overflow raises MemoryError
            try:
                fpga.execute(prog, 65536)
                raise AssertionError("Expected MemoryError on DRAM overflow")
            except MemoryError:
                pass

            # Verify legacy direct-IMEM load_program() sets REG_PROG_LEN=0 and enforces 4096 ceiling
            fpga.load_program(prog)
            assert fpga._reg_r(REG_PROG_LEN) == 0
            assert fpga._reg_r(REG_IMEM_W3) == struct.unpack("<I", prog[28:32])[0]
            try:
                fpga.load_program(b"\x00" * (4097 * 16))
                raise AssertionError("Expected ValueError on >4096 direct MMIO IMEM load")
            except ValueError:
                pass
        finally:
            fpga.close()

        # 2. Test end-to-end GGUF v3 -> CompiledTransformer -> SimBackend decode
        rng = np.random.default_rng(88)
        d, inter, vocab, nh, nkv = 64, 128, 32, 2, 2
        tensors = {
            "token_embd.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
            "output_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.attn_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.ffn_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.attn_q.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_k.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_v.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_output.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_gate.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_up.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_down.weight": (rng.standard_normal((d, inter)) * 0.1).astype(np.float32),
        }
        kv_meta = [
            ("general.architecture", 8, "llama"),
            ("general.alignment", 4, 32),
            ("llama.embedding_length", 4, d),
            ("llama.block_count", 4, 1),
            ("llama.attention.head_count", 4, nh),
            ("llama.attention.head_count_kv", 4, nkv),
            ("llama.feed_forward_length", 4, inter),
        ]
        gguf_f = tdp / "mini.gguf"
        raw_blobs: list[bytes] = []
        offsets: list[tuple[str, tuple[int, ...], int]] = []
        off = 0
        for name, arr in tensors.items():
            raw = arr.astype("<f4").tobytes()
            offsets.append((name, arr.shape, off))
            raw_blobs.append(raw)
            off += len(raw)
        with gguf_f.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_meta)))
            for k, vt, v in kv_meta:
                kb = k.encode("utf-8")
                f.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
                if vt == 8:
                    vb = v.encode("utf-8")
                    f.write(struct.pack("<Q", len(vb)) + vb)
                else:
                    f.write(struct.pack("<I", v))
            for name, shape, toff in offsets:
                nb = name.encode("utf-8")
                dims_rev = tuple(reversed(shape))
                f.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims_rev)))
                f.write(struct.pack(f"<{len(dims_rev)}Q", *dims_rev))
                f.write(struct.pack("<IQ", 0, toff))  # F32
            pad = (32 - (f.tell() % 32)) % 32
            f.write(b"\x00" * pad)
            for b in raw_blobs:
                f.write(b)

        gg = GGUFStore.open(gguf_f)
        cm_sim = CompiledTransformer(gg, backend=SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG), linear_fmt="mx4", head_fmt="mx8", max_ctx=8)
        logits_sim, res_sim = cm_sim.run_token_exec(3, pos=0)
        assert logits_sim.shape == (vocab,) and res_sim.tag == "[sim]" and res_sim.cycles > 0

        # 3. Opportunistically cross-check VerilatorAXIBackend bit-exact against SimBackend!
        axi_bin = ROOT.parent / "velta-rtl" / "obj_dir" / "Vvelta_axi_top"
        if axi_bin.exists():
            cm_rtl = CompiledTransformer(
                gg, backend=VerilatorAXIBackend(axi_bin, dram_mb=4, cfg=FPGA_DDR4_CFG), linear_fmt="mx4", head_fmt="mx8", max_ctx=8
            )
            logits_rtl, res_rtl = cm_rtl.run_token_exec(3, pos=0)
            assert res_rtl.tag == "[verilator-axi4]" and res_rtl.bank_conflicts == 0
            assert np.array_equal(logits_sim, logits_rtl), f"GGUF Sim vs Verilator-AXI4 mismatch: max={np.max(np.abs(logits_sim - logits_rtl))}"

            # 4. VEL-8: Verify VerilatorAXIBackend executes >5,000-inst streaming DRAM program bit-exact vs SimBackend!
            x_vec = bf16_round((rng.standard_normal((2, 8)) * 0.5).astype(np.float32))
            y_inc = bf16_round((rng.standard_normal((2, 8)) * 0.1).astype(np.float32))
            long_insts: list[Inst] = [
                Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0x00000, dram_addr=0x000, size=x_vec.size * 2),
                Inst(op=Op.DMA_LOAD, slot=1, sram_addr=0x20000, dram_addr=0x100, size=y_inc.size * 2),
                wait_dma(0x3),
            ]
            loop_entry = len(long_insts)
            long_insts.extend([
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=0x00000, src0=0x00000, src1=0x20000, dim0=2, dim1=8),
                wait_comp(),
            ])
            while len(long_insts) < 5120:
                long_insts.append(Inst(op=Op.WAIT, flags=0))
            long_insts.extend([
                Inst(op=Op.LOOP, dst=loop_entry, dim0=2),
                Inst(op=Op.DMA_STORE, slot=0, sram_addr=0x00000, dram_addr=0x200, size=x_vec.size * 2),
                wait_dma(0x1),
                Inst(op=Op.HALT),
            ])
            assert len(long_insts) > 5000
            long_prog = encode_program(long_insts)

            sb = SimBackend(dram_mb=2, cfg=FPGA_DDR4_CFG)
            sb.write_bf16(0x000, x_vec)
            sb.write_bf16(0x100, y_inc)
            sb.execute(long_prog, 0x400)
            got_sim_5k = sb.read_bf16(0x200, (2, 8))

            vb = VerilatorAXIBackend(axi_bin, dram_mb=2, cfg=FPGA_DDR4_CFG)
            vb.write_bf16(0x000, x_vec)
            vb.write_bf16(0x100, y_inc)
            res_5k = vb.execute(long_prog, 0x400)
            got_rtl_5k = vb.read_bf16(0x200, (2, 8))
            assert res_5k.tag == "[verilator-axi4]" and res_5k.bank_conflicts == 0
            assert np.array_equal(got_sim_5k, got_rtl_5k), (
                f"VEL-8 5k-inst Sim vs Verilator-AXI4 mismatch: max={np.max(np.abs(got_sim_5k - got_rtl_5k))}"
            )


def test_multitile_ring_noc_scaling_real_weights() -> None:
    """Verify 1 -> 2 -> 4 -> 8 tile tensor-parallel scaling & accuracy on real Qwen3.5-2B MLP."""
    hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if not hub.exists():
        return
    st = SafetensorsStore.open(sorted(hub.iterdir())[0])
    w_g = st.load("model.language_model.layers.0.mlp.gate_proj.weight") # [6144, 2048]
    w_u = st.load("model.language_model.layers.0.mlp.up_proj.weight")
    w_d = st.load("model.language_model.layers.0.mlp.down_proj.weight")
    rng = np.random.default_rng(1337)
    x = bf16_round((rng.standard_normal((1, 2048)) * 0.3).astype(np.float32))

    y1, s1 = run_sharded_swiglu_mlp(x=x, w_gate=w_g, w_up=w_u, w_down=w_d, mesh_cfg=MeshConfig(n_tiles=1))
    assert s1.dram_bw_util_pct >= 90.0 and s1.bank_conflicts == 0
    for nt in (2, 4, 8):
        yt, st_t = run_sharded_swiglu_mlp(x=x, w_gate=w_g, w_up=w_u, w_down=w_d, mesh_cfg=MeshConfig(n_tiles=nt))
        cos = float(np.dot(yt.ravel(), y1.ravel()) / (np.linalg.norm(yt) * np.linalg.norm(y1)))
        assert cos > 0.99999, f"T={nt} cosine vs T=1 too low: {cos}"
        speedup = s1.total_cycles / st_t.total_cycles
        assert speedup >= nt * 0.88, f"T={nt} scaling {speedup:.2f}x < {nt*0.88:.2f}x"
        assert st_t.dram_bw_util_pct >= 85.0 and st_t.bank_conflicts == 0


def test_compile_sparse_moe_top2_of_8_bit_exact() -> None:
    """Verify Sparse MoE (top-2 of 8 experts via DMA_GATHER + MX4 SwiGLU) skips inactive experts bit-exact."""
    rng = np.random.default_rng(404)
    d, inter, n_exp = 64, 128, 8
    x = bf16_round((rng.standard_normal((1, d)) * 0.4).astype(np.float32))
    w_r = quantize((rng.standard_normal((n_exp, d)) * 0.2).astype(np.float32), "mx8")
    eg = [quantize((rng.standard_normal((inter, d)) * 0.1).astype(np.float32), "mx4") for _ in range(n_exp)]
    eu = [quantize((rng.standard_normal((inter, d)) * 0.1).astype(np.float32), "mx4") for _ in range(n_exp)]
    ed = [quantize((rng.standard_normal((d, inter)) * 0.1).astype(np.float32), "mx4") for _ in range(n_exp)]

    # Compute router probs and pick top-2 experts
    r_logits = matmul_golden(x, w_r)
    r_probs = bf16_round(np.exp(r_logits - np.max(r_logits)) / np.sum(np.exp(r_logits - np.max(r_logits))))
    top2 = np.argsort(r_probs[0])[-2:][::-1].tolist()
    gw = bf16_round(r_probs[0, top2] / np.sum(r_probs[0, top2]))

    sim = TileSim(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    prog, probs_d, out_d, _ = compile_sparse_moe_block(
        sim=sim, x=x, w_router_q=w_r, experts_gate=eg, experts_up=eu, experts_down=ed, active_ids=top2, gate_weights=gw
    )
    stats = sim.run(prog)
    got_probs = sim.dram_read_bf16(probs_d, (1, n_exp))
    got_out = sim.dram_read_bf16(out_d, (1, d))

    # Golden sparse MoE reference
    ref_out = np.zeros((1, d), dtype=np.float32)
    for idx, (ei, w_g) in enumerate(zip(top2, gw)):
        g = matmul_golden(x, eg[ei])
        u = matmul_golden(x, eu[ei])
        mid = bf16_round(bf16_round(g / (1.0 + np.exp(-g))) * u)
        eo = bf16_round(matmul_golden(mid, ed[ei]) * w_g)
        ref_out = eo if idx == 0 else bf16_round(ref_out + eo)

    assert np.array_equal(got_probs, r_probs), "Router softmax mismatch"
    assert np.array_equal(got_out, ref_out), f"Sparse MoE mismatch: max={np.max(np.abs(got_out - ref_out))}"
    # Confirm we read ONLY ~2/8 of expert weights (dram read << total 8-expert size)
    all_8_bytes = sum(q.nbytes for q in eg + eu + ed)
    assert stats.dma_bytes_read < all_8_bytes * 0.4, "Should skip inactive experts!"
    assert stats.bank_conflicts == 0 and stats.overlap_cycles > 0


def test_compile_hybrid_qwen35_multilayer() -> None:
    """Real multi-layer Qwen3.5-2B hybrid (3x Gated DeltaNet + 1x Full GQA) decode on frozen 16-op ISA."""
    from velta.hybrid import CompiledHybridModel

    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if not qwen_hub.exists() or not list(qwen_hub.iterdir()):
        return
    d = sorted(qwen_hub.iterdir())[0]
    store = SafetensorsStore.open(d)
    m = CompiledHybridModel(store, n_layers=4, linear_fmt="mx4", gate_fmt="mx8", include_lm_head=False, max_ctx=16)
    outs = []
    for pos, tid in enumerate([760, 6511]):
        out, res = m.decode_step(tid, pos)
        assert out.shape == (2048,) and np.all(np.isfinite(out)) and np.linalg.norm(out) > 1.0
        assert res.bank_conflicts == 0
        outs.append(out.copy())
    # Persistent conv + DeltaNet recurrent state + KV cache should make pos=1 distinct & deterministic
    assert not np.array_equal(outs[0], outs[1])
    assert m.sim.stats.dram_bw_util_pct > 90.0, f"Low hybrid BW util: {m.sim.stats.dram_bw_util_pct}"
    m.reset_state()
    out0_again, _ = m.decode_step(760, 0)
    assert np.array_equal(outs[0], out0_again), "Non-deterministic hybrid reset/replay"


def test_vla_robotics_pipeline_determinism() -> None:
    """Chained Vision (Qwen3.5 ViT MX8) -> Hybrid Core -> 7-DoF Action Head hits 0-jitter & 0 bank conflicts."""
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if not qwen_hub.exists() or not list(qwen_hub.iterdir()):
        return
    from bench.vla_pipeline import run_vla_benchmark

    res = run_vla_benchmark(n_layers=2, frames=2)
    assert res["jitter_cyc"] == 0 and res["bank_conflicts"] == 0
    assert res["bw_pct"] > 90.0 and res["p99_ms"] < 2.0



def test_fpga_1mb_qwen35_and_scheduler_clamping() -> None:
    """Verify unified n_tile clamping (edge cases + real Qwen3.5-2B on 1 MB FPGA_DDR4_CFG)."""
    rng = np.random.default_rng(901)
    k = 64
    x = bf16_round((rng.standard_normal((1, k)) * 0.4).astype(np.float32))

    # 1. Edge cases on DoubleBufferScheduler._clamp_n_tile
    tiny_sram = SRAMPlan(act_base=0, act_limit=4096, w_ping=4 * FPGA_DDR4_CFG.sram_bank_bytes,
                         w_pong=6 * FPGA_DDR4_CFG.sram_bank_bytes, w_slot_bytes=16)
    tiny_sched = DoubleBufferScheduler(tiny_sram)
    for bad_n, bad_nt in ((0, 16), (-1, 16), (16, 0), (16, -4)):
        try:
            tiny_sched._clamp_n_tile(bad_n, k, "mx4", bad_nt)
            raise AssertionError("Expected ValueError on non-positive n/n_tile")
        except ValueError:
            pass
    for fn in (
        lambda: tiny_sched._clamp_n_tile(32, k, "mx4", 32),
        lambda: tiny_sched.prefetch_first_tile(0, 32, k, "mx4", 32),
        lambda: tiny_sched.emit_linear_decode(dst_sram=0, src_sram=0, w_dram=0, m=1, n=32, k=k, fmt="mx4", n_tile=32),
    ):
        try:
            fn()
            raise AssertionError("Expected MemoryError when single row exceeds w_slot_bytes")
        except MemoryError:
            pass

    # 2. Small w_slot_bytes where max_n < 32 (rbytes=34B, w_slot_bytes=512B -> max_n=15 < 32)
    n_small = 40
    w1_q = quantize((rng.standard_normal((n_small, k)) * 0.2).astype(np.float32), "mx4")
    sim = TileSim(dram_mb=2, cfg=FPGA_DDR4_CFG)
    sim.dram_write_bf16(0, x)
    sim.dram_write_quant(0x1000, w1_q)
    # Poison weight banks to catch any partial-load / stale-SRAM mismatch
    b = FPGA_DDR4_CFG.sram_bank_bytes
    sim.sram[4 * b : 8 * b] = b"\xAA" * (4 * b)
    sram_15 = SRAMPlan(act_base=0, act_limit=4 * b, w_ping=4 * b, w_pong=6 * b, w_slot_bytes=512)
    s_x = sram_15.alloc(k * 2)
    s_y = sram_15.alloc(n_small * 2)
    sc = DoubleBufferScheduler(sram_15)
    sc.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_x, dram_addr=0, size=k * 2))
    sc.prog.append(wait_dma(1 << 2))
    loaded = sc.prefetch_first_tile(0x1000, n_small, k, "mx4", n_tile=256)
    assert loaded == 15, f"Expected clamped first tile 15, got {loaded}"
    sc.emit_linear_decode(dst_sram=s_y, src_sram=s_x, w_dram=0x1000, m=1, n=n_small, k=k, fmt="mx4", n_tile=256)
    sc.prog.append(wait_comp())
    sc.prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_y, dram_addr=0x4000, size=n_small * 2))
    sc.prog.append(wait_dma(1 << 2))
    sc.prog.append(Inst(op=Op.HALT))
    st = sim.run(encode_program(sc.prog))
    assert st.bank_conflicts == 0
    assert np.array_equal(sim.dram_read_bf16(0x4000, (1, n_small)), matmul_golden(x, w1_q))

    # 3. n_tile < 32 < n with chained prefetch_first_tile + next_prefetch (regression for old max(32, ...))
    n_chain = 48
    w2a_q = quantize((rng.standard_normal((n_chain, k)) * 0.2).astype(np.float32), "mx4")
    w2b_q = quantize((rng.standard_normal((n_chain, k)) * 0.2).astype(np.float32), "mx4")
    sim2 = TileSim(dram_mb=2, cfg=FPGA_DDR4_CFG)
    sim2.dram_write_bf16(0, x)
    sim2.dram_write_quant(0x1000, w2a_q)
    sim2.dram_write_quant(0x4000, w2b_q)
    sim2.sram[4 * b : 8 * b] = b"\x55" * (4 * b)
    sram2 = SRAMPlan.for_cfg(FPGA_DDR4_CFG)
    s_x2 = sram2.alloc(k * 2)
    s_ya = sram2.alloc(n_chain * 2)
    s_yb = sram2.alloc(n_chain * 2)
    sc2 = DoubleBufferScheduler(sram2)
    sc2.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_x2, dram_addr=0, size=k * 2))
    sc2.prog.append(wait_dma(1 << 2))
    assert sc2.prefetch_first_tile(0x1000, n_chain, k, "mx4", n_tile=16) == 16
    sc2.emit_linear_decode(
        dst_sram=s_ya, src_sram=s_x2, w_dram=0x1000, m=1, n=n_chain, k=k, fmt="mx4", n_tile=16,
        next_prefetch=(0x4000, n_chain, k, "mx4", 16),
    )
    sc2.emit_linear_decode(
        dst_sram=s_yb, src_sram=s_x2, w_dram=0x4000, m=1, n=n_chain, k=k, fmt="mx4", n_tile=16,
    )
    sc2.prog.append(wait_comp())
    sc2.prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_ya, dram_addr=0x8000, size=n_chain * 2))
    sc2.prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_yb, dram_addr=0x9000, size=n_chain * 2))
    sc2.prog.append(wait_dma(1 << 2))
    sc2.prog.append(Inst(op=Op.HALT))
    st2 = sim2.run(encode_program(sc2.prog))
    assert st2.bank_conflicts == 0
    assert np.array_equal(sim2.dram_read_bf16(0x8000, (1, n_chain)), matmul_golden(x, w2a_q))
    assert np.array_equal(sim2.dram_read_bf16(0x9000, (1, n_chain)), matmul_golden(x, w2b_q))

    # 4. compile_conv2d_im2col refuses silent partial weight load when cout exceeds weight slot
    tiny_cfg = TileConfig(name="tiny", sram_kb=16, sram_banks=8)
    sim_tiny = TileSim(dram_mb=2, cfg=tiny_cfg)
    try:
        compile_conv2d_im2col(
            sim=sim_tiny,
            x_nhwc=np.zeros((4, 4, 8), dtype=np.float32),
            w_conv=np.zeros((64, 3, 3, 8), dtype=np.float32),
            fmt="mx8",
        )
        raise AssertionError("Expected MemoryError when conv2d weights exceed weight slot")
    except MemoryError:
        pass

    # 5. Real Qwen/Qwen3.5-2B on 1 MB FPGA_DDR4_CFG vs 4 MB EDGE_LPDDR5X_CFG (bit-exact, 0 conflicts)
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if not qwen_hub.exists() or not list(qwen_hub.iterdir()):
        return
    from velta.hybrid import CompiledHybridModel

    store = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
    # Case A: hidden states (include_lm_head=False), default n_tile=256
    m_fpga = CompiledHybridModel(
        store, backend=SimBackend(dram_mb=256, cfg=FPGA_DDR4_CFG),
        n_layers=4, linear_fmt="mx4", gate_fmt="mx8", include_lm_head=False, max_ctx=16,
    )
    m_edge = CompiledHybridModel(
        store, backend=SimBackend(dram_mb=256, cfg=EDGE_LPDDR5X_CFG),
        n_layers=4, linear_fmt="mx4", gate_fmt="mx8", include_lm_head=False, max_ctx=16,
    )
    for pos, tid in enumerate([760, 6511]):
        out_f, res_f = m_fpga.decode_step(tid, pos)
        out_e, res_e = m_edge.decode_step(tid, pos)
        assert res_f.bank_conflicts == 0 and res_e.bank_conflicts == 0
        assert np.array_equal(out_f, out_e), f"Qwen3.5-2B 1MB FPGA vs 4MB Edge mismatch at pos={pos}"

    # Case B: lm_head included (vocab_limit=4096, head_fmt=mx8), default n_tile=256
    mh_fpga = CompiledHybridModel(
        store, backend=SimBackend(dram_mb=256, cfg=FPGA_DDR4_CFG),
        n_layers=4, linear_fmt="mx4", gate_fmt="mx8", head_fmt="mx8",
        include_lm_head=True, vocab_limit=4096, max_ctx=16,
    )
    mh_edge = CompiledHybridModel(
        store, backend=SimBackend(dram_mb=256, cfg=EDGE_LPDDR5X_CFG),
        n_layers=4, linear_fmt="mx4", gate_fmt="mx8", head_fmt="mx8",
        include_lm_head=True, vocab_limit=4096, max_ctx=16,
    )
    log_f, r_f = mh_fpga.decode_step(760, 0)
    log_e, r_e = mh_edge.decode_step(760, 0)
    assert log_f.shape == (4096,) and r_f.bank_conflicts == 0 and r_e.bank_conflicts == 0
    assert np.array_equal(log_f, log_e), "Qwen3.5-2B lm_head 1MB FPGA vs 4MB Edge logits mismatch"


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
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=0))
        _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, dram_offset=-1))
        fb = FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536)
        try:
            _expect(ValueError, lambda: fb._reg_w(-4, 0))
            _expect(ValueError, lambda: fb._reg_r(-4))
            _expect(ValueError, lambda: fb._reg_w(2, 0))
            _expect(ValueError, lambda: fb._reg_r(3))
            _expect(IndexError, lambda: fb._reg_w(4096, 0))
            _expect(IndexError, lambda: fb._reg_r(4096))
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


def test_scheduler_emit_loop_bit_exact_and_guards() -> None:
    """Verify DoubleBufferScheduler.emit_loop emits constant-size Op.LOOP bit-exact on Sim & Verilator-AXI4."""
    rng = np.random.default_rng(707)
    d = 64
    count = 6
    x = bf16_round((rng.standard_normal((1, d)) * 0.25).astype(np.float32))
    w_q = quantize((rng.standard_normal((d, d)) * 0.08).astype(np.float32), "mx4")

    def _build_prog(*, use_loop: bool) -> bytes:
        sram = SRAMPlan.for_cfg(FPGA_DDR4_CFG)
        s_x = sram.alloc(d * 2)
        s_tmp = sram.alloc(d * 2)
        sched = DoubleBufferScheduler(sram)
        sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_x, dram_addr=0, size=d * 2))
        sched.prog.append(wait_dma(1 << 2))

        def body() -> None:
            # 2 tiles (64 / 32) -> balanced ping-pong toggle parity across loop iterations
            sched.emit_linear_decode(dst_sram=s_tmp, src_sram=s_x, w_dram=0x1000, m=1, n=d, k=d, fmt="mx4", n_tile=32)
            sched.prog.append(wait_comp())
            sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_tmp, dim0=1, dim1=d))
            sched.prog.append(wait_comp())

        if use_loop:
            sched.emit_loop(count, body)
        else:
            for _ in range(count):
                body()

        sched.prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FmtCode.BF16), sram_addr=s_x, dram_addr=0x4000, size=d * 2))
        sched.prog.append(wait_dma(1 << 2))
        sched.prog.append(Inst(op=Op.HALT))
        return encode_program(sched.prog)

    prog_loop = _build_prog(use_loop=True)
    prog_unroll = _build_prog(use_loop=False)
    insts_loop = decode_program(prog_loop)
    insts_unroll = decode_program(prog_unroll)
    loop_ops = [ins for ins in insts_loop if ins.op == Op.LOOP]
    assert len(loop_ops) == 1 and loop_ops[0].dim0 == count
    assert len(insts_loop) < len(insts_unroll), "Looped program should be smaller than 6x unrolled"

    def _run_on(backend) -> tuple[np.ndarray, object]:
        backend.write_bf16(0, x)
        w_bytes = backend.write_quant(0x1000, w_q)
        dram_used = max(0x4000 + d * 2, 0x1000 + w_bytes)
        res = backend.execute(prog_loop if backend is not sb_unroll else prog_unroll, dram_used)
        return backend.read_bf16(0x4000, (1, d)), res

    sb_unroll = SimBackend(dram_mb=2, cfg=FPGA_DDR4_CFG)
    sb_loop = SimBackend(dram_mb=2, cfg=FPGA_DDR4_CFG)
    y_unroll, r_unroll = _run_on(sb_unroll)
    y_loop, r_loop = _run_on(sb_loop)
    assert np.all(np.isfinite(y_loop)) and np.linalg.norm(y_loop) > 0.1
    assert r_unroll.bank_conflicts == 0 and r_loop.bank_conflicts == 0
    assert np.array_equal(y_loop, y_unroll), "emit_loop output differs from unrolled on SimBackend"

    axi_bin = ROOT.parent / "velta-rtl" / "obj_dir" / "Vvelta_axi_top"
    if axi_bin.is_file():
        vb = VerilatorAXIBackend(axi_bin, dram_mb=2, cfg=FPGA_DDR4_CFG)
        y_rtl, r_rtl = _run_on(vb)
        assert r_rtl.tag == "[verilator-axi4]" and r_rtl.bank_conflicts == 0
        assert np.array_equal(y_rtl, y_unroll), "emit_loop output differs from unrolled on VerilatorAXIBackend"

    # Guard tests: invalid counts, empty body, stale prefetch, unbalanced toggle, depth > 4, count == 1
    def _expect_ve(fn) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected ValueError")

    sram_g = SRAMPlan.for_cfg(FPGA_DDR4_CFG)
    sg = DoubleBufferScheduler(sram_g)
    _expect_ve(lambda: sg.emit_loop(0, lambda: sg.prog.append(wait_comp())))
    _expect_ve(lambda: sg.emit_loop(-2, lambda: sg.prog.append(wait_comp())))
    _expect_ve(lambda: sg.emit_loop(65536, lambda: sg.prog.append(wait_comp())))
    _expect_ve(lambda: sg.emit_loop(True, lambda: sg.prog.append(wait_comp())))
    _expect_ve(lambda: sg.emit_loop(2, lambda: None))

    # count == 1 executes body once with no Op.LOOP emitted
    before = len(sg.prog)
    sg.emit_loop(1, lambda: sg.prog.append(wait_comp()))
    assert len(sg.prog) == before + 1 and all(ins.op != Op.LOOP for ins in sg.prog[before:])

    # Unbalanced ping-pong toggle (1 tile -> odd loads) raises ValueError
    sg_odd = DoubleBufferScheduler(SRAMPlan.for_cfg(FPGA_DDR4_CFG))
    _expect_ve(lambda: sg_odd.emit_loop(
        2, lambda: sg_odd.emit_linear_decode(dst_sram=0, src_sram=0, w_dram=0, m=1, n=32, k=64, fmt="mx4", n_tile=32)
    ))

    # Stale prefetch on entry or exit raises ValueError
    sg_pf = DoubleBufferScheduler(SRAMPlan.for_cfg(FPGA_DDR4_CFG))
    sg_pf.prefetch_first_tile(0, 32, 64, "mx4", 32)
    _expect_ve(lambda: sg_pf.emit_loop(2, lambda: sg_pf.prog.append(wait_comp())))
    sg_pf2 = DoubleBufferScheduler(SRAMPlan.for_cfg(FPGA_DDR4_CFG))
    _expect_ve(lambda: sg_pf2.emit_loop(2, lambda: sg_pf2.prefetch_first_tile(0, 32, 64, "mx4", 32)))

    # Nesting depth 4 succeeds, depth 5 raises ValueError and restores depth to 0
    sg_nest = DoubleBufferScheduler(SRAMPlan.for_cfg(FPGA_DDR4_CFG))
    def _nest(depth: int) -> None:
        if depth == 0:
            sg_nest.prog.append(wait_comp())
            return
        sg_nest.emit_loop(2, lambda: _nest(depth - 1))
    _nest(4)
    assert sg_nest._loop_depth == 0
    _expect_ve(lambda: _nest(5))
    assert sg_nest._loop_depth == 0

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
            axi_bin = ROOT.parent / "velta-rtl" / "obj_dir" / "Vvelta_axi_top"
            if axi_bin.is_file():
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
    smol_hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    if smol_hub.exists() and list(smol_hub.iterdir()):
        store_s = SafetensorsStore.open(sorted(smol_hub.iterdir())[0])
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
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if qwen_hub.exists() and list(qwen_hub.iterdir()):
        from velta.hybrid import CompiledHybridModel, _FullAttnAddr

        store_q = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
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
        wide_cfg = TileConfig(name="wide-ref", sram_kb=8192, sram_banks=8)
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
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if qwen_hub.exists() and list(qwen_hub.iterdir()):
        from velta.hybrid import CompiledHybridModel

        store_q = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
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
    from velta.hybrid import CompiledHybridModel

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
    axi_bin = ROOT.parent / "velta-rtl" / "obj_dir" / "Vvelta_axi_top"
    if not axi_bin.is_file():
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
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if qwen_hub.exists() and list(qwen_hub.iterdir()):
        store_q = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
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
    smol_hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    if smol_hub.exists() and list(smol_hub.iterdir()):
        store_s = SafetensorsStore.open(sorted(smol_hub.iterdir())[0])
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



def test_three_pass_compiler_and_static_bank_proof() -> None:
    """VEL-18 Slice 1: Canonical 25-op SSA IR, 3-pass tile compiler, and compile-time 0-bank-conflict proof."""
    from velta.hybrid import CompiledHybridModel

    assert len(CANONICAL_OPS) == 25
    assert FUSED_OPS == frozenset({"fused_linear_act", "fused_swiglu", "fused_rmsnorm_linear"})
    rng = np.random.default_rng(2026)

    # 1. Static + dynamic 0-bank-conflict proof on ALL 7 3-pass compiled workloads
    sim1 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_gemm, _, _ = compile_tiled_gemm(
        sim=sim1,
        a=rng.standard_normal((32, 256)).astype(np.float32),
        w_q=quantize(rng.standard_normal((128, 256)).astype(np.float32), "mx4"),
    )
    assert verify_program_zero_bank_conflicts(p_gemm, EDGE_LPDDR5X_CFG).verified and sim1.run(p_gemm).bank_conflicts == 0

    sim2 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_vis, _, _, _ = compile_vision_mlp_and_pool(
        sim=sim2,
        patches=rng.standard_normal((16, 256)).astype(np.float32),
        w_fc1_q=quantize(rng.standard_normal((128, 256)).astype(np.float32), "mx8"),
    )
    assert verify_program_zero_bank_conflicts(p_vis, EDGE_LPDDR5X_CFG).verified and sim2.run(p_vis).bank_conflicts == 0

    sim3 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_dit, _, _ = compile_dit_adaln_mlp_block(
        sim=sim3,
        tokens=rng.standard_normal((8, 128)).astype(np.float32),
        norm_w=np.ones((128,), dtype=np.float32),
        scale_mod=np.ones((1, 128), dtype=np.float32),
        shift_mod=np.zeros((1, 128), dtype=np.float32),
        gate_mod=np.ones((1, 128), dtype=np.float32),
        w_fc1_q=quantize(rng.standard_normal((256, 128)).astype(np.float32), "mx8"),
        w_fc2_q=quantize(rng.standard_normal((128, 256)).astype(np.float32), "mx8"),
    )
    assert verify_program_zero_bank_conflicts(p_dit, EDGE_LPDDR5X_CFG).verified and sim3.run(p_dit).bank_conflicts == 0

    sim4 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    d_m, inter_m, n_exp = 128, 128, 8
    p_moe, _, _, _ = compile_sparse_moe_block(
        sim=sim4,
        x=rng.standard_normal((1, d_m)).astype(np.float32),
        w_router_q=quantize(rng.standard_normal((n_exp, d_m)).astype(np.float32), "mx8"),
        experts_gate=[quantize(rng.standard_normal((inter_m, d_m)).astype(np.float32), "mx4") for _ in range(n_exp)],
        experts_up=[quantize(rng.standard_normal((inter_m, d_m)).astype(np.float32), "mx4") for _ in range(n_exp)],
        experts_down=[quantize(rng.standard_normal((d_m, inter_m)).astype(np.float32), "mx4") for _ in range(n_exp)],
        active_ids=[1, 5],
        gate_weights=np.array([0.6, 0.4], dtype=np.float32),
    )
    assert verify_program_zero_bank_conflicts(p_moe, EDGE_LPDDR5X_CFG).verified and sim4.run(p_moe).bank_conflicts == 0

    sim5 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_conv, _, _, _ = compile_conv2d_im2col(
        sim=sim5,
        x_nhwc=rng.standard_normal((6, 6, 8)).astype(np.float32),
        w_conv=rng.standard_normal((16, 3, 3, 8)).astype(np.float32),
    )
    assert verify_program_zero_bank_conflicts(p_conv, EDGE_LPDDR5X_CFG).verified and sim5.run(p_conv).bank_conflicts == 0

    sim6 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_sc, _, _ = compile_hybrid_shortconv_block(
        sim=sim6,
        x=rng.standard_normal((1, 128)).astype(np.float32),
        norm_w=np.ones((128,), dtype=np.float32),
        in_proj_q=quantize(rng.standard_normal((128, 128)).astype(np.float32), "mx4"),
        conv_w=rng.standard_normal((128, 4)).astype(np.float32),
        out_proj_q=quantize(rng.standard_normal((128, 128)).astype(np.float32), "mx4"),
    )
    assert verify_program_zero_bank_conflicts(p_sc, EDGE_LPDDR5X_CFG).verified and sim6.run(p_sc).bank_conflicts == 0

    sim7 = TileSim(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    p_pg, _, _ = compile_paged_kv_attention(
        sim=sim7,
        q=rng.standard_normal((1, 64)).astype(np.float32),
        k_pool=rng.standard_normal((32, 64)).astype(np.float32),
        v_pool=rng.standard_normal((32, 64)).astype(np.float32),
        page_indices=np.array([3, 7, 1, 12, 29, 0, 15, 22], dtype=np.uint32),
    )
    assert verify_program_zero_bank_conflicts(p_pg, EDGE_LPDDR5X_CFG).verified and sim7.run(p_pg).bank_conflicts == 0

    smol_hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    smol_store = SafetensorsStore.open(sorted(smol_hub.iterdir())[0]) if (smol_hub.exists() and list(smol_hub.iterdir())) else None
    if smol_store is not None:
        ct = CompiledTransformer(smol_store, backend=SimBackend(dram_mb=128, cfg=EDGE_LPDDR5X_CFG), n_layers=2, max_ctx=16)
        assert verify_program_zero_bank_conflicts(ct.compile_decode_step(5), EDGE_LPDDR5X_CFG).verified

    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if qwen_hub.exists() and list(qwen_hub.iterdir()):
        qwen_store = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
        ch = CompiledHybridModel(
            qwen_store,
            backend=SimBackend(dram_mb=256, cfg=FPGA_DDR4_CFG),
            n_layers=4,
            linear_fmt="mx4",
            gate_fmt="mx8",
            include_lm_head=False,
            max_ctx=4096,
        )
        assert verify_program_zero_bank_conflicts(ch.build_step_program(127), FPGA_DDR4_CFG).verified

    # 2. Verifier fault-injection tests (4 distinct failure modes)
    bank = EDGE_LPDDR5X_CFG.sram_bank_bytes
    pr_a = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * bank, dram_addr=0, size=1024),
        Inst(op=Op.MATMUL_MX4, dst=0, src0=0, src1=4 * bank, dim0=1, dim1=32, dim2=32),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_a.verified and pr_a.conflicts[0].pc == 1 and pr_a.conflicts[0].kind == "comp_vs_dma"
    try:
        pr_a.raise_if_failed()
        raise AssertionError("Expected RuntimeError from raise_if_failed()")
    except RuntimeError:
        pass

    pr_b = verify_program_zero_bank_conflicts([
        Inst(op=Op.MATMUL_MX4, dst=0, src0=0, src1=4 * bank, dim0=1, dim1=32, dim2=32),
        Inst(op=Op.DMA_GATHER, slot=1, sram_addr=6 * bank, dram_addr=0, size=(16 << 12) | 64, stride=64),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_b.verified and pr_b.conflicts[0].pc == 1 and pr_b.conflicts[0].kind == "dma_vs_comp" and 0 in pr_b.conflicts[0].banks

    pr_c = verify_program_zero_bank_conflicts([
        Inst(op=Op.MATMUL_MX4, dst=0, src0=0, src1=4 * bank, dim0=1, dim1=32, dim2=32),
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * bank, dram_addr=0, size=1024),
        Inst(op=Op.LOOP, dst=0, dim0=3),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_c.verified and any(v.pc == 0 and v.kind == "comp_vs_dma" for v in pr_c.conflicts)

    pr_d = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=EDGE_LPDDR5X_CFG.sram_kb * 1024 - 32, dram_addr=0, size=64),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_d.verified and pr_d.conflicts[0].pc == 0 and pr_d.conflicts[0].kind == "sram_oob"

    # SRAM arena overflow guard
    tiny_cfg = TileConfig(sram_kb=8, sram_banks=8)
    g_ovf = IRGraph("sram_overflow")
    g_ovf.mark_output(g_ovf.relu(g_ovf.input("x", (64, 64), "bf16")))
    try:
        pass_allocate_sram(g_ovf, tiny_cfg)
        raise AssertionError("Expected MemoryError on SRAM overflow")
    except MemoryError:
        pass

    axi_bin = Path(__file__).resolve().parent.parent / "velta-rtl" / "obj_dir" / "Vvelta_axi_top"
    has_rtl = axi_bin.is_file()

    # 3a. End-to-end 3-pass compile_graph: RMSNorm + SwiGLU + Residual (SmolLM-135M layer-0 MLP)
    if smol_store is not None:
        nw = smol_store.load("model.layers.0.post_attention_layernorm.weight")
        wg = smol_store.load("model.layers.0.mlp.gate_proj.weight")
        wu = smol_store.load("model.layers.0.mlp.up_proj.weight")
        wd = smol_store.load("model.layers.0.mlp.down_proj.weight")
    else:
        nw = np.ones((576,), dtype=np.float32)
        wg = rng.standard_normal((1536, 576)).astype(np.float32) * 0.1
        wu = rng.standard_normal((1536, 576)).astype(np.float32) * 0.1
        wd = rng.standard_normal((576, 1536)).astype(np.float32) * 0.1
    d_mlp = wg.shape[1]
    x_mlp = rng.standard_normal((1, d_mlp)).astype(np.float32) * 0.2

    g_mlp = IRGraph("rmsnorm_swiglu_residual")
    gx = g_mlp.input("x", (1, d_mlp), "bf16")
    gnw = g_mlp.weight("norm_w", nw, dtype="bf16")
    gwg = g_mlp.weight("gate_w", wg)
    gwu = g_mlp.weight("up_w", wu)
    gwd = g_mlp.weight("down_w", wd)
    gh = g_mlp.rmsnorm(gx, gnw, eps=1e-5)
    gup = g_mlp.linear(gh, gwu)      # Emit up before gate to test order-independent fusion
    ggate = g_mlp.linear(gh, gwg)
    gga = g_mlp.silu(ggate)
    gmid = g_mlp.mul(gup, gga)
    gout = g_mlp.linear(gmid, gwd)
    gy = g_mlp.add(gx, gout)
    g_mlp.mark_output(gy)

    cg_mlp = compile_graph(g_mlp, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx4")
    assert [n.op for n in cg_mlp.fused_graph.nodes] == ["rmsnorm", "fused_swiglu", "add"]
    assert cg_mlp.fused_graph.nodes[0].attrs.get("prefetch_next") is True
    assert cg_mlp.sram_alloc.peak_bytes < cg_mlp.sram_alloc.total_unreused_bytes
    assert cg_mlp.bank_proof.verified

    be_edge = SimBackend(dram_mb=64, cfg=EDGE_LPDDR5X_CFG)
    cg_mlp.load_into(be_edge)
    outs_edge, res_edge = cg_mlp.execute(be_edge, {"x": x_mlp})
    assert res_edge.bank_conflicts == 0
    assert res_edge.dram_bw_util_pct >= 94.0, f"Expected >=94% DRAM BW, got {res_edge.dram_bw_util_pct:.2f}%"

    x_bf = bf16_round(x_mlp)
    nw_bf = bf16_round(nw)
    h_ref = bf16_round(x_bf * (1.0 / np.sqrt(np.mean(x_bf * x_bf, axis=-1, keepdims=True) + 1e-5)) * nw_bf)
    g_ref = matmul_golden(h_ref, quantize(wg, "mx4"), out_bf16=True)
    u_ref = matmul_golden(h_ref, quantize(wu, "mx4"), out_bf16=True)
    y_ref = bf16_round(x_bf + matmul_golden(bf16_round(bf16_round(g_ref / (1.0 + np.exp(-g_ref))) * u_ref), quantize(wd, "mx4"), out_bf16=True))
    assert np.array_equal(outs_edge[gy], y_ref)

    if has_rtl:
        cg_mlp_rtl = compile_graph(g_mlp, cfg=RTL_EXACT_CFG, linear_fmt="mx4")
        be_ms = SimBackend(dram_mb=64, cfg=RTL_EXACT_CFG); cg_mlp_rtl.load_into(be_ms)
        be_mr = VerilatorAXIBackend(axi_bin, dram_mb=64, cfg=RTL_EXACT_CFG); cg_mlp_rtl.load_into(be_mr)
        oms, _ = cg_mlp_rtl.execute(be_ms, {"x": x_mlp})
        omr, rmr = cg_mlp_rtl.execute(be_mr, {"x": x_mlp})
        assert np.array_equal(oms[gy], omr[gy]) and rmr.bank_conflicts == 0

    # 3b. Prefill/Vision M=16 Linear + GELU + Pool (fused_linear_act + pool)
    x_v = rng.standard_normal((16, 128)).astype(np.float32) * 0.25
    w_v = rng.standard_normal((64, 128)).astype(np.float32) * 0.1
    gv = IRGraph("vision_m16_gelu_pool")
    vx = gv.input("patches", (16, 128), "bf16")
    vw = gv.weight("fc1_w", w_v)
    vp = gv.pool(gv.gelu(gv.linear(vx, vw, fmt="mx8")), mode="avgpool", k=2)
    gv.mark_output(vp)
    cg_v = compile_graph(gv, cfg=RTL_EXACT_CFG, linear_fmt="mx8", n_tile=64, k_tile=64)
    assert [n.op for n in cg_v.fused_graph.nodes] == ["fused_linear_act", "pool"]
    assert cg_v.bank_proof.verified
    be_vs = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG); cg_v.load_into(be_vs)
    ov_s, _ = cg_v.execute(be_vs, {"patches": x_v})
    mm_v = matmul_golden(bf16_round(x_v), quantize(w_v, "mx8"), out_bf16=True)
    gelu_v = bf16_round(0.5 * mm_v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (mm_v + 0.044715 * (mm_v ** 3)))))
    pool_ref = bf16_round(np.mean(gelu_v.reshape(8, 2, 32, 2), axis=(1, 3)))
    assert np.array_equal(ov_s[vp], pool_ref)
    if has_rtl:
        be_vr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG); cg_v.load_into(be_vr)
        ov_r, rv_r = cg_v.execute(be_vr, {"patches": x_v})
        assert np.array_equal(ov_s[vp], ov_r[vp]) and rv_r.bank_conflicts == 0

    # 3c. Conv2D im2col + ReLU
    x_c = rng.standard_normal((6, 6, 8)).astype(np.float32) * 0.3
    w_c = rng.standard_normal((16, 3, 3, 8)).astype(np.float32) * 0.15
    gc = IRGraph("conv2d_im2col_relu")
    cx = gc.input("img", (6, 6, 8), "bf16")
    cw = gc.weight("conv_w", w_c)
    cr = gc.relu(gc.conv2d(cx, cw, stride=1, fmt="mx8"))
    gc.mark_output(cr)
    cg_c = compile_graph(gc, cfg=RTL_EXACT_CFG, linear_fmt="mx8")
    assert cg_c.bank_proof.verified
    be_cs = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG); cg_c.load_into(be_cs)
    oc_s, _ = cg_c.execute(be_cs, {"img": x_c})
    x_cbf = bf16_round(x_c)
    patches_c = np.zeros((16, 96), dtype=np.float32)
    for oy in range(4):
        for ox in range(4):
            patches_c[oy * 4 + ox, :72] = x_cbf[oy : oy + 3, ox : ox + 3, :].reshape(-1)
    w_c2d = np.zeros((16, 96), dtype=np.float32)
    w_c2d[:, :72] = w_c.reshape(16, 72)
    conv_ref = np.maximum(matmul_golden(patches_c, quantize(w_c2d, "mx8"), out_bf16=True), np.float32(0.0)).reshape(4, 4, 16)
    assert np.array_equal(oc_s[cr], conv_ref)
    if has_rtl:
        be_cr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG); cg_c.load_into(be_cr)
        oc_r, rc_r = cg_c.execute(be_cr, {"img": x_c})
        assert np.array_equal(oc_s[cr], oc_r[cr]) and rc_r.bank_conflicts == 0

    # 3d. FP32 SSM_STEP + CONV_STEP
    d_s, k_s = 64, 4
    h0 = rng.standard_normal((d_s,)).astype(np.float32) * 0.2
    ws0 = rng.standard_normal((d_s, 2 * k_s - 1)).astype(np.float32) * 0.2
    p_in = rng.standard_normal((4, d_s)).astype(np.float32) * 0.25
    gs = IRGraph("fp32_ssm_and_conv_step")
    sp = gs.input("params", (4, d_s), "bf16")
    sh = gs.state("h_state", (d_s,), dtype="fp32", init=h0)
    sws = gs.state("conv_ws", (d_s, 2 * k_s - 1), dtype="bf16", init=ws0)
    sy2 = gs.conv_step(gs.ssm_step(sp, sh), sws, k=k_s)
    gs.mark_output(sy2)
    gs.mark_output(sh)
    cg_s = compile_graph(gs, cfg=RTL_EXACT_CFG)
    assert cg_s.bank_proof.verified
    be_ss = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG); cg_s.load_into(be_ss)
    os_s, _ = cg_s.execute(be_ss, {"params": p_in})
    p_bf = bf16_round(p_in)
    h1_ref = (p_bf[1] * h0 + p_bf[2] * p_bf[0]).astype(np.float32)
    y1_ref = bf16_round(p_bf[3] * h1_ref)
    ws_flat = bf16_round(ws0).reshape(-1)
    w_conv_ref = ws_flat[: d_s * k_s].reshape(d_s, k_s)
    st_conv_ref = ws_flat[d_s * k_s :].reshape(d_s, k_s - 1)
    win_ref = np.concatenate([st_conv_ref, y1_ref[:, None]], axis=1)
    y2_ref = bf16_round(np.sum(win_ref * w_conv_ref, axis=1))
    assert np.array_equal(os_s[sh], h1_ref) and np.array_equal(os_s[sy2], y2_ref)
    if has_rtl:
        be_sr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG); cg_s.load_into(be_sr)
        os_r, rs_r = cg_s.execute(be_sr, {"params": p_in})
        assert np.array_equal(os_s[sy2], os_r[sy2]) and np.array_equal(os_s[sh], os_r[sh]) and rs_r.bank_conflicts == 0

    # 4. Adversarial regression checks (VEL-18 review hardening)
    # 4a. 16-bit VEC_ELEMWISE total_elem overflow guard: (256, 256) = 65536 elems on live RTL + verifier catch
    pr_ew = verify_program_zero_bank_conflicts([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=0, src0=0, dim0=64, dim1=1024),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_ew.verified and pr_ew.conflicts[0].kind == "invalid_dim"

    x_64k = rng.standard_normal((256, 256)).astype(np.float32) * 0.5
    g_64k = IRGraph("relu_65536")
    r_64k = g_64k.relu(g_64k.input("x", (256, 256), "bf16"))
    g_64k.mark_output(r_64k)
    cg_64k = compile_graph(g_64k, cfg=RTL_EXACT_CFG)
    assert cg_64k.bank_proof.verified
    be_64s = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG); cg_64k.load_into(be_64s)
    o64_s, _ = cg_64k.execute(be_64s, {"x": x_64k})
    assert np.array_equal(o64_s[r_64k], np.maximum(bf16_round(x_64k), np.float32(0.0)))
    if has_rtl:
        be_64r = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG); cg_64k.load_into(be_64r)
        o64_r, r64_r = cg_64k.execute(be_64r, {"x": x_64k})
        assert np.array_equal(o64_s[r_64k], o64_r[r_64k]) and r64_r.bank_conflicts == 0

    # 4b. velta_sram.sv 256-bit compute-read last-16B bank spill catch + Pass 2 64B guard tail
    pr_spill = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * bank, dram_addr=0, size=1024),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=0, src0=4 * bank - 16, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_spill.verified and pr_spill.conflicts[0].kind == "comp_vs_dma" and 4 in pr_spill.conflicts[0].banks

    guard_cfg = TileConfig(sram_kb=16, sram_banks=8)  # 4 activation banks = 8192B -> guard limit 8128B
    g_guard = IRGraph("guard_tail_overflow")
    g_guard.mark_output(g_guard.input("x", (1, 4096), "bf16"))  # exact 8192B hits 64B guard tail
    try:
        pass_allocate_sram(g_guard, guard_cfg)
        raise AssertionError("Expected MemoryError when activation fills 64B bank-edge guard tail")
    except MemoryError:
        pass

    # 4c. Forward/self/OOB Op.LOOP & depth > 4 verifier catch
    pr_fwd = verify_program_zero_bank_conflicts([
        Inst(op=Op.LOOP, dst=1, dim0=2),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_fwd.verified and pr_fwd.conflicts[0].kind == "invalid_loop"

    pr_d5 = verify_program_zero_bank_conflicts([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=0, src0=0, dim0=1, dim1=8),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_d5.verified and any(v.kind == "invalid_loop" for v in pr_d5.conflicts)

    # 4d. MATMUL_MX4 n=1, k=16 per-row ceil catch (velta_mac.sv reads 17B block on bank 4)
    pr_ceil = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * bank, dram_addr=0, size=64),
        Inst(op=Op.MATMUL_MX4, dst=0, src0=0, src1=4 * bank, dim0=1, dim1=1, dim2=16),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_ceil.verified and pr_ceil.conflicts[0].kind == "comp_vs_dma" and 4 in pr_ceil.conflicts[0].banks

    # 4e. TensorSpec.fmt="mx8" preservation when linear_fmt="mx4"
    g_fmt = IRGraph("spec_fmt_preserve")
    fx = g_fmt.input("x", (1, 128), "bf16")
    fw = g_fmt.weight("w_sens", rng.standard_normal((128, 128)).astype(np.float32) * 0.1, fmt="mx8")
    g_fmt.mark_output(g_fmt.linear(fx, fw))
    cg_fmt = compile_graph(g_fmt, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx4")
    assert cg_fmt.fused_graph.tensors["w_sens"].fmt == "mx8"
    assert cg_fmt.fused_graph.data["w_sens"].fmt == "mx8"

    # 4f. paged_attn with IRGraph.weight KV pools (0-ULP on RTL) + u32 copy + invalid k_tile guard
    g_pa = IRGraph("paged_attn_weight_pools")
    pa_q = g_pa.input("q", (1, 64), "bf16")
    pa_kp = g_pa.weight("k_pool", rng.standard_normal((16, 64)).astype(np.float32) * 0.25, dtype="bf16")
    pa_vp = g_pa.weight("v_pool", rng.standard_normal((16, 64)).astype(np.float32) * 0.25, dtype="bf16")
    pa_idx = g_pa.const("page_idx", np.array([4, 1, 12, 0, 7, 15, 3, 9], dtype=np.uint32), dtype="u32")
    pa_idx_cp = g_pa.copy(pa_idx)
    pa_out = g_pa.paged_attn(pa_q, pa_kp, pa_vp, pa_idx)
    g_pa.mark_output(pa_out)
    g_pa.mark_output(pa_idx_cp)
    cg_pa = compile_graph(g_pa, cfg=RTL_EXACT_CFG)
    assert cg_pa.bank_proof.verified
    q_pa = rng.standard_normal((1, 64)).astype(np.float32) * 0.3
    be_pas = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG); cg_pa.load_into(be_pas)
    opa_s, _ = cg_pa.execute(be_pas, {"q": q_pa})
    assert np.array_equal(opa_s[pa_idx_cp], np.array([4, 1, 12, 0, 7, 15, 3, 9], dtype=np.uint32))
    if has_rtl:
        be_par = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG); cg_pa.load_into(be_par)
        opa_r, rpa_r = cg_pa.execute(be_par, {"q": q_pa})
        assert np.array_equal(opa_s[pa_out], opa_r[pa_out]) and np.array_equal(opa_s[pa_idx_cp], opa_r[pa_idx_cp])
        assert rpa_r.bank_conflicts == 0

    g_kt = IRGraph("bad_ktile")
    g_kt.mark_output(g_kt.linear(g_kt.input("x", (8, 128), "bf16"), g_kt.weight("w", rng.standard_normal((64, 128)).astype(np.float32) * 0.1)))
    try:
        compile_graph(g_kt, cfg=EDGE_LPDDR5X_CFG, k_tile=48)
        raise AssertionError("Expected ValueError for non-G=32 k_tile on quantized linear")
    except ValueError:
        pass



def test_torch_frontend_compile_and_backend() -> None:
    """Zero-rewrite PyTorch frontend: isolation, SmolLM-135M, Whisper, DiT, CNN, stateful."""
    import subprocess
    import sys
    import velta

    # 1. Pure-NumPy isolation check: `import velta` must NEVER import torch
    chk = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, velta; assert 'torch' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert chk.returncode == 0, f"torch leaked on `import velta`: {chk.stderr}"

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, WhisperModel
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.detach().float().reshape(1, -1), b.detach().float().reshape(1, -1)).item())

    torch.manual_seed(0)

    # 2. Real cached HuggingFaceTB/SmolLM-135M MLP (velta.compile + torch.compile) & Full Layer 0
    smol = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", local_files_only=True, dtype=torch.float32).eval()
    mlp = smol.model.layers[0].mlp
    x_smol = torch.randn(1, 4, smol.config.hidden_size)
    with torch.no_grad():
        y_mlp_ref = mlp(x_smol)

    vm_mlp = velta.compile(mlp, (x_smol,), linear_fmt="bf16")
    y_mlp_v = vm_mlp(x_smol)
    assert "fused_swiglu" in [n.op for n in vm_mlp.compiled.fused_graph.nodes]
    assert vm_mlp.bank_proof.verified and vm_mlp.last_result is not None and vm_mlp.last_result.bank_conflicts == 0
    assert _cos(y_mlp_v, y_mlp_ref) > 0.999, f"SmolLM MLP velta.compile cos={_cos(y_mlp_v, y_mlp_ref):.6f}"

    be = velta.torch_backend(linear_fmt="bf16")
    c_mlp = torch.compile(mlp, backend=be)
    with torch.no_grad():
        y_mlp_tc = c_mlp(x_smol)
    vmod_tc = be.compiled_modules[0]
    assert "fused_swiglu" in [n.op for n in vmod_tc.compiled.fused_graph.nodes]
    assert vmod_tc.bank_proof.verified and vmod_tc.last_result is not None and vmod_tc.last_result.bank_conflicts == 0
    assert _cos(y_mlp_tc, y_mlp_ref) > 0.999, f"SmolLM MLP torch.compile cos={_cos(y_mlp_tc, y_mlp_ref):.6f}"

    class _SmolLayer0(nn.Module):
        def __init__(self, layer: nn.Module, rot: nn.Module) -> None:
            super().__init__()
            self.layer = layer
            self.rot = rot

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pos_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            pe = self.rot(x, pos_ids)
            out = self.layer(x, position_embeddings=pe)
            return out[0] if isinstance(out, tuple) else out

    l0 = _SmolLayer0(smol.model.layers[0], smol.model.rotary_emb).eval()
    with torch.no_grad():
        y_l0_ref = l0(x_smol)
    vm_l0 = velta.compile(l0, (x_smol,), linear_fmt="bf16")
    y_l0_v = vm_l0(x_smol)
    l0_ops = [n.op for n in vm_l0.compiled.fused_graph.nodes]
    assert l0_ops.count("rmsnorm") == 2 and l0_ops.count("fused_swiglu") == 1
    assert vm_l0.bank_proof.verified and vm_l0.last_result is not None and vm_l0.last_result.bank_conflicts == 0
    assert _cos(y_l0_v, y_l0_ref) > 0.999, f"SmolLM Layer 0 cos={_cos(y_l0_v, y_l0_ref):.6f}"

    # 3. Real cached openai/whisper-small EncoderLayer (LayerNorm + biased Linear + SDPA + GELU)
    wh = WhisperModel.from_pretrained("openai/whisper-small", local_files_only=True, dtype=torch.float32).eval()

    class _WhisperEnc(nn.Module):
        def __init__(self, el: nn.Module) -> None:
            super().__init__()
            self.el = el

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.el(x, attention_mask=None)
            return out[0] if isinstance(out, tuple) else out

    xw = torch.randn(1, 8, wh.config.d_model)
    wenc = _WhisperEnc(wh.encoder.layers[0]).eval()
    with torch.no_grad():
        yw_ref = wenc(xw)
    vm_w = velta.compile(wenc, (xw,), linear_fmt="bf16")
    yw_v = vm_w(xw)
    assert vm_w.bank_proof.verified and vm_w.last_result is not None and vm_w.last_result.bank_conflicts == 0
    assert _cos(yw_v, yw_ref) > 0.999, f"Whisper EncoderLayer cos={_cos(yw_v, yw_ref):.6f}"

    # 4. DiT AdaLN-Zero block + TinyCNN (Conv2d padding + bias + ReLU + MaxPool2d + AvgPool2d + Bilinear)
    class _DiTAdaLN(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d, elementwise_affine=False)
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d))
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            shift, scale, gate = self.ada(c).chunk(3, dim=-1)
            h = self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            return x + gate.unsqueeze(1) * self.mlp(h)

    dit = _DiTAdaLN(128).eval()
    xd, cd = torch.randn(1, 8, 128), torch.randn(1, 128)
    with torch.no_grad():
        yd_ref = dit(xd, cd)
    vm_dit = velta.compile(dit, (xd, cd), linear_fmt="bf16")
    yd_v = vm_dit(xd, cd)
    assert vm_dit.bank_proof.verified and vm_dit.last_result is not None and vm_dit.last_result.bank_conflicts == 0
    assert _cos(yd_v, yd_ref) > 0.999, f"DiT AdaLN-Zero cos={_cos(yd_v, yd_ref):.6f}"

    class _TinyCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AvgPool2d(2),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(self.net(x), scale_factor=2, mode="bilinear", align_corners=True)

    cnn = _TinyCNN().eval()
    xc = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        yc_ref = cnn(xc)
    vm_cnn = velta.compile(cnn, (xc,), linear_fmt="bf16")
    yc_v = vm_cnn(xc)
    assert tuple(yc_v.shape) == tuple(yc_ref.shape)
    assert vm_cnn.bank_proof.verified and vm_cnn.last_result is not None and vm_cnn.last_result.bank_conflicts == 0
    assert _cos(yc_v, yc_ref) > 0.999, f"TinyCNN cos={_cos(yc_v, yc_ref):.6f}"

    # 5. Stateful multi-step recurrent nn.Module (4 consecutive steps, zero host copy DRAM persistence)
    class _RecurrentCell(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
            self.register_buffer("state", torch.zeros(1, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.sigmoid(self.in_proj(x)) + 0.75 * self.state
            self.state.copy_(h)
            return self.out_proj(h)

    rc_ref = _RecurrentCell(64).eval()
    rc_vel = _RecurrentCell(64).eval()
    rc_vel.load_state_dict(rc_ref.state_dict())
    xs = [torch.randn(1, 64) for _ in range(4)]
    vm_rc = velta.compile(rc_vel, (xs[0],), linear_fmt="bf16")
    assert vm_rc.bank_proof.verified
    for step, xi in enumerate(xs):
        with torch.no_grad():
            yr = rc_ref(xi)
        yv = vm_rc(xi)
        assert vm_rc.last_result is not None and vm_rc.last_result.bank_conflicts == 0
        assert _cos(yv, yr) > 0.999, f"Stateful step {step} cos={_cos(yv, yr):.6f}"
    vm_rc.sync_states_to_module()
    assert _cos(rc_vel.state, rc_ref.state) > 0.999

    # 6. Unsupported ATen op raises clear NotImplementedError (never silently miscompiles)
    class _Unsupported(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x)

    try:
        velta.compile(_Unsupported().eval(), (torch.randn(1, 16),))
        raise AssertionError("Expected NotImplementedError for unsupported aten.sin")
    except NotImplementedError:
        pass

    # 7. Adversarial regressions (equal-numel broadcast, returned+mutated state, 3D SDPA mask + hd_v,
    #    cross-domain cast rejection, RMSNorm eps/alpha, dual-use weight, input/0D shapes, .item(), 1D t/matmul)
    # 7a. Equal-numel non-identical broadcast shapes
    g_eq = IRGraph("eq_numel_bcast_guard")
    for s_a, s_b in (((1, 4), (4, 1)), ((2, 1, 3), (1, 2, 3)), ((4, 1), (4,))):
        ta, tb = g_eq.input(f"a_{s_a}", s_a), g_eq.input(f"b_{s_b}", s_b)
        try:
            g_eq.add(ta, tb)
            raise AssertionError(f"Expected ValueError for equal-numel broadcast {s_a} + {s_b}")
        except ValueError:
            pass

    class _EqBcast(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, e: torch.Tensor, f: torch.Tensor):
            return a + b, c * d, e + f

    eq_ins = (torch.randn(1, 4), torch.randn(4, 1), torch.randn(2, 1, 3), torch.randn(1, 2, 3), torch.randn(4, 1), torch.randn(4))
    eq_m = _EqBcast().eval()
    with torch.no_grad():
        eq_refs = eq_m(*eq_ins)
    vm_eq = velta.compile(eq_m, eq_ins, linear_fmt="bf16")
    eq_outs = vm_eq(*eq_ins)
    assert vm_eq.bank_proof.verified and vm_eq.last_result is not None and vm_eq.last_result.bank_conflicts == 0
    for o, r in zip(eq_outs, eq_refs):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) > 0.9999

    # 7b. State both returned AND mutated (pure IR + PyTorch clone() + copy_())
    g_srm = IRGraph("state_ret_mut")
    x_srm = g_srm.input("x", (1, 8), "bf16")
    s0_np = np.arange(1, 9, dtype=np.float32).reshape(1, 8)
    s_srm = g_srm.state("s", (1, 8), dtype="bf16", init=s0_np)
    g_srm.update_state(s_srm, g_srm.add(s_srm, x_srm))
    g_srm.mark_output(s_srm)
    cg_srm = compile_graph(g_srm, cfg=EDGE_LPDDR5X_CFG, linear_fmt="bf16")
    be_srm = SimBackend(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    cg_srm.load_into(be_srm)
    cur_s = s0_np.copy()
    for step in range(3):
        xk_np = np.full((1, 8), float(step + 1), dtype=np.float32)
        od_srm, r_srm = cg_srm.execute(be_srm, {"x": xk_np})
        assert r_srm.bank_conflicts == 0 and np.allclose(od_srm[s_srm], cur_s, atol=1e-2)
        cur_s = cur_s + xk_np

    class _CloneMut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("state", torch.arange(1, 9, dtype=torch.float32).reshape(1, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            old = self.state.clone()
            self.state.copy_(self.state + x)
            return old

    cm_ref, cm_vel = _CloneMut().eval(), _CloneMut().eval()
    vm_cm = velta.compile(cm_vel, (torch.ones(1, 8),), linear_fmt="bf16")
    for step in range(3):
        xk = torch.full((1, 8), float(step + 1))
        with torch.no_grad():
            yr = cm_ref(xk)
        yv = vm_cm(xk)
        assert vm_cm.last_result is not None and vm_cm.last_result.bank_conflicts == 0
        assert torch.allclose(yv, yr, atol=1e-2)
    vm_cm.sync_states_to_module()
    assert torch.allclose(cm_vel.state, cm_ref.state, atol=1e-2)

    # 7c. 3D attn_mask with B=2, H=4 and distinct V head_dim (hd_v != hd_q)
    class _SDPA3D(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    q3, k3, v3, m3 = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 24), torch.randn(4, 6, 6) * 0.5
    sdpa3 = _SDPA3D().eval()
    with torch.no_grad():
        y3_ref = sdpa3(q3, k3, v3, m3)
    vm3 = velta.compile(sdpa3, (q3, k3, v3, m3), linear_fmt="bf16")
    y3_v = vm3(q3, k3, v3, m3)
    assert tuple(y3_v.shape) == (2, 4, 6, 24) and vm3.bank_proof.verified and vm3.last_result is not None and vm3.last_result.bank_conflicts == 0
    assert _cos(y3_v, y3_ref) > 0.9999

    # 7d. Cross-domain dtype casts (bool->float, float->int, int->bool) rejected
    class _B2F(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.float()

    class _F2I(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.int32)

    class _I2B(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.bool)

    for bad_m, bad_in in (
        (_B2F().eval(), (torch.tensor([True, False, True, False]),)),
        (_F2I().eval(), (torch.randn(1, 8),)),
        (_I2B().eval(), (torch.tensor([0, 2, 0, 5], dtype=torch.int32),)),
    ):
        try:
            velta.compile(bad_m, bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for cross-domain cast in {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7e. RMSNorm eps=1.0 rejected (no silent clamp) & alpha=10.0 honored (1e-5 * 10 = 1e-4)
    class _RMSBadEps(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1.0))

    try:
        velta.compile(_RMSBadEps().eval(), (torch.randn(1, 4, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for RMSNorm eps=1.0")
    except NotImplementedError:
        pass

    class _RMSAlpha10(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * (x * torch.rsqrt(torch.add(x.pow(2).mean(-1, keepdim=True), 1e-5, alpha=10.0)))

    x_tiny = torch.randn(1, 4, 32) * 1e-2
    ma10 = _RMSAlpha10().eval()
    with torch.no_grad():
        ya_ref = ma10(x_tiny)
    vm_a10 = velta.compile(ma10, (x_tiny,), linear_fmt="bf16")
    ya_v = vm_a10(x_tiny)
    assert "rmsnorm" in [n.op for n in vm_a10.compiled.fused_graph.nodes]
    assert vm_a10.bank_proof.verified and vm_a10.last_result is not None and vm_a10.last_result.bank_conflicts == 0
    assert torch.allclose(ya_v, ya_ref, rtol=2e-2, atol=2e-2)

    # 7f. Dual-use weight (F.linear + w.mean(-1)) in both bf16 and mx8
    class _DualWeight(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(64, 64) * 0.2 + 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.w) + self.w.mean(dim=-1)

    dw_m = _DualWeight().eval()
    xdw = torch.randn(1, 4, 64)
    with torch.no_grad():
        ydw_ref = dw_m(xdw)
    for dw_fmt in ("bf16", "mx8"):
        vm_dw = velta.compile(dw_m, (xdw,), linear_fmt=dw_fmt)
        ydw_v = vm_dw(xdw)
        assert vm_dw.bank_proof.verified and vm_dw.last_result is not None and vm_dw.last_result.bank_conflicts == 0
        assert _cos(ydw_v, ydw_ref) > 0.999 and torch.allclose(ydw_v, ydw_ref, rtol=5e-2, atol=5e-2)

    # 7g. Exact input shape validation (reject equal-numel mismatch) & 0D () output shape
    class _Sum0D(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum()

    x7 = torch.randn(1, 4, 8)
    s0d = _Sum0D().eval()
    with torch.no_grad():
        y7_ref = s0d(x7)
    vm7 = velta.compile(s0d, (x7,), linear_fmt="bf16")
    y7_v = vm7(x7)
    assert y7_v.shape == torch.Size([]) and abs(float(y7_v.item()) - float(y7_ref.item())) < 0.2
    try:
        vm7(torch.randn(1, 8, 4))
        raise AssertionError("Expected ValueError for equal-numel wrong-shape input")
    except ValueError:
        pass

    # 7h. Const-folded scalar .item()
    class _ItemAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("k", torch.tensor(3.25))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.k.item()

    ia_m = _ItemAdd().eval()
    x8 = torch.randn(1, 8)
    with torch.no_grad():
        y8_ref = ia_m(x8)
    vm8 = velta.compile(ia_m, (x8,), linear_fmt="bf16")
    y8_v = vm8(x8)
    assert vm8.bank_proof.verified and vm8.last_result is not None and vm8.last_result.bank_conflicts == 0
    assert torch.allclose(y8_v, y8_ref, atol=5e-2)

    # 7i. 1D t() and 1D matmul (1D@1D, 1D@2D, 2D@1D, 3D@1D, 1D@3D)
    class _Matmul1D(nn.Module):
        def forward(self, v1: torch.Tensor, v2: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor):
            a = v1.t()
            return torch.matmul(a, v2), torch.matmul(a, m2), torch.matmul(m2, v2), torch.matmul(m3, v2), torch.matmul(a, m3)

    m1d = _Matmul1D().eval()
    ins9 = (torch.randn(16), torch.randn(16), torch.randn(16, 16), torch.randn(2, 16, 16))
    with torch.no_grad():
        refs9 = m1d(*ins9)
    vm9 = velta.compile(m1d, ins9, linear_fmt="bf16")
    outs9 = vm9(*ins9)
    assert vm9.bank_proof.verified and vm9.last_result is not None and vm9.last_result.bank_conflicts == 0
    for o, r in zip(outs9, refs9):
        assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=3e-2, atol=5e-2)

    # 7j. Scalar broadcast leading singleton rank promotion
    class _ScalarRankPromo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c", torch.tensor([[[2.0]]]))

        def forward(self, x: torch.Tensor, s: torch.Tensor):
            return (x + s).transpose(0, 1), (x * self.c).transpose(0, 1), (x / self.c).transpose(0, 1)

    srp_m = _ScalarRankPromo().eval()
    xs_42, ss_111 = torch.randn(4, 2), torch.randn(1, 1, 1)
    with torch.no_grad():
        srp_refs = srp_m(xs_42, ss_111)
    vm_srp = velta.compile(srp_m, (xs_42, ss_111), linear_fmt="bf16")
    srp_outs = vm_srp(xs_42, ss_111)
    assert vm_srp.bank_proof.verified and vm_srp.last_result is not None and vm_srp.last_result.bank_conflicts == 0
    for o, r in zip(srp_outs, srp_refs):
        assert tuple(o.shape) == (4, 1, 2) and tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=2e-2, atol=2e-2)

    # 7k. Reject non-floating (u32) operands in floating-point compute ops
    class _FloatPlusBool(nn.Module):
        def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return x + m

    class _IntPlusInt(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

    class _BoolSum(nn.Module):
        def forward(self, m: torch.Tensor) -> torch.Tensor:
            return m.sum()

    class _IntOutSum(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=-1, dtype=torch.int64)

    class _ComplexId(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    for bad_m, bad_in in (
        (_FloatPlusBool().eval(), (torch.randn(1, 8), torch.tensor([[True, False] * 4]))),
        (_IntPlusInt().eval(), (torch.arange(8, dtype=torch.int64), torch.arange(8, dtype=torch.int64))),
        (_IntPlusInt().eval(), (torch.arange(8, dtype=torch.int8), torch.arange(8, dtype=torch.int8))),
        (_BoolSum().eval(), (torch.tensor([True, False, True, True]),)),
        (_IntOutSum().eval(), (torch.randn(1, 8),)),
        (_ComplexId().eval(), (torch.randn(1, 8, dtype=torch.complex64),)),
    ):
        try:
            velta.compile(bad_m, bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7l. Reductions with dim=None / empty dims (full reduction with keepdim=True and amax())
    class _FullRed(nn.Module):
        def forward(self, x: torch.Tensor):
            return x.sum(dim=None, keepdim=True), x.mean(dim=None, keepdim=True), x.amax()

    fr_m = _FullRed().eval()
    x_fr = torch.randn(2, 4, 8)
    with torch.no_grad():
        fr_refs = fr_m(x_fr)
    vm_fr = velta.compile(fr_m, (x_fr,), linear_fmt="bf16")
    fr_outs = vm_fr(x_fr)
    assert vm_fr.bank_proof.verified and vm_fr.last_result is not None and vm_fr.last_result.bank_conflicts == 0
    for o, r in zip(fr_outs, fr_refs):
        assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=3e-2, atol=5e-2)

    # 7m. conv2d(x, w) + update_state(s, x) keeps x in SRAM and persists to DRAM state
    g_cs = IRGraph("conv_state_upd")
    xc_in = g_cs.input("x", (4, 4, 4), "bf16")
    wc_in = g_cs.weight("w", np.random.default_rng(11).standard_normal((8, 3, 3, 4)).astype(np.float32) * 0.1)
    sc_st = g_cs.state("s", (4, 4, 4), dtype="bf16", init=np.zeros((4, 4, 4), dtype=np.float32))
    yc_out = g_cs.conv2d(xc_in, wc_in, padding=(1, 1))
    g_cs.update_state(sc_st, xc_in)
    g_cs.mark_output(yc_out)
    cg_cs = compile_graph(g_cs, cfg=EDGE_LPDDR5X_CFG, linear_fmt="bf16")
    assert cg_cs.bank_proof.verified
    be_cs = SimBackend(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    cg_cs.load_into(be_cs)
    x_val = np.arange(64, dtype=np.float32).reshape(4, 4, 4) * 0.25
    _, r_cs = cg_cs.execute(be_cs, {"x": x_val})
    assert r_cs.bank_conflicts == 0
    st_addr, st_shp, _ = cg_cs.io_addrs[sc_st]
    persisted_x = be_cs.read_bf16(st_addr, st_shp)
    assert np.allclose(persisted_x, x_val, atol=1e-2)


def test_torch_frontend_architectures_and_quant() -> None:
    """VEL-19 Slice 2: 5 distinct real architectures (bf16/mx8/mx4) + torch.compile backend [sim]."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer, SiglipVisionEmbeddings
    from transformers.models.whisper.configuration_whisper import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        a, b = a.float().reshape(-1), b.float().reshape(-1)
        return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())

    # 1. Dense LLM: real cached SmolLM-135M Layer 0 (bf16, mx8, mx4 + torch.compile backend)
    smol_snaps = sorted((Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots").glob("*"))
    assert smol_snaps, "Expected cached HuggingFaceTB/SmolLM-135M snapshot"
    smol_snap = smol_snaps[-1]
    smol_st = SafetensorsStore.open(smol_snap)
    smol_cfg = LlamaConfig.from_pretrained(str(smol_snap), local_files_only=True)
    smol_cfg._attn_implementation = "sdpa"
    smol_l0 = LlamaDecoderLayer(smol_cfg, layer_idx=0).eval()
    smol_rot = LlamaRotaryEmbedding(smol_cfg).eval()
    with torch.no_grad():
        smol_l0.load_state_dict(
            {k: torch.from_numpy(smol_st.load(f"model.layers.0.{k}", as_fp32=True)) for k in smol_l0.state_dict()},
            strict=True,
        )

    class _SmolLayer0(nn.Module):
        def __init__(self, l0: nn.Module, rot: nn.Module) -> None:
            super().__init__()
            self.l0, self.rot = l0, rot

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            pe = self.rot(x, pos)
            out = self.l0(x, position_embeddings=pe)
            return out[0] if isinstance(out, tuple) else out

    smol_mod = _SmolLayer0(smol_l0, smol_rot).eval()
    torch.manual_seed(10)
    x_smol = torch.randn(1, 8, smol_cfg.hidden_size) * 0.2
    with torch.no_grad():
        y_smol_ref = smol_mod(x_smol)
    for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9995), ("mx4", 0.985)):
        vm = velta.compile(smol_mod, (x_smol,), linear_fmt=fmt)
        y = vm(x_smol)
        assert vm.bank_proof.verified and vm.last_result is not None and vm.last_result.bank_conflicts == 0
        assert _cos(y, y_smol_ref) >= min_cos, f"SmolLM-135M [{fmt}] cos={_cos(y, y_smol_ref):.6f} < {min_cos}"
    tb_smol = velta.torch_backend(linear_fmt="mx8")
    smol_tc = torch.compile(smol_mod, backend=tb_smol, fullgraph=True)
    with torch.no_grad():
        y_smol_tc = smol_tc(x_smol)
    assert len(tb_smol.compiled_modules) == 1 and tb_smol.compiled_modules[0].bank_proof.verified
    assert tb_smol.compiled_modules[0].last_result is not None and tb_smol.compiled_modules[0].last_result.bank_conflicts == 0
    assert _cos(y_smol_tc, y_smol_ref) >= 0.9995

    # 2. Hybrid SSM / Gated DeltaNet (Qwen3.5 architecture, real cached Qwen3.5-2B Layer 0 weight slice)
    class _Qwen35GatedDeltaNetStep(nn.Module):
        def __init__(self, d_model: int = 128, n_heads: int = 4, head_dim: int = 32, conv_k: int = 4) -> None:
            super().__init__()
            self.n_heads, self.head_dim = n_heads, head_dim
            self.qkv_dim = n_heads * head_dim * 3
            self.in_proj_qkv = nn.Linear(d_model, self.qkv_dim, bias=False)
            self.in_proj_z = nn.Linear(d_model, n_heads * head_dim, bias=False)
            self.in_proj_a = nn.Linear(d_model, n_heads, bias=False)
            self.in_proj_b = nn.Linear(d_model, n_heads, bias=False)
            self.conv1d = nn.Conv1d(self.qkv_dim, self.qkv_dim, kernel_size=conv_k, groups=self.qkv_dim, bias=False)
            self.A_log = nn.Parameter(torch.zeros(n_heads))
            self.dt_bias = nn.Parameter(torch.zeros(n_heads))
            self.norm_w = nn.Parameter(torch.ones(head_dim))
            self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
            self.register_buffer("conv_state", torch.zeros(1, self.qkv_dim, conv_k - 1))
            self.register_buffer("rec_state", torch.zeros(n_heads, head_dim, head_dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            qkv_in = self.in_proj_qkv(x).unsqueeze(-1)
            conv_win = torch.cat([self.conv_state, qkv_in], dim=-1)
            self.conv_state.copy_(conv_win[:, :, 1:])
            mixed = F.silu(self.conv1d(conv_win).squeeze(-1))
            q, k, v = mixed.chunk(3, dim=-1)
            q = F.normalize(q.view(self.n_heads, self.head_dim), p=2.0, dim=-1, eps=1e-6) * (self.head_dim ** -0.5)
            k = F.normalize(k.view(self.n_heads, self.head_dim), p=2.0, dim=-1, eps=1e-6)
            v = v.view(self.n_heads, self.head_dim)
            g = -torch.exp(self.A_log) * F.softplus(self.in_proj_a(x).squeeze(0) + self.dt_bias)
            decay = torch.exp(g).view(self.n_heads, 1, 1)
            beta = torch.sigmoid(self.in_proj_b(x).squeeze(0)).view(self.n_heads, 1)
            S = self.rec_state * decay
            sk = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
            delta = (v - sk) * beta
            S_new = S + torch.bmm(delta.unsqueeze(-1), k.unsqueeze(1))
            self.rec_state.copy_(S_new)
            out = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
            out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w
            z = F.silu(self.in_proj_z(x).view(self.n_heads, self.head_dim))
            return self.out_proj((out * z).reshape(1, self.n_heads * self.head_dim))

    q_snaps = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots").glob("*"))
    q_st = SafetensorsStore.open(q_snaps[-1]) if q_snaps else None

    def _make_deltanet() -> _Qwen35GatedDeltaNetStep:
        torch.manual_seed(11)
        m = _Qwen35GatedDeltaNetStep(128, 4, 32, 4).eval()
        if q_st is not None:
            pfx = "model.language_model.layers.0.linear_attn"
            with torch.no_grad():
                m.in_proj_qkv.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_qkv.weight")[:384, :128]))
                m.in_proj_z.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_z.weight")[:128, :128]))
                m.in_proj_a.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_a.weight")[:4, :128]))
                m.in_proj_b.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_b.weight")[:4, :128]))
                m.conv1d.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.conv1d.weight")[:384, :, :]))
                m.A_log.copy_(torch.from_numpy(q_st.load(f"{pfx}.A_log")[:4]))
                m.dt_bias.copy_(torch.from_numpy(q_st.load(f"{pfx}.dt_bias")[:4]))
                m.norm_w.copy_(torch.from_numpy(q_st.load(f"{pfx}.norm.weight")[:32]))
                m.out_proj.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.out_proj.weight")[:128, :128]))
        return m

    torch.manual_seed(12)
    xs_dn = [torch.randn(1, 128) * 0.5 for _ in range(4)]
    for fmt, min_cos in (("bf16", 0.999), ("mx8", 0.998)):
        dn_ref, dn_vel = _make_deltanet(), _make_deltanet()
        vm_dn = velta.compile(dn_vel, (xs_dn[0],), linear_fmt=fmt)
        assert vm_dn.bank_proof.verified
        for step, xk in enumerate(xs_dn):
            with torch.no_grad():
                yr = dn_ref(xk)
            yv = vm_dn(xk)
            assert vm_dn.last_result is not None and vm_dn.last_result.bank_conflicts == 0
            assert _cos(yv, yr) >= min_cos, f"DeltaNet [{fmt}] step {step} cos={_cos(yv, yr):.6f} < {min_cos}"
        vm_dn.sync_states_to_module()
        assert _cos(dn_vel.rec_state, dn_ref.rec_state) >= min_cos
        assert _cos(dn_vel.conv_state, dn_ref.conv_state) >= 0.999

    # 3. Vision Transformer (real transformers SiglipVisionEmbeddings + SiglipEncoderLayer) + CNN
    torch.manual_seed(13)
    scfg = SiglipVisionConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=4, image_size=28, patch_size=14, _attn_implementation="sdpa",
    )

    class _SiglipBlock(nn.Module):
        def __init__(self, cfg: SiglipVisionConfig) -> None:
            super().__init__()
            self.emb = SiglipVisionEmbeddings(cfg)
            self.enc = SiglipEncoderLayer(cfg)

        def forward(self, px: torch.Tensor) -> torch.Tensor:
            out = self.enc(self.emb(px), attention_mask=None)
            return out[0] if isinstance(out, tuple) else out

    sig_mod = _SiglipBlock(scfg).eval()
    x_sig = torch.randn(1, 3, 28, 28) * 0.5
    with torch.no_grad():
        y_sig_ref = sig_mod(x_sig)
    for fmt in ("bf16", "mx8"):
        vm_s = velta.compile(sig_mod, (x_sig,), linear_fmt=fmt)
        y_s = vm_s(x_sig)
        assert vm_s.bank_proof.verified and vm_s.last_result is not None and vm_s.last_result.bank_conflicts == 0
        assert _cos(y_s, y_sig_ref) >= 0.9999
    tb_sig = velta.torch_backend(linear_fmt="mx8")
    sig_tc = torch.compile(sig_mod, backend=tb_sig, fullgraph=True)
    with torch.no_grad():
        y_sig_tc = sig_tc(x_sig)
    assert len(tb_sig.compiled_modules) == 1 and tb_sig.compiled_modules[0].bank_proof.verified
    assert tb_sig.compiled_modules[0].last_result is not None and tb_sig.compiled_modules[0].last_result.bank_conflicts == 0
    assert _cos(y_sig_tc, y_sig_ref) >= 0.9999

    class _VisionCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(4, 16, kernel_size=3, padding=1)
            self.c2 = nn.Conv2d(16, 16, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.max_pool2d(F.relu(self.c1(x)), kernel_size=2)
            h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=True)
            return F.avg_pool2d(F.gelu(self.c2(h), approximate="tanh"), kernel_size=2)

    cnn_m = _VisionCNN().eval()
    x_cnn = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        y_cnn_ref = cnn_m(x_cnn)
    vm_cnn = velta.compile(cnn_m, (x_cnn,), linear_fmt="mx8")
    y_cnn = vm_cnn(x_cnn)
    assert vm_cnn.bank_proof.verified and vm_cnn.last_result is not None and vm_cnn.last_result.bank_conflicts == 0
    assert tuple(y_cnn.shape) == tuple(y_cnn_ref.shape) and _cos(y_cnn, y_cnn_ref) >= 0.999

    # 4. Audio Transformer: real cached openai/whisper-small EncoderLayer 0 (bf16, mx8)
    w_snaps = sorted((Path.home() / ".cache/huggingface/hub/models--openai--whisper-small/snapshots").glob("*"))
    assert w_snaps, "Expected cached openai/whisper-small snapshot"
    w_snap = w_snaps[-1]
    w_st = SafetensorsStore.open(w_snap)
    w_cfg = WhisperConfig.from_pretrained(str(w_snap), local_files_only=True)
    w_cfg._attn_implementation = "sdpa"
    w_enc0 = WhisperEncoderLayer(w_cfg).eval()
    with torch.no_grad():
        w_enc0.load_state_dict(
            {k: torch.from_numpy(w_st.load(f"model.encoder.layers.0.{k}", as_fp32=True)) for k in w_enc0.state_dict()},
            strict=True,
        )

    class _WhisperEnc0(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.layer = layer

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.layer(x, attention_mask=None)
            return out[0] if isinstance(out, tuple) else out

    w_mod = _WhisperEnc0(w_enc0).eval()
    torch.manual_seed(14)
    x_w = torch.randn(1, 8, w_cfg.d_model) * 0.2
    with torch.no_grad():
        y_w_ref = w_mod(x_w)
    for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9995)):
        vm_w = velta.compile(w_mod, (x_w,), linear_fmt=fmt)
        y_w = vm_w(x_w)
        assert vm_w.bank_proof.verified and vm_w.last_result is not None and vm_w.last_result.bank_conflicts == 0
        assert _cos(y_w, y_w_ref) >= min_cos

    # 5. Diffusion Transformer: DiT AdaLN-Zero block (bf16, mx8, mx4 + torch.compile backend)
    class _DiTAdaLNBlock(nn.Module):
        def __init__(self, d: int = 128, n_heads: int = 4, mlp_ratio: int = 4) -> None:
            super().__init__()
            self.n_heads, self.hd = n_heads, d // n_heads
            self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.fc1 = nn.Linear(d, d * mlp_ratio)
            self.fc2 = nn.Linear(d * mlp_ratio, d)
            self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
            h = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
            B, T, D = h.shape
            q, k, v = self.qkv(h).view(B, T, 3, self.n_heads, self.hd).unbind(dim=2)
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + gate_msa.unsqueeze(1) * self.proj(attn.transpose(1, 2).reshape(B, T, D))
            h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
            return x + gate_mlp.unsqueeze(1) * self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))

    torch.manual_seed(15)
    dit_mod = _DiTAdaLNBlock(128, 4, 4).eval()
    x_dit, c_dit = torch.randn(1, 8, 128) * 0.3, torch.randn(1, 128) * 0.3
    with torch.no_grad():
        y_dit_ref = dit_mod(x_dit, c_dit)
    for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9999), ("mx4", 0.99)):
        vm_d = velta.compile(dit_mod, (x_dit, c_dit), linear_fmt=fmt)
        y_d = vm_d(x_dit, c_dit)
        assert vm_d.bank_proof.verified and vm_d.last_result is not None and vm_d.last_result.bank_conflicts == 0
        assert _cos(y_d, y_dit_ref) >= min_cos
    tb_dit = velta.torch_backend(linear_fmt="mx4")
    dit_tc = torch.compile(dit_mod, backend=tb_dit, fullgraph=True)
    with torch.no_grad():
        y_dit_tc = dit_tc(x_dit, c_dit)
    assert len(tb_dit.compiled_modules) == 1 and tb_dit.compiled_modules[0].bank_proof.verified
    assert _cos(y_dit_tc, y_dit_ref) >= 0.99

    # 6. General ATen op edge cases (conv1d g=1 & depthwise, softplus beta, abs, clamp, L2-norm) & strict rejections
    class _OpSuite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1_g1 = nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1, bias=True)
            self.c1_dw = nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1, groups=16, bias=True)

        def forward(self, x1: torch.Tensor, xv: torch.Tensor):
            return (
                self.c1_g1(x1),
                self.c1_dw(x1),
                F.softplus(xv, beta=2.0) + F.softplus(xv, beta=0.5),
                torch.abs(xv) + torch.clamp(xv, -1.2, 1.5),
                xv * torch.rsqrt((xv * xv).sum(dim=-1, keepdim=True) + 1e-6),
            )

    op_m = _OpSuite().eval()
    x1_t, xv_t = torch.randn(2, 16, 10), torch.linspace(-8.0, 8.0, 64).view(2, 32)
    with torch.no_grad():
        op_refs = op_m(x1_t, xv_t)
    vm_op = velta.compile(op_m, (x1_t, xv_t), linear_fmt="bf16")
    op_outs = vm_op(x1_t, xv_t)
    assert vm_op.bank_proof.verified and vm_op.last_result is not None and vm_op.last_result.bank_conflicts == 0
    for o, r in zip(op_outs, op_refs):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) >= 0.9995
    zero_outs = vm_op(x1_t, torch.zeros_like(xv_t))
    assert torch.isfinite(zero_outs[4]).all() and float(zero_outs[4].abs().max()) == 0.0

    class _BadNormP1(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, p=1.0, dim=-1)

    class _BadConvDil(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv1d(8, 8, 3, dilation=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    class _BadConvGrp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv1d(8, 8, 3, groups=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    class _BadSoftplus(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.softplus(x, beta=1.0, threshold=1.0)

    class _BadDynEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(16, 8)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.e(idx)

    class _BadRmsEps12(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12) * self.w

    for bad_m, bad_in in (
        (_BadNormP1(), (torch.randn(2, 16),)),
        (_BadConvDil(), (torch.randn(1, 8, 8),)),
        (_BadConvGrp(), (torch.randn(1, 8, 8),)),
        (_BadSoftplus(), (torch.randn(1, 8),)),
        (_BadDynEmb(), (torch.tensor([1, 3, 5], dtype=torch.long),)),
        (_BadRmsEps12(), (torch.randn(1, 4, 16),)),
    ):
        try:
            velta.compile(bad_m.eval(), bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7. Adversarial regression tests:
    # 7a. torch.compile(..., backend=velta.torch_backend()) rejects mutated buffers (never silently corrupts state)
    class _MutCopy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s.copy_(self.s + x)
            return self.s + 1.0

    class _MutTAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s.t().add_(x)
            return self.s + 1.0

    class _MutOutKw(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch.add(self.s, x, out=self.s)
            return self.s + 1.0

    class _MutIAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s += x
            return self.s + 1.0

    x_mut = torch.ones(4, 4)
    for mut_cls in (_MutCopy, _MutTAdd, _MutOutKw, _MutIAdd):
        mut_m = mut_cls().eval()
        mut_tc = torch.compile(mut_m, backend=velta.torch_backend(linear_fmt="bf16"), fullgraph=True)
        try:
            with torch.no_grad():
                mut_tc(x_mut)
            raise AssertionError(f"Expected BackendCompilerFailed/NotImplementedError for {mut_cls.__name__}")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc} {getattr(exc, 'inner_exception', '')}"
            assert "NotImplementedError" in msg or isinstance(exc, NotImplementedError), f"Unexpected error for {mut_cls.__name__}: {msg}"

    # 7b. _match_l2norm must reject denominator broadcast beyond x_shp: (1, 16) / norm.expand(4, 16)
    class _BadL2Expand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n = torch.linalg.vector_norm(x, ord=2.0, dim=-1, keepdim=True).clamp_min(1e-6)
            return x / n.expand(4, 16)

    try:
        velta.compile(_BadL2Expand().eval(), (torch.randn(1, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for L2-norm denominator broadcast beyond x_shp")
    except NotImplementedError:
        pass

    # 7c. Pattern A F.normalize sqrt(d) pre-scaling: d=128, ||x||_2 = 1e-3 -> < 2% relative error
    class _L2SmallNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, p=2.0, dim=-1, eps=1e-6)

    torch.manual_seed(77)
    x_sm = torch.randn(2, 128)
    x_sm = x_sm / x_sm.norm(dim=-1, keepdim=True) * 1e-3
    l2m = _L2SmallNorm().eval()
    with torch.no_grad():
        y_l2_ref = l2m(x_sm)
    vm_l2 = velta.compile(l2m, (x_sm,), linear_fmt="bf16")
    y_l2 = vm_l2(x_sm)
    assert vm_l2.bank_proof.verified and vm_l2.last_result is not None and vm_l2.last_result.bank_conflicts == 0
    rel_err = float((y_l2 - y_l2_ref).norm() / y_l2_ref.norm())
    assert rel_err < 0.02, f"F.normalize d=128 ||x||=1e-3 rel_err={rel_err:.4f} >= 0.02"

    # 7d. aten.clamp_max keyword argument form
    class _ClampMaxKw(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp_max(x, max=0.5)

    cm_m = _ClampMaxKw().eval()
    x_cm = torch.linspace(-2.0, 2.0, 16).view(2, 8)
    with torch.no_grad():
        y_cm_ref = cm_m(x_cm)
    vm_cm2 = velta.compile(cm_m, (x_cm,), linear_fmt="bf16")
    y_cm2 = vm_cm2(x_cm)
    assert vm_cm2.bank_proof.verified and vm_cm2.last_result is not None and vm_cm2.last_result.bank_conflicts == 0
    assert torch.allclose(y_cm2, y_cm_ref, rtol=2e-2, atol=2e-2)



def test_velta_kernel_dsl() -> None:
    """VEL-20: Minimal `@velta.kernel` Python eDSL — 3 custom kernels, hardware loop, & compile-time fault catches [sim]."""
    import velta
    from velta.isa import Op
    from velta.quant import bf16_round, dequantize, quantize
    from velta.runtime import SimBackend
    from velta.sim import EDGE_LPDDR5X_CFG, RTL_EXACT_CFG

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # --- 1. Fused MX4 SwiGLU MLP Tile (double-buffered ping/pong weights in banks 4..5 & 6..7) ---
    @velta.kernel
    def fused_mx4_swiglu(k: velta.KernelCtx, d: int = 128, inter: int = 256, n_tile: int = 64) -> None:
        d_x = k.arg("x", (1, d), "bf16")
        d_wg = k.arg("w_gate", (inter, d), "mx4")
        d_wu = k.arg("w_up", (inter, d), "mx4")
        d_wd = k.arg("w_down", (d, inter), "mx4")
        d_y = k.arg("y", (1, d), "bf16", output=True)

        s_x = k.sram((1, d), "bf16", bank=0)
        s_y = k.sram((1, d), "bf16", bank=0)
        s_act = k.sram((1, inter), "bf16", bank=1)
        s_g = k.sram((1, n_tile), "bf16", bank=1)
        s_u = k.sram((1, n_tile), "bf16", bank=1)
        s_w = (
            k.sram((n_tile, max(d, inter)), "mx4", bank=(4, 5)),
            k.sram((n_tile, max(d, inter)), "mx4", bank=(6, 7)),
        )

        # Build sequential tile schedule: gate[t], up[t] for each inter tile, then down[t] for each d tile
        jobs: list[tuple[velta.DramBuf, str, int]] = []
        for t in range(inter // n_tile):
            jobs.append((d_wg.row_slice(t * n_tile, n_tile), "gate", t))
            jobs.append((d_wu.row_slice(t * n_tile, n_tile), "up", t))
        for t in range(d // n_tile):
            jobs.append((d_wd.row_slice(t * n_tile, n_tile), "down", t))

        k.load(s_x, d_x, slot=2)
        k.load(s_w[0].view(0, jobs[0][0].shape, "mx4"), jobs[0][0], slot=0)
        k.wait_dma(slot=2)

        for idx, (w_dram, kind, t) in enumerate(jobs):
            cur = idx & 1
            nxt = cur ^ 1
            k.wait_dma(slot=cur)
            if idx + 1 < len(jobs):
                nw = jobs[idx + 1][0]
                k.load(s_w[nxt].view(0, nw.shape, "mx4"), nw, slot=nxt)
            w_view = s_w[cur].view(0, w_dram.shape, "mx4")
            if kind == "gate":
                k.matmul(s_x, w_view, s_g)
                k.wait_comp()
                k.silu(s_g, s_g)
                k.wait_comp()
            elif kind == "up":
                k.matmul(s_x, w_view, s_u)
                k.wait_comp()
                k.mul(s_g, s_u, s_act.view(t * n_tile * 2, (1, n_tile), "bf16"))
                k.wait_comp()
            else:
                k.matmul(s_act, w_view, s_y.view(t * n_tile * 2, (1, n_tile), "bf16"))
                k.wait_comp()

        k.add(s_x, s_y, s_y)
        k.wait_comp()
        k.store(d_y, s_y, slot=2)
        k.wait_dma(slot=2)

    rng = np.random.default_rng(2020)
    d_m, inter_m = 128, 256
    x_mlp = bf16_round((rng.standard_normal((1, d_m)) * 0.5).astype(np.float32))
    wg_f = (rng.standard_normal((inter_m, d_m)) * (1.0 / math.sqrt(d_m))).astype(np.float32)
    wu_f = (rng.standard_normal((inter_m, d_m)) * (1.0 / math.sqrt(d_m))).astype(np.float32)
    wd_f = (rng.standard_normal((d_m, inter_m)) * (1.0 / math.sqrt(inter_m))).astype(np.float32)
    wg_q = quantize(wg_f, "mx4")

    ck_mlp = fused_mx4_swiglu.compile(d=d_m, inter=inter_m, n_tile=64, cfg=EDGE_LPDDR5X_CFG)
    assert ck_mlp.bank_proof.verified and ck_mlp.to_program() == ck_mlp.program
    assert ck_mlp.outputs == ("y",) and set(ck_mlp.io_addrs) == {"x", "w_gate", "w_up", "w_down", "y"}

    be_mlp = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_mlp, res_mlp = ck_mlp.run(be_mlp, x=x_mlp, w_gate=wg_q, w_up=wu_f, w_down=wd_f)
    assert res_mlp.bank_conflicts == 0, f"SwiGLU bank conflicts: {res_mlp.bank_conflicts}"
    assert res_mlp.overlap_cycles > 0, f"SwiGLU expected DMA/compute overlap > 0, got {res_mlp.overlap_cycles}"
    g_ref = x_mlp @ wg_f.T
    u_ref = x_mlp @ wu_f.T
    y_mlp_ref = x_mlp + ((g_ref / (1.0 + np.exp(-g_ref))) * u_ref) @ wd_f.T
    cos_mlp = _cos(out_mlp["y"], y_mlp_ref)
    assert cos_mlp > 0.985, f"Fused MX4 SwiGLU cos={cos_mlp:.6f} <= 0.985"
    g_dq = x_mlp @ dequantize(wg_q).T
    u_dq = x_mlp @ dequantize(quantize(wu_f, "mx4")).T
    y_mlp_dq = x_mlp + ((g_dq / (1.0 + np.exp(-g_dq))) * u_dq) @ dequantize(quantize(wd_f, "mx4")).T
    assert _cos(out_mlp["y"], y_mlp_dq) > 0.9999

    # --- 2. Fused FP32 Gated DeltaNet Recurrent Step (multi-step recurrence with FP32 state) ---
    @velta.kernel
    def fused_fp32_deltanet(k: velta.KernelCtx, steps: int = 4, dk: int = 32, dv: int = 32) -> None:
        d_q = k.arg("q", (steps, dk), "bf16")
        d_k = k.arg("k", (steps, dk), "bf16")
        d_v = k.arg("v", (steps, dv), "bf16")
        d_a = k.arg("alpha", (steps, 4), "fp32")
        d_b = k.arg("beta", (steps, 4), "fp32")
        d_st = k.arg("state", (dk, dv), "fp32", in_out=True)
        d_o = k.arg("o", (steps, dv), "fp32", output=True)

        s_q = k.sram((steps, dk), "bf16", bank=0)
        s_k = k.sram((steps, dk), "bf16", bank=0)
        s_v = k.sram((steps, dv), "bf16", bank=0)
        s_a = k.sram((steps, 4), "fp32", bank=0)
        s_b = k.sram((steps, 4), "fp32", bank=0)
        s_st = k.sram((dk, dv), "fp32", bank=1)
        s_vp = k.sram((1, dv), "fp32", bank=2)
        s_dl = k.sram((1, dv), "fp32", bank=2)
        s_o = k.sram((steps, dv), "fp32", bank=2)

        k.load(s_q, d_q, slot=0)
        k.load(s_k, d_k, slot=0)
        k.load(s_v, d_v, slot=0)
        k.load(s_a, d_a, slot=0)
        k.load(s_b, d_b, slot=0)
        k.load(s_st, d_st, slot=1)
        k.wait_dma()

        for t in range(steps):
            qt = s_q.row_slice(t, 1)
            kt = s_k.row_slice(t, 1)
            vt = s_v.row_slice(t, 1)
            at = s_a.row_slice(t, 1).view(0, (1,), "fp32")
            bt = s_b.row_slice(t, 1).view(0, (1,), "fp32")
            ot = s_o.row_slice(t, 1)

            k.scale(s_st, at, s_st)
            k.wait_comp()
            k.matmul(kt, s_st, s_vp, transpose_b=True)
            k.wait_comp()
            k.sub(vt, s_vp, s_dl)
            k.wait_comp()
            k.scale(s_dl, bt, s_dl)
            k.wait_comp()
            k.matmul(kt.view(0, (dk, 1), "bf16"), s_dl.view(0, (dv, 1), "fp32"), s_st, accumulate=True)
            k.wait_comp()
            k.matmul(qt, s_st, ot, transpose_b=True)
            k.wait_comp()

        k.store(d_st, s_st, slot=0)
        k.store(d_o, s_o, slot=1)
        k.wait_dma()

    steps, dk, dv = 4, 32, 32
    q_dn = bf16_round((rng.standard_normal((steps, dk)) * 0.3).astype(np.float32))
    k_dn = bf16_round((rng.standard_normal((steps, dk)) * 0.3).astype(np.float32))
    v_dn = bf16_round((rng.standard_normal((steps, dv)) * 0.3).astype(np.float32))
    alpha_dn = np.zeros((steps, 4), dtype=np.float32)
    beta_dn = np.zeros((steps, 4), dtype=np.float32)
    alpha_dn[:, 0] = np.array([0.92, 0.88, 0.95, 0.90], dtype=np.float32)
    beta_dn[:, 0] = np.array([0.25, 0.35, 0.20, 0.30], dtype=np.float32)
    st0_dn = (rng.standard_normal((dk, dv)) * 0.1).astype(np.float32)

    ck_dn = fused_fp32_deltanet.compile(steps=steps, dk=dk, dv=dv, cfg=EDGE_LPDDR5X_CFG)
    assert ck_dn.bank_proof.verified and ck_dn.outputs == ("state", "o")
    be_dn = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_dn, res_dn = ck_dn.run(be_dn, q=q_dn, k=k_dn, v=v_dn, alpha=alpha_dn, beta=beta_dn, state=st0_dn)
    assert res_dn.bank_conflicts == 0

    st_ref = st0_dn.copy()
    o_ref = np.zeros((steps, dv), dtype=np.float32)
    for t in range(steps):
        st_ref = st_ref * alpha_dn[t, 0]
        v_pred = k_dn[t : t + 1] @ st_ref
        delta = (v_dn[t : t + 1] - v_pred) * beta_dn[t, 0]
        st_ref = st_ref + k_dn[t : t + 1].T @ delta
        o_ref[t : t + 1] = q_dn[t : t + 1] @ st_ref
    assert _cos(out_dn["o"], o_ref) > 0.99999, f"DeltaNet o cos={_cos(out_dn['o'], o_ref):.8f}"
    assert _cos(out_dn["state"], st_ref) > 0.99999, f"DeltaNet state cos={_cos(out_dn['state'], st_ref):.8f}"

    # --- 3. Fused FlashAttention Tile (multi-head KV ping/pong across banks 1 & 2) ---
    @velta.kernel
    def fused_flash_attn(k: velta.KernelCtx, n_heads: int = 4, seq_q: int = 4, seq_kv: int = 32, hd: int = 32) -> None:
        d_q = k.arg("q", (n_heads, seq_q, hd), "bf16")
        d_k = k.arg("k", (n_heads, seq_kv, hd), "bf16")
        d_v = k.arg("v", (n_heads, seq_kv, hd), "bf16")
        d_o = k.arg("o", (n_heads, seq_q, hd), "bf16", output=True)
        d_sc = k.const(np.array([1.0 / math.sqrt(hd)], dtype=np.float32), "bf16")

        s_q = k.sram((n_heads, seq_q, hd), "bf16", bank=0)
        s_o = k.sram((n_heads, seq_q, hd), "bf16", bank=0)
        s_sc = k.sram((1,), "bf16", bank=0)
        s_scores = k.sram((seq_q, seq_kv), "bf16", bank=0)
        s_probs = k.sram((seq_q, seq_kv), "bf16", bank=0)
        s_kv = (
            (k.sram((seq_kv, hd), "bf16", bank=1), k.sram((seq_kv, hd), "bf16", bank=1)),
            (k.sram((seq_kv, hd), "bf16", bank=2), k.sram((seq_kv, hd), "bf16", bank=2)),
        )

        k.load(s_q, d_q, slot=2)
        k.load(s_sc, d_sc, slot=2)
        k.load(s_kv[0][0], d_k.slice_outer(0), slot=0)
        k.load(s_kv[0][1], d_v.slice_outer(0), slot=0)
        k.wait_dma(slot=2)

        for h in range(n_heads):
            cur = h & 1
            nxt = cur ^ 1
            k.wait_dma(slot=cur)
            if h + 1 < n_heads:
                k.load(s_kv[nxt][0], d_k.slice_outer(h + 1), slot=nxt)
                k.load(s_kv[nxt][1], d_v.slice_outer(h + 1), slot=nxt)
            k.matmul(s_q.slice_outer(h), s_kv[cur][0], s_scores)
            k.wait_comp()
            k.scale(s_scores, s_sc, s_scores)
            k.wait_comp()
            k.softmax(s_scores, s_probs)
            k.wait_comp()
            k.matmul(s_probs, s_kv[cur][1], s_o.slice_outer(h), transpose_b=True)
            k.wait_comp()

        k.store(d_o, s_o, slot=2)
        k.wait_dma(slot=2)

    nh, sq, skv, hd = 4, 4, 32, 32
    q_fa = bf16_round((rng.standard_normal((nh, sq, hd)) * 0.4).astype(np.float32))
    k_fa = bf16_round((rng.standard_normal((nh, skv, hd)) * 0.4).astype(np.float32))
    v_fa = bf16_round((rng.standard_normal((nh, skv, hd)) * 0.4).astype(np.float32))

    ck_fa = fused_flash_attn.compile(n_heads=nh, seq_q=sq, seq_kv=skv, hd=hd, cfg=EDGE_LPDDR5X_CFG)
    assert ck_fa.bank_proof.verified
    be_fa = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_fa, res_fa = ck_fa.run(be_fa, q=q_fa, k=k_fa, v=v_fa)
    assert res_fa.bank_conflicts == 0 and res_fa.overlap_cycles > 0

    o_fa_ref = np.zeros((nh, sq, hd), dtype=np.float32)
    for h in range(nh):
        sc = (q_fa[h] @ k_fa[h].T) / math.sqrt(hd)
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
        o_fa_ref[h] = pr @ v_fa[h]
    cos_fa = _cos(out_fa["o"], o_fa_ref)
    assert cos_fa > 0.9999, f"FlashAttention cos={cos_fa:.6f} <= 0.9999"

    # --- 4. Hardware `with k.loop(count):` (nested 2-deep loop) + misc ops smoke ---
    @velta.kernel
    def hw_loop_accum(k: velta.KernelCtx, n: int = 16, outer: int = 3, inner: int = 4) -> None:
        d_acc = k.arg("acc", (n,), "fp32", in_out=True)
        d_inc = k.arg("inc", (n,), "fp32")
        s_acc = k.sram((n,), "fp32", bank=0)
        s_inc = k.sram((n,), "fp32", bank=1)
        k.load(s_acc, d_acc, slot=0)
        k.load(s_inc, d_inc, slot=1)
        k.wait_dma()
        with k.loop(outer):
            with k.loop(inner):
                k.add(s_acc, s_inc, s_acc)
                k.wait_comp()
        k.store(d_acc, s_acc, slot=0)
        k.wait_dma(slot=0)

    ck_lp = hw_loop_accum.compile(n=16, outer=3, inner=4, cfg=EDGE_LPDDR5X_CFG)
    assert ck_lp.bank_proof.verified
    assert sum(1 for i in ck_lp.insts if i.op == Op.LOOP) == 2
    be_lp = SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG)
    acc0 = np.ones((16,), dtype=np.float32) * 1.5
    inc0 = np.arange(1, 17, dtype=np.float32) * 0.25
    out_lp, res_lp = ck_lp.run(be_lp, acc=acc0, inc=inc0)
    assert res_lp.bank_conflicts == 0
    assert np.allclose(out_lp["acc"], acc0 + 12.0 * inc0, atol=1e-6)

    # Smoke coverage for rmsnorm, reduce, rope, load_2d, gather, conv_step, ssm_step, resize_pool
    @velta.kernel
    def misc_ops_smoke(k: velta.KernelCtx) -> None:
        d_x = k.arg("x", (2, 16), "bf16")
        d_w = k.arg("w", (16,), "bf16")
        d_cs = k.arg("cs", (2, 8), "bf16")
        d_tbl = k.arg("tbl", (4, 16), "bf16")
        d_idx = k.arg("idx", (2,), "u32")
        d_y = k.arg("y", (2, 16), "bf16", output=True)
        s_x = k.sram((2, 16), "bf16", bank=0)
        s_w = k.sram((16,), "bf16", bank=0)
        s_cs = k.sram((2, 8), "bf16", bank=0)
        s_idx = k.sram((2,), "u32", bank=0)
        s_g = k.sram((2, 16), "bf16", bank=1)
        s_r = k.sram((2, 16), "bf16", bank=1)
        s_s = k.sram((2,), "bf16", bank=1)
        s_p = k.sram((1, 8), "bf16", bank=1)
        k.load_2d(s_x, d_x, rows=2, cols_bytes=32, stride_bytes=32, slot=0)
        k.load(s_w, d_w, slot=0)
        k.load(s_cs, d_cs, slot=0)
        k.load(s_idx, d_idx, slot=0)
        k.wait_dma(slot=0)
        k.gather(s_g, d_tbl, s_idx, row_bytes=32, slot=1)
        k.wait_dma(slot=1)
        k.rmsnorm(s_g, s_w, s_r, eps_exp=6)
        k.wait_comp()
        k.rope(s_r, s_cs, s_r)
        k.wait_comp()
        k.reduce("sum", s_r, s_s)
        k.wait_comp()
        k.resize_pool("avgpool", s_r, s_p, factor=2)
        k.wait_comp()
        k.store(d_y, s_r, slot=0)
        k.wait_dma(slot=0)

    ck_misc = misc_ops_smoke.compile(cfg=RTL_EXACT_CFG)
    assert ck_misc.bank_proof.verified

    # --- 5. Compile-Time Fault-Injection Catches ---
    def _expect(exc_types, fn, msg_substr: str = "") -> None:
        try:
            fn()
        except exc_types as e:
            if msg_substr:
                assert msg_substr.lower() in str(e).lower(), f"Expected {msg_substr!r} in {e!r}"
            return
        raise AssertionError(f"Expected {exc_types} ({msg_substr}), but succeeded!")

    # 5a. Bank conflict (concurrent DMA and MATMUL hitting same bank without barrier)
    @velta.kernel
    def bad_bank_conflict(k: velta.KernelCtx) -> None:
        d_a = k.arg("a", (4, 32), "bf16")
        d_b = k.arg("b", (8, 32), "bf16")
        s_a = k.sram((4, 32), "bf16", bank=0)
        s_b = k.sram((8, 32), "bf16", bank=0)
        s_c = k.sram((4, 8), "bf16", bank=1)
        k.load(s_a, d_a, slot=0)
        k.matmul(s_a, s_b, s_c)  # conflicts with live DMA slot 0 on bank 0!

    _expect(RuntimeError, lambda: bad_bank_conflict.compile(), "bank")
    unverified = bad_bank_conflict.compile(verify=False)
    assert not unverified.bank_proof.verified

    # 5b. SRAM OOB (single bank overflow beyond 64B guard tail, bank range overflow, explicit addr near end)
    @velta.kernel
    def bad_bank_oob(k: velta.KernelCtx) -> None:
        k.sram((k.cfg.sram_bank_bytes // 2,), "bf16", bank=0)  # exceeds bank_bytes - 64B guard!

    _expect((MemoryError, ValueError), lambda: bad_bank_oob.compile(cfg=RTL_EXACT_CFG))

    @velta.kernel
    def bad_range_oob(k: velta.KernelCtx) -> None:
        k.sram((k.cfg.sram_bank_bytes,), "bf16", bank=(4, 5))  # 2*bank_bytes > 2*bank_bytes - 64B guard!

    _expect((MemoryError, ValueError), lambda: bad_range_oob.compile(cfg=RTL_EXACT_CFG))

    @velta.kernel
    def bad_addr_oob(k: velta.KernelCtx) -> None:
        k.sram((32,), "bf16", addr=k.cfg.sram_kb * 1024 - 16, align=16)

    _expect((MemoryError, ValueError), lambda: bad_addr_oob.compile(cfg=RTL_EXACT_CFG))

    # 5c. Unaligned 16B address (explicit addr=0x104 and .view(byte_off=6, ...))
    @velta.kernel
    def bad_unaligned_addr(k: velta.KernelCtx) -> None:
        k.sram((8,), "bf16", addr=0x104)

    _expect(ValueError, lambda: bad_unaligned_addr.compile())

    @velta.kernel
    def bad_unaligned_view(k: velta.KernelCtx) -> None:
        s = k.sram((32,), "bf16", bank=0)
        s.view(6, (8,), "bf16")

    _expect(ValueError, lambda: bad_unaligned_view.compile())

    # 5d. dim overflow (M=70000, N=5000, vec auto_chunk=False n_elem=70000)
    @velta.kernel
    def bad_dim_m(k: velta.KernelCtx) -> None:
        a = k.sram((70000, 2), "bf16", bank=0)
        b = k.sram((2, 2), "bf16", bank=1)
        c = k.sram((70000, 2), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_dim_m.compile())

    @velta.kernel
    def bad_dim_n(k: velta.KernelCtx) -> None:
        a = k.sram((1, 2), "bf16", bank=0)
        b = k.sram((5000, 2), "bf16", bank=1)
        c = k.sram((1, 5000), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_dim_n.compile())

    @velta.kernel
    def bad_dim_vec(k: velta.KernelCtx) -> None:
        a = k.sram((70000,), "bf16", bank=0)
        c = k.sram((70000,), "bf16", bank=1)
        k.vec("relu", a, c, auto_chunk=False)

    _expect(ValueError, lambda: bad_dim_vec.compile())

    # 5e. Invalid loop nesting (> 4), invalid eps_exp (> 8), quantized transpose_b, FP32 A matrix, u32 in vec
    @velta.kernel
    def bad_loop_nest(k: velta.KernelCtx) -> None:
        s = k.sram((16,), "bf16", bank=0)
        with k.loop(2):
            with k.loop(2):
                with k.loop(2):
                    with k.loop(2):
                        with k.loop(2):
                            k.relu(s, s)

    _expect(ValueError, lambda: bad_loop_nest.compile(), "depth")

    @velta.kernel
    def bad_eps_exp(k: velta.KernelCtx) -> None:
        x = k.sram((1, 16), "bf16", bank=0)
        w = k.sram((16,), "bf16", bank=0)
        k.rmsnorm(x, w, x, eps_exp=9)

    _expect(ValueError, lambda: bad_eps_exp.compile(), "eps_exp")

    @velta.kernel
    def bad_quant_transpose(k: velta.KernelCtx) -> None:
        a = k.sram((1, 32), "bf16", bank=0)
        b = k.sram((32, 32), "mx4", bank=1)
        c = k.sram((1, 32), "bf16", bank=2)
        k.matmul(a, b, c, transpose_b=True)

    _expect(ValueError, lambda: bad_quant_transpose.compile(), "transpose_b")

    @velta.kernel
    def bad_fp32_a(k: velta.KernelCtx) -> None:
        a = k.sram((1, 32), "fp32", bank=0)
        b = k.sram((8, 32), "bf16", bank=1)
        c = k.sram((1, 8), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_fp32_a.compile(), "bf16")

    @velta.kernel
    def bad_vec_u32(k: velta.KernelCtx) -> None:
        a = k.sram((16,), "u32", bank=0)
        k.relu(a, a)

    _expect(ValueError, lambda: bad_vec_u32.compile())

    # 5f. Adversarial review regression tests (resize_pool 16b overflow, cross-cfg SRAM guard,
    #     _alloc_in_banks align rollover, load/store strict dtype+size, _norm_shape bool/float, non-str arg)
    @velta.kernel
    def bad_pool_factor256(k: velta.KernelCtx) -> None:
        x = k.sram((256, 256), "bf16", bank=0)
        y = k.sram((1, 1), "bf16", bank=1)
        k.resize_pool("avgpool", x, y, factor=256)

    _expect(ValueError, lambda: bad_pool_factor256.compile(), "factor")

    @velta.kernel
    def bad_bilinear_oh_overflow(k: velta.KernelCtx) -> None:
        x = k.sram((40000, 2), "bf16", bank=0)
        y = k.sram((80000, 4), "bf16", bank=(1, 2))
        k.resize_pool("bilinear", x, y, factor=2)

    _expect(ValueError, lambda: bad_bilinear_oh_overflow.compile(), "oh")

    # Cross-cfg SRAM mismatch guard in CompiledKernel.run (4MB compiled kernel vs 1MB backend)
    be_1mb = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    _expect(ValueError, lambda: ck_mlp.run(be_1mb, x=x_mlp, w_gate=wg_q, w_up=wu_f, w_down=wd_f), "sram")

    # _alloc_in_banks rollover when align=128 pushes start past (b0+1)*bb
    @velta.kernel
    def bank_align_rollover(k: velta.KernelCtx) -> None:
        bb = k.cfg.sram_bank_bytes
        b1 = k.sram((bb - 64) // 2, "bf16", bank=4)
        b2 = k.sram((bb + 128) // 2, "bf16", bank=(4, 6), align=128)
        assert b1.banks == (4,), f"expected b1.banks==(4,), got {b1.banks}"
        assert b2.banks == (5, 6), f"expected b2.banks==(5, 6), got {b2.banks}"
        assert b2.addr == 5 * bb, f"expected b2.addr==0x{5 * bb:x}, got 0x{b2.addr:x}"

    ck_roll = bank_align_rollover.compile(cfg=RTL_EXACT_CFG)
    assert ck_roll.bank_proof.verified

    # k.load / k.store dtype & byte-length mismatch rejected when nbytes is None (explicit nbytes allowed)
    @velta.kernel
    def bad_load_dtype(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "fp32")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d)

    _expect(ValueError, lambda: bad_load_dtype.compile(), "mismatch")

    @velta.kernel
    def bad_load_size(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "bf16")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d)

    _expect(ValueError, lambda: bad_load_size.compile(), "mismatch")

    @velta.kernel
    def bad_store_dtype(k: velta.KernelCtx) -> None:
        d = k.arg("y", (16,), "fp32", output=True)
        s = k.sram((32,), "bf16", bank=0)
        k.store(d, s)

    _expect(ValueError, lambda: bad_store_dtype.compile(), "mismatch")

    @velta.kernel
    def bad_store_size(k: velta.KernelCtx) -> None:
        d = k.arg("y", (32,), "bf16", output=True)
        s = k.sram((16,), "bf16", bank=0)
        k.store(d, s)

    _expect(ValueError, lambda: bad_store_size.compile(), "mismatch")

    @velta.kernel
    def ok_explicit_nbytes(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "bf16")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d, nbytes=32)
        k.wait_dma()

    assert ok_explicit_nbytes.compile().bank_proof.verified

    # _norm_shape rejects bool / float dims; KernelCtx.arg rejects non-str names
    @velta.kernel
    def bad_shape_bool(k: velta.KernelCtx) -> None:
        k.sram((True, 16), "bf16")

    _expect(ValueError, lambda: bad_shape_bool.compile())

    @velta.kernel
    def bad_shape_float(k: velta.KernelCtx) -> None:
        k.sram((4.0, 16), "bf16")

    _expect(ValueError, lambda: bad_shape_float.compile())

    @velta.kernel
    def bad_arg_nonstr(k: velta.KernelCtx) -> None:
        k.arg(123, (16,), "bf16")  # type: ignore[arg-type]

    _expect(ValueError, lambda: bad_arg_nonstr.compile())




def test_native_libvelta_runtime() -> None:
    """VEL-21 Slice 1: C++17 libvelta + ctypes NativeBackend (sim + mmap MMIO + error paths)."""
    import ctypes
    import gc
    import mmap
    import os
    import threading
    import time
    import weakref

    from velta.native import (
        NativeBackend,
        _VELTA_ERR_UNSUPPORTED,
        _VeltaExecResult,
        _VeltaOpenOpts,
        _load_libvelta,
        ensure_libvelta,
    )
    from velta.runtime import (
        REG_AXI_RD_BEATS,
        REG_AXI_RD_BURSTS,
        REG_AXI_WR_BEATS,
        REG_AXI_WR_BURSTS,
        REG_BANK_CONFLICTS,
        REG_CTRL,
        REG_DMA_BUSY_CYC,
        REG_INST_COUNT,
        REG_MAC_BUSY_CYC,
        REG_OVERLAP_CYC,
        REG_VEC_BUSY_CYC,
    )

    def _expect(exc_type: type[BaseException], fn) -> None:
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"Expected {exc_type.__name__} to be raised")

    # 1. Force clean compile of libvelta.so (-Wall -Wextra -Werror) + concurrent ensure_libvelta() test
    so_path = ensure_libvelta(rebuild=True)
    assert so_path.is_file() and so_path.name == "libvelta.so"
    assert velta.ensure_libvelta is ensure_libvelta
    assert velta.NativeBackend is NativeBackend

    n_workers = 4
    barrier = threading.Barrier(n_workers)
    worker_paths: list[Path] = []
    worker_errs: list[BaseException] = []
    worker_lock = threading.Lock()

    def _build_worker() -> None:
        try:
            barrier.wait()
            res_p = ensure_libvelta(rebuild=True)
            with worker_lock:
                worker_paths.append(res_p)
        except BaseException as exc:
            with worker_lock:
                worker_errs.append(exc)

    threads = [threading.Thread(target=_build_worker) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not worker_errs, f"Concurrent ensure_libvelta failed: {worker_errs[0]!r}"
    assert len(worker_paths) == n_workers and all(wp == so_path and wp.is_file() for wp in worker_paths)

    # 2. NativeBackend(kind="sim"): bit-exact parity vs SimBackend on CompiledGraph AND @velta.kernel
    rng = np.random.default_rng(2101)
    d, inter = 64, 128
    x = bf16_round((rng.standard_normal((1, d)) * 0.3).astype(np.float32))
    wg = (rng.standard_normal((inter, d)) * 0.2).astype(np.float32)
    wu = (rng.standard_normal((inter, d)) * 0.2).astype(np.float32)
    wd = (rng.standard_normal((d, inter)) * 0.2).astype(np.float32)
    rn_w = np.ones((d,), dtype=np.float32)

    g = IRGraph("native_swiglu")
    gx = g.input("x", (1, d), "bf16")
    gnw = g.weight("rn_w", rn_w, dtype="bf16")
    gwg = g.weight("wg", wg)
    gwu = g.weight("wu", wu)
    gwd = g.weight("wd", wd)
    gh = g.rmsnorm(gx, gnw, eps=1e-5)
    gmid = g.mul(g.silu(g.linear(gh, gwg)), g.linear(gh, gwu))
    gy = g.add(gx, g.linear(gmid, gwd))
    g.mark_output(gy)

    cg = compile_graph(g, cfg=RTL_EXACT_CFG, linear_fmt="mx4")
    assert cg.bank_proof.verified

    sb = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg.load_into(sb)
    out_sim, res_sim = cg.execute(sb, {"x": x})
    with NativeBackend(kind="sim", dram_mb=4, cfg=RTL_EXACT_CFG) as nb:
        cg.load_into(nb)
        out_nat, res_nat = cg.execute(nb, {"x": x})
        assert np.array_equal(fp32_to_bf16_bits(out_nat[gy]), fp32_to_bf16_bits(out_sim[gy]))
        assert res_nat.tag == "[sim]"
        assert res_nat.cycles == res_sim.cycles and res_nat.cycles > 0
        assert res_nat.insts == res_sim.insts
        assert res_nat.dma_cycles == res_sim.dma_cycles
        assert res_nat.mac_cycles == res_sim.mac_cycles and res_nat.mac_cycles > 0
        assert res_nat.vec_cycles == res_sim.vec_cycles and res_nat.vec_cycles > 0
        assert res_nat.overlap_cycles == res_sim.overlap_cycles
        assert res_nat.bank_conflicts == 0
        assert abs(res_nat.eff_dram_bw_gbs - res_sim.eff_dram_bw_gbs) < 1e-9
        assert abs(res_nat.energy_mj - res_sim.energy_mj) < 1e-9

        # Verify zero-copy velta_dram_ptr reflects writes made via velta_write_dram
        marker = b"VELTA_ZERO_COPY!"
        nb.write_dram(256, marker)
        sz_out = ctypes.c_size_t(0)
        ptr = nb._lib.velta_dram_ptr(nb._ctx, ctypes.byref(sz_out))
        assert sz_out.value == 4 * 1024 * 1024
        assert ctypes.string_at(ctypes.cast(ptr, ctypes.c_void_p).value + 256, len(marker)) == marker

    # Zero reference cycle check: freed immediately via refcounting even with cyclic GC disabled
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        nb_tmp = NativeBackend(kind="sim", dram_mb=1, cfg=RTL_EXACT_CFG)
        wref = weakref.ref(nb_tmp)
        del nb_tmp
        assert wref() is None, "NativeBackend(kind='sim') has a reference cycle!"
    finally:
        if gc_was_enabled:
            gc.enable()

    # @velta.kernel through NativeBackend(kind="sim")
    @velta.kernel
    def add_silu_kern(k: velta.KernelCtx, n: int = 64) -> None:
        da = k.arg("a", (1, n), "bf16")
        db = k.arg("b", (1, n), "bf16")
        dy = k.arg("y", (1, n), "bf16", output=True)
        sa = k.sram((1, n), "bf16", bank=0)
        sb_s = k.sram((1, n), "bf16", bank=1)
        sy = k.sram((1, n), "bf16", bank=2)
        k.load(sa, da, slot=0)
        k.load(sb_s, db, slot=1)
        k.wait_dma()
        k.add(sa, sb_s, sy)
        k.wait_comp()
        k.silu(sy, sy)
        k.wait_comp()
        k.store(dy, sy, slot=0)
        k.wait_dma()

    ck = add_silu_kern.compile(n=64, cfg=RTL_EXACT_CFG)
    a_k = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    b_k = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    out_ks, res_ks = ck.run(SimBackend(dram_mb=2, cfg=RTL_EXACT_CFG), a=a_k, b=b_k)
    with NativeBackend(kind="sim", dram_mb=2, cfg=RTL_EXACT_CFG) as nb_k:
        out_kn, res_kn = ck.run(nb_k, a=a_k, b=b_k)
    assert np.array_equal(fp32_to_bf16_bits(out_kn["y"]), fp32_to_bf16_bits(out_ks["y"]))
    assert res_kn.cycles == res_ks.cycles and res_kn.vec_cycles == res_ks.vec_cycles > 0

    # Verify VELTA_BACKEND_SIM without sim_fn cleanly returns VELTA_ERR_UNSUPPORTED
    lib = _load_libvelta()
    opts = _VeltaOpenOpts()
    opts.kind = 0
    opts.dram_size = 4096
    raw_ctx = ctypes.c_void_p()
    assert lib.velta_open(ctypes.byref(opts), ctypes.byref(raw_ctx)) == 0
    try:
        prog_noop = encode_program([Inst(op=Op.HALT)])
        c_res = _VeltaExecResult()
        rc = lib.velta_execute(raw_ctx, prog_noop, len(prog_noop), 64, ctypes.byref(c_res))
        assert rc == _VELTA_ERR_UNSUPPORTED
    finally:
        lib.velta_close(raw_ctx)

    # 3. NativeBackend(kind="mmio") with mmap-backed mock AXI4-Lite state machine thread
    #    Pre-populate STATUS=1 so both Run 1 and back-to-back Run 2 exercise full CTRL=0x2->STATUS=0->CTRL=0x1->STATUS=1
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ctrl_f = tdp / "ctrl.bin"
        dram_f = tdp / "dram.bin"
        init_ctrl = bytearray(4096)
        init_ctrl[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 1)
        ctrl_f.write_bytes(bytes(init_ctrl))
        dram_f.write_bytes(b"\x00" * 65536)

        prog1 = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.HALT)])
        prog2 = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.WAIT, flags=1), Inst(op=Op.HALT)])
        observed: dict[str, object] = {"resets": 0, "runs": 0, "prog_bases": [], "prog_bytes": []}
        stop_ev = threading.Event()
        err_holder: list[BaseException] = []

        def _mmio_device_loop() -> None:
            cfd = os.open(str(ctrl_f), os.O_RDWR)
            dfd = os.open(str(dram_f), os.O_RDWR)
            cmm = mmap.mmap(cfd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            dmm = mmap.mmap(dfd, 65536, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                def r32(off: int) -> int:
                    return struct.unpack("<I", cmm[off : off + 4])[0]

                def w32(off: int, val: int) -> None:
                    cmm[off : off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

                while not stop_ev.is_set():
                    ctrl = r32(REG_CTRL)
                    if ctrl & 0x2:
                        observed["resets"] = int(observed["resets"]) + 1
                        w32(REG_CTRL, 0)
                        w32(REG_STATUS, 0)
                    elif ctrl & 0x1:
                        run_idx = int(observed["runs"]) + 1
                        observed["runs"] = run_idx
                        pb_lo = r32(REG_PROG_BASE_LO)
                        pb_hi = r32(REG_PROG_BASE_HI)
                        plen = r32(REG_PROG_LEN)
                        prog_base = pb_lo | ((pb_hi & 0xFF) << 32)
                        observed["prog_bases"].append(prog_base)  # type: ignore[union-attr]
                        observed["prog_bytes"].append(bytes(dmm[prog_base : prog_base + plen * 16]))  # type: ignore[union-attr]
                        w32(REG_CYCLE_COUNT, 10000 * run_idx + 2345)
                        w32(REG_INST_COUNT, plen)
                        w32(REG_DMA_BUSY_CYC, 4000 * run_idx)
                        w32(REG_MAC_BUSY_CYC, 6500 * run_idx)
                        w32(REG_VEC_BUSY_CYC, 1200 * run_idx)
                        w32(REG_OVERLAP_CYC, 3100 * run_idx)
                        w32(REG_BANK_CONFLICTS, 0)
                        w32(REG_AXI_RD_BEATS, 640 * run_idx)
                        w32(REG_AXI_RD_BURSTS, 10 * run_idx)
                        w32(REG_ICACHE_MISSES, 3 * run_idx)
                        w32(REG_AXI_WR_BEATS, 128 * run_idx)
                        w32(REG_AXI_WR_BURSTS, 4 * run_idx)
                        w32(REG_CTRL, 0)
                        w32(REG_STATUS, 1)
                    time.sleep(0.0005)
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                dmm.close()
                cmm.close()
                os.close(dfd)
                os.close(cfd)

        th = threading.Thread(target=_mmio_device_loop, daemon=True)
        th.start()
        try:
            with NativeBackend(
                kind="mmio",
                ctrl_path=ctrl_f,
                dram_path=dram_f,
                ctrl_size=4096,
                dram_size=65536,
                timeout_ms=2000,
            ) as mmio:
                payload = b"VeltaNativeMMIO!"
                mmio.write_dram(64, payload)
                assert mmio.read_dram(64, len(payload)) == payload

                # Run 1 (dram_used=100 -> aligns to 128)
                res1 = mmio.execute(prog1, 100)
                assert res1.tag == "[fpga]"
                assert res1.cycles == 12345
                assert res1.insts == 2
                assert res1.dma_cycles == 4000
                assert res1.mac_cycles == 6500
                assert res1.vec_cycles == 1200
                assert res1.overlap_cycles == 3100
                assert res1.bank_conflicts == 0
                assert res1.axi_bursts == 10
                assert abs(res1.axi_avg_beats - 64.0) < 1e-9
                assert res1.icache_misses == 3
                assert res1.axi_wr_bursts == 4
                assert abs(res1.axi_wr_avg_beats - 32.0) < 1e-9

                # Back-to-back Run 2 (dram_used=200 -> aligns to 256, must reset STATUS=1 -> 0 first!)
                res2 = mmio.execute(prog2, 200)
                assert res2.tag == "[fpga]"
                assert res2.cycles == 22345
                assert res2.insts == 3
                assert res2.dma_cycles == 8000
                assert res2.mac_cycles == 13000
                assert res2.vec_cycles == 2400
                assert res2.overlap_cycles == 6200
                assert res2.axi_bursts == 20
                assert res2.icache_misses == 6
                assert res2.axi_wr_bursts == 8
                assert observed["resets"] == 2 and observed["runs"] == 2
                assert observed["prog_bases"] == [128, 256]
                assert observed["prog_bytes"] == [prog1, prog2]

                # Legacy direct MMIO IMEM loader parity
                mmio.load_program(prog1)
                ctrl_bytes = ctrl_f.read_bytes()
                assert struct.unpack("<I", ctrl_bytes[REG_PROG_LEN : REG_PROG_LEN + 4])[0] == 0
                assert struct.unpack("<I", ctrl_bytes[REG_IMEM_W3 : REG_IMEM_W3 + 4])[0] == struct.unpack(
                    "<I", prog1[28:32]
                )[0]
                _expect(ValueError, lambda: mmio.load_program(b"\x00" * (4097 * 16)))

                # Bounds, alignment, and empty program checks
                _expect(MemoryError, lambda: mmio.write_dram(65530, b"0123456789"))
                _expect(MemoryError, lambda: mmio.read_dram(65530, 10))
                _expect(MemoryError, lambda: mmio.execute(prog1, 65536))
                _expect(MemoryError, lambda: mmio.execute(prog1, 65520))
                _expect(ValueError, lambda: mmio.write_dram(-1, b"x"))
                _expect(ValueError, lambda: mmio.read_dram(0, -1))
                _expect(ValueError, lambda: mmio.execute(b"", 64))
                _expect(ValueError, lambda: mmio.execute(b"\x00" * 15, 64))
                _expect(ValueError, lambda: mmio.execute(prog1, -1))

            # Use after close raises RuntimeError
            _expect(RuntimeError, lambda: mmio.read_dram(0, 4))
        finally:
            stop_ev.set()
            th.join(timeout=2.0)
        assert not err_holder, f"Mock MMIO thread failed: {err_holder[0]!r}"

        # Execution timeout test (STATUS=0 stuck) + soft-reset timeout test (STATUS=1 stuck)
        ctrl_f.write_bytes(b"\x00" * 4096)
        with NativeBackend(
            kind="mmio",
            ctrl_path=ctrl_f,
            dram_path=dram_f,
            ctrl_size=4096,
            dram_size=65536,
            timeout_ms=40,
        ) as mmio_to:
            t0 = time.monotonic()
            _expect(TimeoutError, lambda: mmio_to.execute(prog1, 64))
            elapsed = time.monotonic() - t0
            assert 0.03 <= elapsed < 2.0, f"Unexpected timeout duration: {elapsed:.3f}s"

        ctrl_f.write_bytes(bytes(init_ctrl))
        with NativeBackend(
            kind="mmio",
            ctrl_path=ctrl_f,
            dram_path=dram_f,
            ctrl_size=4096,
            dram_size=65536,
            timeout_ms=40,
        ) as mmio_rst_to:
            _expect(TimeoutError, lambda: mmio_rst_to.execute(prog1, 64))

        # Invalid MMIO ctrl_size, non-page-aligned dram_offset, invalid dram_mode, and invalid verilator_bin
        _expect(
            ValueError,
            lambda: NativeBackend(kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=0x40, dram_size=4096),
        )
        _expect(
            ValueError,
            lambda: NativeBackend(
                kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=4096, dram_size=4096, dram_offset=64
            ),
        )
        _expect(ValueError, lambda: NativeBackend(kind="sim", dram_mode="", dram_mb=1))
        _expect(ValueError, lambda: NativeBackend(kind="sim", dram_mode="hbm4", dram_mb=1))
        old_env = os.environ.pop("VELTA_VERILATOR_BIN", None)
        try:
            _expect(ValueError, lambda: NativeBackend(kind="verilator", dram_mb=1))
        finally:
            if old_env is not None:
                os.environ["VELTA_VERILATOR_BIN"] = old_env
        _expect(OSError, lambda: NativeBackend(kind="verilator", verilator_bin=tdp / "nonexistent_bin", dram_mb=1))
        _expect(ValueError, lambda: NativeBackend(kind="unknown"))


def test_profiler_sanitizer_and_verify_cli() -> None:
    """VEL-21 Slice 2: Profiler, static+dynamic hardware sanitizer, and 1-command verify CLI [sim]."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from velta.compiler import CompiledGraph, _encode_typed, compile_graph
    from velta.ir import IRGraph
    from velta.isa import Inst, Op, VecOp, WAIT_COMP, WAIT_DMA, encode_program
    from velta.profiler import profile_compiled, profile_program
    from velta.quant import pack_blocks, quantize
    from velta.sanitizer import DynamicSanitizer, sanitize_program, sanitize_static
    from velta.sim import EDGE_LPDDR5X_CFG, RTL_EXACT_CFG, TileSim
    from velta.verify import verify_target

    # 0. Pure-NumPy import isolation check (import velta MUST NEVER import torch)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    iso = subprocess.run(
        [sys.executable, "-c", "import sys, velta; assert 'torch' not in sys.modules; assert len(velta.CANONICAL_OPS) == 25"],
        capture_output=True, text=True, check=False, env=env,
    )
    assert iso.returncode == 0, f"Pure-NumPy import check failed: {iso.stderr}"

    # 1a. Profiler on CompiledGraph with pc_spans IR attribution
    rng = np.random.default_rng(21)
    g = IRGraph("prof_mlp")
    x_t = g.input("x", (1, 64), "bf16")
    w1_t = g.weight("w1", rng.standard_normal((128, 64)).astype(np.float32) * 0.1)
    w2_t = g.weight("w2", rng.standard_normal((64, 128)).astype(np.float32) * 0.1)
    h1 = g.silu(g.linear(x_t, w1_t))
    y_t = g.linear(h1, w2_t)
    g.mark_output(y_t)
    cg = compile_graph(g, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx8")
    assert len(cg.pc_spans) >= 2, f"Expected pc_spans recorded on CompiledGraph, got {cg.pc_spans}"

    x_in = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
    prep = profile_compiled(cg, {"x": x_in})
    assert prep.tag == "[sim]" and prep.cycles > 0 and prep.insts > 0
    assert prep.dram_bw_gbs > 0.0 and prep.dram_bw_pct_roofline > 0.0
    assert prep.icache_misses >= 1 and prep.bank_conflicts == 0
    assert any(":" in h.label for h in prep.hotspots), f"Expected IR op labels in hotspots: {prep.hotspots}"
    tbl = prep.format_table(top=5)
    assert "[sim]" in tbl and "Top-" in tbl and "I-Cache:" in tbl
    jdict = json.loads(prep.to_json())
    assert jdict["cycles"] == prep.cycles and len(jdict["hotspots"]) == len(prep.hotspots)
    ctrace = prep.to_chrome_trace()
    assert ctrace["displayTimeUnit"] == "ns"
    x_evs = [e for e in ctrace["traceEvents"] if e.get("ph") == "X"]
    assert len(x_evs) == len(prep.events) and len(x_evs) > 0
    for ev in x_evs[:5]:
        assert ev["pid"] == 0 and isinstance(ev["tid"], int)
        assert {"pc", "bytes", "flops", "bank_mask"}.issubset(ev["args"].keys())

    # 1b. Profiler on @velta.kernel with double-buffered DMA/MAC overlap
    @velta.kernel
    def overlap_gemm(k: velta.KernelCtx):
        x_d = k.arg("x", (8, 64), "bf16")
        w0_d = k.arg("w0", (64, 64), "mx8")
        w1_d = k.arg("w1", (64, 64), "mx8")
        out_d = k.arg("out", (8, 64), "bf16", output=True)
        sx = k.sram((8, 64), "bf16", bank=0)
        sw0 = k.sram((64, 64), "mx8", bank=1)
        sw1 = k.sram((64, 64), "mx8", bank=2)
        so0 = k.sram((8, 64), "bf16", bank=3)
        so1 = k.sram((8, 64), "bf16", bank=4)
        k.load(sx, x_d, slot=0)
        k.load(sw0, w0_d, slot=0)
        k.wait_dma(slot=0)
        # Overlap DMA loading w1 into bank 2 while MAC computes w0 on banks 0,1,3
        k.load(sw1, w1_d, slot=1)
        k.matmul(sx, sw0, so0)
        k.wait_dma(slot=1)
        k.wait_comp()
        k.matmul(sx, sw1, so1)
        k.wait_comp()
        k.store(out_d, so1, slot=2)
        k.wait_dma(slot=2)

    ck = overlap_gemm.compile(cfg=RTL_EXACT_CFG)
    k_inputs = {
        "x": rng.standard_normal((8, 64)).astype(np.float32) * 0.2,
        "w0": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
        "w1": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
    }
    krep = profile_compiled(ck, k_inputs)
    assert krep.cycles > 0 and krep.dma_pct > 0 and krep.mac_pct > 0
    assert krep.overlap_pct > 0 and krep.bank_conflicts == 0

    # 2. Hardware Sanitizer fault-injection suite
    cfg = RTL_EXACT_CFG
    sram_bytes = cfg.sram_kb * 1024
    bank_sz = cfg.sram_bank_bytes

    # 2a. Valid CompiledGraph and @velta.kernel pass cleanly
    cg_dram = bytearray(max(cg.dram_used, 64))
    for addr, blob in cg.dram_images:
        cg_dram[addr : addr + len(blob)] = blob
    x_addr, x_shp, x_dt = cg.io_addrs["x"]
    raw_x = _encode_typed(x_in.reshape(x_shp), x_dt)
    cg_dram[x_addr : x_addr + len(raw_x)] = raw_x
    s_valid_cg = sanitize_program(cg.program, cg_dram, EDGE_LPDDR5X_CFG)
    assert s_valid_cg.passed and s_valid_cg.bank_conflicts == 0 and s_valid_cg.oob_count == 0
    assert s_valid_cg.uninit_reads == 0 and s_valid_cg.nan_count == 0 and s_valid_cg.inf_count == 0

    ck_dram = bytearray(max(ck.dram_used, 64))
    for addr, blob in ck.dram_images:
        ck_dram[addr : addr + len(blob)] = blob
    for nm, val in k_inputs.items():
        buf = ck.args[nm]
        raw_v = pack_blocks(quantize(val, buf.dtype)) if buf.dtype == "mx8" else _encode_typed(val, buf.dtype)
        ck_dram[buf.addr : buf.addr + len(raw_v)] = raw_v
    s_valid_ck = sanitize_program(ck.program, ck_dram, cfg)
    assert s_valid_ck.passed, s_valid_ck.format_report()

    # 2b. Deliberate bank conflict (DMA_LOAD to bank 0 + MATMUL reading bank 0 without WAIT_DMA)
    bc_dram = bytearray(8192)
    bc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=256),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=bank_sz, dram_addr=256, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x3),
        # Concurrent DMA into bank 0 (offset 512) while MATMUL reads bank 0 (offset 0)
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=512, dram_addr=512, size=2048),
        Inst(op=Op.MATMUL_BF16, dst=2 * bank_sz, src0=0, src1=bank_sz, dim0=4, dim1=4, dim2=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    bc_static = sanitize_static(bc_prog, cfg, dram_bytes=len(bc_dram))
    assert not bc_static.passed and bc_static.bank_conflicts >= 1
    assert any(f.kind == "bank_conflict" for f in bc_static.findings)
    dyn_bc = DynamicSanitizer(cfg)
    sim_bc = TileSim(dram_mb=0, cfg=cfg)
    sim_bc.dram = bytearray(bc_dram)
    sim_bc.run(bc_prog, sanitizer=dyn_bc)
    assert dyn_bc.bank_conflicts >= 1 and any(f.kind == "bank_conflict" for f in dyn_bc.findings)
    bc_both = sanitize_program(bc_prog, bc_dram, cfg)
    assert not bc_both.passed and bc_both.bank_conflicts >= 1

    # 2c. Deliberate static DRAM OOB + dynamic DMA_GATHER DRAM OOB
    oob_dram_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=1024, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    oob_s = sanitize_program(oob_dram_prog, bytearray(512), cfg)
    assert not oob_s.passed and oob_s.oob_count >= 1
    assert any(f.kind == "dram_oob" for f in oob_s.findings)

    gather_dram = bytearray(256)
    gather_dram[0:8] = np.array([0, 99], dtype="<u4").tobytes()  # row 99 * 32B = 3168B > 256B!
    gather_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=16),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.DMA_GATHER, slot=1, sram_addr=bank_sz, dram_addr=0, size=(2 << 12) | 32, stride=0),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    g_static = sanitize_static(gather_prog, cfg, dram_bytes=len(gather_dram))
    assert g_static.passed, f"Static gather check should pass before runtime idx OOB: {g_static.format_report()}"
    g_dyn = sanitize_program(gather_prog, gather_dram, cfg)
    assert not g_dyn.passed and g_dyn.dynamic_checked and g_dyn.oob_count >= 1
    assert any(f.kind == "dram_oob" for f in g_dyn.findings)

    # 2d. Deliberate SRAM OOB
    sram_oob_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=sram_bytes - 16, dram_addr=0, size=64),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_soob = sanitize_program(sram_oob_prog, bytearray(1024), cfg)
    assert not s_soob.passed and s_soob.oob_count >= 1
    assert any(f.kind == "sram_oob" for f in s_soob.findings)

    # 2e. Deliberate uninitialized SRAM read (VEC + DMA_STORE)
    uninit_prog = encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=64, src0=0, dim0=1, dim1=16),
        Inst(op=Op.WAIT, flags=WAIT_COMP),
        Inst(op=Op.DMA_STORE, slot=0, sram_addr=512, dram_addr=0, size=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_uninit = sanitize_program(uninit_prog, bytearray(1024), cfg)
    assert not s_uninit.passed and s_uninit.uninit_reads >= 2
    assert any(f.kind == "uninit_sram_read" for f in s_uninit.findings)

    # 2f. Deliberate NaN / Inf propagation through VEC_ADD into SRAM & DRAM output
    nan_dram = bytearray(1024)
    a_bits = np.array([0x7FC0, 0x7F80, 0x3F80, 0xFF80, 0x3F80, 0x3F80, 0x3F80, 0x3F80], dtype="<u2")  # 1 NaN, 2 Inf
    b_bits = np.full(8, 0x3F80, dtype="<u2")  # 1.0 in BF16
    nan_dram[0:16] = a_bits.tobytes()
    nan_dram[16:32] = b_bits.tobytes()
    nan_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=64, src0=0, src1=16, dim0=1, dim1=8),
        Inst(op=Op.WAIT, flags=WAIT_COMP),
        Inst(op=Op.DMA_STORE, slot=1, sram_addr=64, dram_addr=64, size=16),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_nan = sanitize_program(nan_prog, nan_dram, cfg, output_slices=[("y", 64, 16, "bf16")])
    assert not s_nan.passed and s_nan.nan_count > 0 and s_nan.inf_count > 0
    assert any(f.kind == "nan_inf" for f in s_nan.findings)

    # 2g. Deliberate alignment, invalid dim, missing HALT, and bad program format
    bad_align = sanitize_static(encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=64, src0=1, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_align.passed and any(f.kind == "alignment" and f.severity == "ERROR" for f in bad_align.findings)

    bad_k = sanitize_static(encode_program([
        Inst(op=Op.MATMUL_MX8, dst=2 * bank_sz, src0=0, src1=bank_sz, dim0=1, dim1=32, dim2=17),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_k.passed and any(f.kind == "invalid_dim" for f in bad_k.findings)

    bad_rope = sanitize_static(encode_program([
        Inst(op=Op.ROPE, dst=bank_sz, src0=0, src1=64, dim0=2, dim1=15),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_rope.passed and any(f.kind == "invalid_dim" for f in bad_rope.findings)

    no_halt = sanitize_static(encode_program([Inst(op=Op.WAIT, flags=WAIT_COMP)]), cfg)
    assert not no_halt.passed and any(f.kind == "missing_halt" for f in no_halt.findings)

    bad_fmt = sanitize_static(b"\x00" * 10, cfg)
    assert not bad_fmt.passed and any(f.kind == "program_format" for f in bad_fmt.findings)

    # 3. 1-Command Verification (`verify_target`) across 4 architectures
    for tgt, fmt in (("smollm", "mx8"), ("qwen3.5", "bf16"), ("dit", "mx8"), ("cnn", "bf16")):
        vr = verify_target(tgt, fmt=fmt, cfg=RTL_EXACT_CFG)
        assert vr.passed, f"verify_target({tgt!r}, fmt={fmt!r}) failed:\n{vr.format_table()}"
        assert vr.bank_conflicts_static == 0 and vr.bank_conflicts_runtime == 0
        assert vr.sanitizer_passed and vr.cosine >= 0.99 and "[sim]" in vr.tags

    # 4. Real CLI subprocess tests (profile, sanitize pass & fail, verify)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        trace_p = tdp / "dit_trace.json"
        prof_p = tdp / "dit_prof.json"
        ver_p = tdp / "smollm_verify.json"
        bad_vbin = tdp / "bad_bc.vbin"
        bad_vbin.write_bytes(bc_prog)

        r_prof = subprocess.run(
            [sys.executable, "-m", "velta", "profile", "--target", "dit", "--fmt", "mx8",
             "--chrome-trace", str(trace_p), "--json", str(prof_p)],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_prof.returncode == 0 and "[sim]" in r_prof.stdout, r_prof.stderr
        assert trace_p.is_file() and json.loads(trace_p.read_text())["displayTimeUnit"] == "ns"
        assert prof_p.is_file() and json.loads(prof_p.read_text())["cycles"] > 0

        r_san = subprocess.run(
            [sys.executable, "-m", "velta", "sanitize", "--target", "dit", "--fmt", "mx8"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_san.returncode == 0 and "PASS" in r_san.stdout, r_san.stderr

        r_san_bad = subprocess.run(
            [sys.executable, "-m", "velta", "sanitize", "--target", str(bad_vbin), "--profile", "rtl-exact"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_san_bad.returncode == 1 and "FAIL" in r_san_bad.stdout and "bank_conflict" in r_san_bad.stdout

        r_ver = subprocess.run(
            [sys.executable, "-m", "velta", "verify", "--target", "smollm", "--fmt", "mx8", "--json", str(ver_p)],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_ver.returncode == 0 and "[sim]" in r_ver.stdout and "PASS" in r_ver.stdout, r_ver.stderr
        assert ver_p.is_file() and json.loads(ver_p.read_text())["passed"] is True

    # 5. Adversarial regressions (ULP NaN/Inf/len, overflow verify, stateful slices, interval overlap, subop dedup)
    import math as _math
    import struct as _struct
    import types as _types
    from velta.verify import _raw_ulp_diff, output_slices_for_graph, resolve_target

    # 5a. _raw_ulp_diff corner cases (BF16 + FP32)
    u16 = lambda v: _struct.pack("<H", v)
    u32 = lambda v: _struct.pack("<I", v)
    assert _raw_ulp_diff(u16(0x7FC0), u16(0x7FC0), "bf16") == 0xFFFF   # NaN == NaN -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0x7F7F), "bf16") == 0xFFFF   # +Inf vs max finite -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0xFF80), "bf16") == 0xFFFF   # +Inf vs -Inf -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0x7F80), "bf16") == 0        # +Inf == +Inf -> 0
    assert _raw_ulp_diff(u16(0x0000), u16(0x8000), "bf16") == 0        # +0.0 vs -0.0 -> 0
    assert _raw_ulp_diff(u16(0xBF80), u16(0xBF81), "bf16") == 1        # -1.0 vs -1.0078125 -> 1 ULP
    assert _raw_ulp_diff(u32(0x7FC00000), u32(0x7FC00000), "fp32") == 0x7FFFFFFF
    assert _raw_ulp_diff(u32(0x7F800000), u32(0x7F7FFFFF), "fp32") == 0x7FFFFFFF
    assert _raw_ulp_diff(u32(0x00000000), u32(0x80000000), "fp32") == 0
    assert _raw_ulp_diff(u32(0xBF800000), u32(0xBF800001), "fp32") == 1
    try:
        _raw_ulp_diff(u16(0x3F80), u16(0x3F80) * 2, "bf16")
        raise AssertionError("Expected ValueError for mismatched ULP buffer lengths")
    except ValueError:
        pass

    # 5b. verify_target on overflowing module (x * 1e38 * 1e38) must FAIL with cosine=0.0, max_abs_err=inf
    import torch as _torch
    import torch.nn as _nn

    class _OverflowMod(_nn.Module):
        def forward(self, x: _torch.Tensor) -> _torch.Tensor:
            return (x * 1e38) * 1e38

    _ov_mod_name = "_velta_test_overflow_target"
    _ov_pkg = _types.ModuleType(_ov_mod_name)
    _ov_pkg.make_overflow = lambda: (_OverflowMod().eval(), (_torch.ones(1, 8),))
    sys.modules[_ov_mod_name] = _ov_pkg
    try:
        vr_ov = verify_target(f"{_ov_mod_name}:make_overflow", fmt="bf16", cfg=RTL_EXACT_CFG)
        assert not vr_ov.passed and vr_ov.cosine == 0.0 and _math.isinf(vr_ov.max_abs_err)
    finally:
        sys.modules.pop(_ov_mod_name, None)

    # 5c. output_slices_for_graph on stateful qwen3.5 includes persisted conv_state & rec_state + output
    _, q_vel, q_steps, _ = resolve_target("qwen3.5")
    vm_q = velta.compile(q_vel, q_steps[0], cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    q_slice_names = [nm for nm, _, _, _ in output_slices_for_graph(vm_q.compiled)]
    assert len(q_slice_names) >= 3, f"Expected output + 2 states, got {q_slice_names}"
    assert any("conv_state" in nm for nm in q_slice_names), f"Missing conv_state in {q_slice_names}"
    assert any("rec_state" in nm for nm in q_slice_names), f"Missing rec_state in {q_slice_names}"

    # 5d. Concurrent VEC + MATMUL + DMA on EDGE_LPDDR5X_CFG keeps exact interval overlap <= 100%
    eb = EDGE_LPDDR5X_CFG.sram_bank_bytes
    conc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=4096),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=eb, dram_addr=4096, size=4096),
        Inst(op=Op.DMA_LOAD, slot=2, sram_addr=2 * eb, dram_addr=8192, size=4096),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x7),
        # Launch DMA on bank 4 while MAC uses banks 0,1,3 and VEC uses banks 2,5 concurrently
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * eb, dram_addr=0, size=65536),
        Inst(op=Op.MATMUL_BF16, dst=3 * eb, src0=0, src1=eb, dim0=32, dim1=32, dim2=64),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=5 * eb, src0=2 * eb, dim0=1, dim1=2048),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    crep = profile_program(conc_prog, bytearray(65536), EDGE_LPDDR5X_CFG)
    assert 0.0 <= crep.overlap_pct <= 100.0, f"overlap_pct out of bounds: {crep.overlap_pct}"
    assert crep.overlap_cycles <= min(crep.cycles, crep.dma_cycles)
    assert crep.overlap_cycles > 0

    # 5e. Invalid subop emits exactly 1 finding (no duplicate)
    bad_sub = sanitize_static(encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=99, dst=64, src0=0, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_sub.passed and len(bad_sub.findings) == 1 and bad_sub.findings[0].kind == "invalid_dim"




def test_docs_snippets_runnable() -> None:
    """Execute every fenced Python snippet in README.md and docs/guide.md & guard public repo hygiene."""
    import importlib.util
    import re

    # 1. Zero private-repo leaks across public docs and velta/ package source
    scan_files = [ROOT / "README.md", ROOT / "docs" / "isa.md", ROOT / "docs" / "guide.md"]
    scan_files.extend(sorted((ROOT / "velta").glob("*.py")))
    for fp in scan_files:
        txt = fp.read_text(encoding="utf-8")
        assert "velta-rtl" not in txt, f"Private repo reference 'velta-rtl' leaked in {fp.relative_to(ROOT)}"

    # 2. Extract and run every fenced ```python block in README.md and docs/guide.md
    has_torch = importlib.util.find_spec("torch") is not None
    doc_specs = [(ROOT / "README.md", 2), (ROOT / "docs" / "guide.md", 4)]
    for doc_path, min_blocks in doc_specs:
        txt = doc_path.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\r?\n(.*?)```", txt, flags=re.S)
        assert len(blocks) >= min_blocks, f"{doc_path.name}: expected >= {min_blocks} python blocks, got {len(blocks)}"
        for idx, code in enumerate(blocks, 1):
            needs_torch = (
                "import torch" in code
                or "velta.compile(" in code
                or "velta.verify_target(" in code
                or "resolve_target(" in code
            )
            if needs_torch and not has_torch:
                continue
            ns: dict = {"__name__": "__main__"}
            exec(compile(code, f"{doc_path.name}:python-block-{idx}", "exec"), ns)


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
        test_safetensors_and_gguf_loaders,
        test_real_cached_safetensors_ir,
        test_sim_dma_state_pool_and_loop,
        test_sim_full_real_transformer_layer_bit_exact,
        test_compile_tiled_gemm_prefill_bit_exact,
        test_compile_full_real_model_decode_bw_gate,
        test_compile_paged_kv_gather_bit_exact,
        test_compile_real_vision_and_hybrid_ssm_blocks,
        test_cosim_bundle_export_and_verify,
        test_compile_yolo_conv2d_and_dit_adaln_bit_exact,
        test_fpga_mmio_backend_and_gguf_compiled_decode,
        test_multitile_ring_noc_scaling_real_weights,
        test_compile_sparse_moe_top2_of_8_bit_exact,
        test_compile_hybrid_qwen35_multilayer,
        test_vla_robotics_pipeline_determinism,
        test_fpga_1mb_qwen35_and_scheduler_clamping,
        test_runtime_and_cli_bounds_checks,
        test_scheduler_emit_loop_bit_exact_and_guards,
        test_tiled_flash_attention_4k_ctx_1mb_sram,
        test_fp32_deltanet_state_and_pytorch_parity,
        test_rtl_exact_calibration_and_bank_conflict_stalls,
        test_three_pass_compiler_and_static_bank_proof,
        test_torch_frontend_compile_and_backend,
        test_torch_frontend_architectures_and_quant,
        test_velta_kernel_dsl,
        test_native_libvelta_runtime,
        test_profiler_sanitizer_and_verify_cli,
        test_docs_snippets_runnable,
    ]
    for fn in tests:
        fn()
    print(f"OK ({len(tests)} tests passed)")


if __name__ == "__main__":
    main()
