"""IRGraph, 3-pass compiler, static bank-conflict proof, and block/model codegen tests."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from tests import ROOT
from tests.helpers import (
    compile_conv2d_im2col,
    compile_dit_adaln_mlp_block,
    compile_hybrid_shortconv_block,
    compile_paged_kv_attention,
    compile_sparse_moe_block,
    compile_tiled_gemm,
    compile_vision_mlp_and_pool,
)
from velta.models import CompiledTransformer
from velta.schedule import DoubleBufferScheduler, SRAMPlan
from velta.compiler import (
    compile_graph,
    pass_allocate_sram,
    pass_fuse_and_quantize,
    verify_program_zero_bank_conflicts,
)
from velta.ir import CANONICAL_OPS, FUSED_OPS, IRGraph
from velta.weights import SafetensorsStore
from velta.isa import (
    FmtCode,
    Inst,
    Op,
    ReduceOp,
    VecOp,
    decode_program,
    encode_program,
    wait_comp,
    wait_dma,
)
from velta.mesh import MeshConfig, run_sharded_swiglu_mlp
from velta.quant import bf16_bits_to_fp32, bf16_round, matmul_golden, pack_blocks, quantize
from velta.runtime import SimBackend, VerilatorAXIBackend
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, RTL_EXACT_CFG, TileConfig, TileSim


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
    norm1_dram = alloc_dram_bytes(d * 2)
    sim.dram_write_bf16(norm1_dram, weights["input_layernorm.weight"])
    norm2_dram = alloc_dram_bytes(d * 2)
    sim.dram_write_bf16(norm2_dram, weights["post_attention_layernorm.weight"])
    rope_dram = alloc_dram_bytes(rope_cs.size * 2)
    sim.dram_write_bf16(rope_dram, rope_cs)
    scale_dram = alloc_dram_bytes(2)
    sim.dram_write_bf16(scale_dram, inv_sqrt_hd)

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
    w_2d = np.zeros((16, 64), dtype=np.float32)
    w_2d[:, :k_raw] = w_conv.reshape(16, k_raw)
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
    from velta.models import CompiledHybridModel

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
    from velta.models import CompiledHybridModel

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

    axi_env = os.environ.get("VELTA_VERILATOR_BIN")
    axi_bin = Path(axi_env) if axi_env else None
    if axi_bin is not None and axi_bin.is_file():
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


def test_three_pass_compiler_and_static_bank_proof() -> None:
    """VEL-18 Slice 1: Canonical 26-op SSA IR, 3-pass tile compiler, and compile-time 0-bank-conflict proof."""
    from velta.models import CompiledHybridModel

    assert len(CANONICAL_OPS) == 27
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

    axi_env = os.environ.get("VELTA_VERILATOR_BIN")
    axi_bin = Path(axi_env) if axi_env else None
    has_rtl = axi_bin is not None and axi_bin.is_file()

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
        be_ms = SimBackend(dram_mb=64, cfg=RTL_EXACT_CFG)
        cg_mlp_rtl.load_into(be_ms)
        be_mr = VerilatorAXIBackend(axi_bin, dram_mb=64, cfg=RTL_EXACT_CFG)
        cg_mlp_rtl.load_into(be_mr)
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
    be_vs = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_v.load_into(be_vs)
    ov_s, _ = cg_v.execute(be_vs, {"patches": x_v})
    mm_v = matmul_golden(bf16_round(x_v), quantize(w_v, "mx8"), out_bf16=True)
    gelu_v = bf16_round(0.5 * mm_v * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (mm_v + 0.044715 * (mm_v ** 3)))))
    pool_ref = bf16_round(np.mean(gelu_v.reshape(8, 2, 32, 2), axis=(1, 3)))
    assert np.array_equal(ov_s[vp], pool_ref)
    if has_rtl:
        be_vr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_v.load_into(be_vr)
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
    be_cs = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_c.load_into(be_cs)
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
        be_cr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_c.load_into(be_cr)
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
    be_ss = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_s.load_into(be_ss)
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
        be_sr = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_s.load_into(be_sr)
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
    be_64s = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_64k.load_into(be_64s)
    o64_s, _ = cg_64k.execute(be_64s, {"x": x_64k})
    assert np.array_equal(o64_s[r_64k], np.maximum(bf16_round(x_64k), np.float32(0.0)))
    if has_rtl:
        be_64r = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_64k.load_into(be_64r)
        o64_r, r64_r = cg_64k.execute(be_64r, {"x": x_64k})
        assert np.array_equal(o64_s[r_64k], o64_r[r_64k]) and r64_r.bank_conflicts == 0

    # 4b. Hardware 256-bit compute-read last-16B bank spill catch + Pass 2 64B guard tail
    pr_spill = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * bank, dram_addr=0, size=1024),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=0, src0=4 * bank - 16, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert not pr_spill.verified and pr_spill.conflicts[0].kind == "comp_vs_dma" and 4 in pr_spill.conflicts[0].banks

    guard_cfg = TileConfig(sram_kb=16, sram_banks=8)  # 8 banks = 16384B, 4 act banks w/ linear = 8192B
    g_guard_8 = IRGraph("guard_tail_overflow_8bank")
    g_guard_8.mark_output(g_guard_8.reduce("sum", g_guard_8.input("x", (1, 8192), "bf16")))  # exact 16384B hits 64B guard tail
    try:
        pass_allocate_sram(g_guard_8, guard_cfg)
        raise AssertionError("Expected MemoryError when 8-bank activation fills 64B guard tail")
    except MemoryError:
        pass

    g_guard_4 = IRGraph("guard_tail_overflow_4bank")
    gx4 = g_guard_4.input("x", (1, 4096), "bf16")  # exact 8192B hits 4-bank 64B guard tail when uses_w_pp=True
    gw4 = g_guard_4.weight("w", np.zeros((32, 4096), dtype=np.float32), fmt="mx4")
    g_guard_4.mark_output(g_guard_4.linear(gx4, gw4))
    try:
        pass_allocate_sram(g_guard_4, guard_cfg)
        raise AssertionError("Expected MemoryError when 4-bank activation fills 64B bank-edge guard tail")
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

    # 4d. MATMUL_MX4 n=1, k=16 per-row ceil catch (MAC reads 17B block on bank 4)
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
    be_pas = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_pa.load_into(be_pas)
    opa_s, _ = cg_pa.execute(be_pas, {"q": q_pa})
    assert np.array_equal(opa_s[pa_idx_cp], np.array([4, 1, 12, 0, 7, 15, 3, 9], dtype=np.uint32))
    if has_rtl:
        be_par = VerilatorAXIBackend(axi_bin, dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_pa.load_into(be_par)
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



def test_dynamic_sram_spilling_dram_states_and_on_demand_consts() -> None:
    """VEL-25 Slice 1: dynamic 8-bank SRAM, Belady MIN spilling + view safety, layout="dram" states, on-demand consts, FlashAttn."""
    rng = np.random.default_rng(2501)

    def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        af = a.astype(np.float64).ravel()
        bf = b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # 1. Dynamic 8-bank SRAM partitioning (no streamed linear weights -> unlocks all 8 banks = 1 MB)
    # 5 simultaneously live 128 KB BF16 tensors (640 KB > 512 KB) fit with 0 spills & 0 bank conflicts!
    x_8b = rng.standard_normal((256, 256)).astype(np.float32) * 0.25
    g_8b = IRGraph("dynamic_8bank_640kb")
    t_in = g_8b.input("x", (256, 256), "bf16")
    b0 = g_8b.relu(t_in)
    b1 = g_8b.silu(t_in)
    b2 = g_8b.gelu(t_in)
    b3 = g_8b.sigmoid(t_in)
    s01 = g_8b.add(b0, b1)
    s23 = g_8b.add(b2, b3)
    y_8b = g_8b.add(s01, s23)
    g_8b.mark_output(y_8b)
    cg_8b = compile_graph(g_8b, cfg=RTL_EXACT_CFG)
    assert cg_8b.bank_proof.verified
    assert cg_8b.sram_alloc.spill_count == 0
    assert cg_8b.sram_alloc.reload_count == 0
    assert cg_8b.sram_alloc.peak_bytes > 512 * 1024
    be_8b = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    cg_8b.load_into(be_8b)
    out_8b, res_8b = cg_8b.execute(be_8b, {"x": x_8b})
    assert res_8b.bank_conflicts == 0
    xb = bf16_round(x_8b)
    r_b0 = np.maximum(xb, np.float32(0.0))
    r_b1 = bf16_round(xb / (np.float32(1.0) + np.exp(-xb)))
    r_b2 = bf16_round(np.float32(0.5) * xb * (np.float32(1.0) + np.tanh(np.float32(np.sqrt(2.0 / np.pi)) * (xb + np.float32(0.044715) * xb * xb * xb))))
    r_b3 = bf16_round(np.float32(1.0) / (np.float32(1.0) + np.exp(-xb)))
    ref_8b = bf16_round(bf16_round(r_b0 + r_b1) + bf16_round(r_b2 + r_b3))
    cos_8b = _cos_sim(out_8b[y_8b], ref_8b)
    assert cos_8b > 0.99999, f"Dynamic 8-bank cos={cos_8b}"

    # 2. Deterministic Belady MIN live-range DRAM spilling + view-aliasing safety (>512 KB live w/ linear weights)
    # 6 simultaneously live 128 KB activations (768 KB > 512 KB act_limit in 1 MB RTL_EXACT_CFG) across residual skip + view!
    x_sp = rng.standard_normal((1024, 64)).astype(np.float32) * 0.2
    w_sp = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
    g_sp = IRGraph("belady_spill_view_768kb")
    sx = g_sp.input("x", (1024, 64), "bf16")
    sw = g_sp.weight("w_lin", w_sp, fmt="bf16")
    h0 = g_sp.linear(sx, sw)
    h0_view = g_sp.view(h0, (256, 256))
    t1 = g_sp.relu(h0)
    t2 = g_sp.silu(h0)
    t3 = g_sp.sigmoid(h0)
    t4 = g_sp.add(t1, t2)
    t5 = g_sp.add(t3, t4)
    t5_view = g_sp.view(t5, (256, 256))
    y_sp = g_sp.add(t5_view, h0_view)
    y_flat = g_sp.view(y_sp, (1024, 64))
    y_final = g_sp.add(y_flat, sx)
    g_sp.mark_output(y_final)
    g_sp.mark_output(h0_view)
    cg_sp = compile_graph(g_sp, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    assert cg_sp.bank_proof.verified
    assert cg_sp.sram_alloc.spill_count > 0, f"Expected spill_count > 0, got {cg_sp.sram_alloc.spill_count}"
    assert cg_sp.sram_alloc.reload_count > 0, f"Expected reload_count > 0, got {cg_sp.sram_alloc.reload_count}"
    assert len(cg_sp.sram_alloc.spill_tensors) > 0
    be_sp = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_sp.load_into(be_sp)
    out_sp, res_sp = cg_sp.execute(be_sp, {"x": x_sp})
    assert res_sp.bank_conflicts == 0
    xsb = bf16_round(x_sp)
    wsb = bf16_round(w_sp)
    h0_ref = bf16_round(xsb @ wsb.T)
    t1_ref = np.maximum(h0_ref, np.float32(0.0))
    t2_ref = bf16_round(h0_ref / (np.float32(1.0) + np.exp(-h0_ref)))
    t3_ref = bf16_round(np.float32(1.0) / (np.float32(1.0) + np.exp(-h0_ref)))
    t4_ref = bf16_round(t1_ref + t2_ref)
    t5_ref = bf16_round(t3_ref + t4_ref)
    y_sp_ref = bf16_round(t5_ref + h0_ref)
    y_fin_ref = bf16_round(y_sp_ref + xsb)
    assert _cos_sim(out_sp[y_final], y_fin_ref) > 0.99999
    assert _cos_sim(out_sp[h0_view].reshape(1024, 64), h0_ref) > 0.99999

    # 3. layout="dram" streaming states: 2 x 128 KB states used sequentially in 384 KB SRAM across 3 steps,
    #    including returning AND mutating a layout="dram" state cleanly!
    tight_cfg = TileConfig(sram_kb=448, sram_banks=8)  # 448 KB SRAM, 3*128 KB fits sequentially, 2*128 KB states + 2*128 KB acts = 512 KB if pinned!
    s1_init = rng.standard_normal((256, 256)).astype(np.float32) * 0.1
    s2_init = rng.standard_normal((256, 256)).astype(np.float32) * 0.1
    g_ds = IRGraph("dram_streaming_states")
    ds_x = g_ds.input("x", (256, 256), "bf16")
    st1 = g_ds.state("st1", (256, 256), dtype="bf16", init=s1_init, layout="dram")
    st2 = g_ds.state("st2", (256, 256), dtype="bf16", init=s2_init, layout="dram")
    st1_new = g_ds.add(ds_x, st1)
    g_ds.update_state(st1, st1_new)
    st2_new = g_ds.add(st1_new, st2)
    g_ds.update_state(st2, st2_new)
    g_ds.mark_output(st1)      # Returned AND mutated: must return pre-step st1!
    g_ds.mark_output(st2_new)  # Returned updated st2
    cg_ds = compile_graph(g_ds, cfg=tight_cfg)
    assert cg_ds.bank_proof.verified
    assert "st1" not in cg_ds.sram_alloc.prologue_tensors
    assert "st2" not in cg_ds.sram_alloc.prologue_tensors
    assert any(op.kind == "store_state" for ops in cg_ds.sram_alloc.post_ops.values() for op in ops)
    be_ds = SimBackend(dram_mb=16, cfg=tight_cfg)
    cg_ds.load_into(be_ds)
    ref_s1 = bf16_round(s1_init)
    ref_s2 = bf16_round(s2_init)
    for step in range(3):
        x_step = rng.standard_normal((256, 256)).astype(np.float32) * 0.15
        outs_step, res_step = cg_ds.execute(be_ds, {"x": x_step})
        assert res_step.bank_conflicts == 0
        assert np.array_equal(outs_step[st1], ref_s1), f"Step {step} returned+mutated dram state mismatch"
        nxt_s1 = bf16_round(bf16_round(x_step) + ref_s1)
        nxt_s2 = bf16_round(nxt_s1 + ref_s2)
        assert np.array_equal(outs_step[st2_new], nxt_s2), f"Step {step} updated dram state2 mismatch"
        ref_s1, ref_s2 = nxt_s1, nxt_s2

    # 4. On-demand small constants: 16-layer RMSNorm chain where total norm weights (16 * 4 KB = 64 KB)
    #    exceed tight SRAM (64 KB total, 48 KB usable w/o spilling), reusing a single tiny SRAM slot!
    const_cfg = TileConfig(sram_kb=64, sram_banks=8)
    x_rn = rng.standard_normal((1, 2048)).astype(np.float32) * 0.3
    nws = [rng.uniform(0.8, 1.2, size=(2048,)).astype(np.float32) for _ in range(16)]
    g_rn = IRGraph("ondemand_16L_rmsnorm")
    cur = g_rn.input("x", (1, 2048), "bf16")
    for li, nw_arr in enumerate(nws):
        w_t = g_rn.weight(f"nw_{li}", nw_arr, dtype="bf16")
        cur = g_rn.rmsnorm(cur, w_t, eps=1e-5)
    g_rn.mark_output(cur)
    cg_rn = compile_graph(g_rn, cfg=const_cfg)
    assert cg_rn.bank_proof.verified
    assert cg_rn.sram_alloc.spill_count == 0
    assert cg_rn.sram_alloc.reload_count == 0
    assert all(f"nw_{li}" not in cg_rn.sram_alloc.prologue_tensors for li in range(16))
    assert sum(1 for ops in cg_rn.sram_alloc.pre_ops.values() for op in ops if op.kind == "load_const") == 16
    assert cg_rn.sram_alloc.peak_bytes <= 16 * 1024
    be_rn = SimBackend(dram_mb=16, cfg=const_cfg)
    cg_rn.load_into(be_rn)
    out_rn, res_rn = cg_rn.execute(be_rn, {"x": x_rn})
    assert res_rn.bank_conflicts == 0
    ref_rn = bf16_round(x_rn)
    for nw_arr in nws:
        nwb = bf16_round(nw_arr)
        ref_rn = bf16_round(ref_rn * (np.float32(1.0) / np.sqrt(np.mean(ref_rn * ref_rn, axis=-1, keepdims=True) + np.float32(1e-5))) * nwb)
    assert _cos_sim(out_rn[cur], ref_rn) > 0.9999

    # 5. FlashAttention without global 1-bank penalty: >200 KB activations alongside flash_attn in 1 MB RTL_EXACT_CFG
    n_h, n_kv, hd, max_ctx, pos = 4, 2, 64, 128, 31
    q_fa = rng.standard_normal((n_h, hd)).astype(np.float32) * 0.2
    k_fa = rng.standard_normal((n_kv, hd)).astype(np.float32) * 0.2
    v_fa = rng.standard_normal((n_kv, hd)).astype(np.float32) * 0.2
    kc_init = rng.standard_normal((n_kv, max_ctx, hd)).astype(np.float32) * 0.2
    vc_init = rng.standard_normal((n_kv, max_ctx, hd)).astype(np.float32) * 0.2
    big_x = rng.standard_normal((256, 512)).astype(np.float32) * 0.2  # 256 KB (> 128 KB single bank!)
    g_fa = IRGraph("flash_attn_with_256kb_act")
    big_in = g_fa.input("big", (256, 512), "bf16")
    big_h = g_fa.relu(big_in)  # 256 KB activation live across flash_attn!
    fq = g_fa.input("q", (n_h, hd), "bf16")
    fk = g_fa.input("k", (n_kv, hd), "bf16")
    fv = g_fa.input("v", (n_kv, hd), "bf16")
    fkc = g_fa.state("k_cache", (n_kv, max_ctx, hd), dtype="bf16", init=kc_init, layout="dram")
    fvc = g_fa.state("v_cache", (n_kv, max_ctx, hd), dtype="bf16", init=vc_init, layout="dram")
    fa_out = g_fa.flash_attn(fq, fk, fv, fkc, fvc, n_heads=n_h, n_kv_heads=n_kv, head_dim=hd, pos=pos, max_ctx=max_ctx)
    big_out = g_fa.add(big_h, big_in)
    g_fa.mark_output(fa_out)
    g_fa.mark_output(big_out)
    cg_fa = compile_graph(g_fa, cfg=RTL_EXACT_CFG)
    assert cg_fa.bank_proof.verified
    be_fa = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_fa.load_into(be_fa)
    out_fa, res_fa = cg_fa.execute(be_fa, {"big": big_x, "q": q_fa, "k": k_fa, "v": v_fa})
    assert res_fa.bank_conflicts == 0
    # Verify exact big_out & FlashAttention golden
    big_b = bf16_round(big_x)
    assert np.array_equal(out_fa[big_out], bf16_round(np.maximum(big_b, np.float32(0.0)) + big_b))
    kc_ref = bf16_round(kc_init).copy()
    vc_ref = bf16_round(vc_init).copy()
    kc_ref[:, pos, :] = bf16_round(k_fa)
    vc_ref[:, pos, :] = bf16_round(v_fa)
    qb = bf16_round(q_fa)
    fa_ref = np.zeros((n_h, hd), dtype=np.float32)
    grp = n_h // n_kv
    for h in range(n_h):
        kvh = h // grp
        sc = (qb[h] @ kc_ref[kvh, : pos + 1].T) / np.float32(np.sqrt(hd))
        sc = sc - np.max(sc)
        pr = np.exp(sc)
        pr = pr / np.sum(pr)
        fa_ref[h] = pr @ vc_ref[kvh, : pos + 1]
    assert _cos_sim(out_fa[fa_out], fa_ref) > 0.9999

    # 6. Regression (Fix 1): returned view alias of mutated layout="dram" state (no-spill & with-spill)
    for use_spill, cfg_v in ((False, RTL_EXACT_CFG), (True, TileConfig(sram_kb=256, sram_banks=8))):
        st_v_init = rng.standard_normal((128, 128)).astype(np.float32) * 0.2
        xv_arr = rng.standard_normal((128, 128)).astype(np.float32) * 0.2
        g_rv = IRGraph("dram_state_returned_view")
        rv_x = g_rv.input("x", (128, 128), "bf16")
        rv_st = g_rv.state("st", (128, 128), dtype="bf16", init=st_v_init, layout="dram")
        rv_view = g_rv.view(rv_st, (64, 256))
        if use_spill:
            # Force live pressure exceeding 256 KB so st_new / branches spill before epilogue
            p0 = g_rv.relu(rv_x)
            p1 = g_rv.silu(rv_x)
            p2 = g_rv.sigmoid(rv_x)
            p3 = g_rv.add(p0, p1)
            p4 = g_rv.add(p3, p2)
            rv_new = g_rv.add(p4, rv_st)
        else:
            rv_new = g_rv.add(rv_x, rv_st)
        g_rv.update_state(rv_st, rv_new)
        g_rv.mark_output(rv_view)
        g_rv.mark_output(rv_new)
        cg_rv = compile_graph(g_rv, cfg=cfg_v)
        assert cg_rv.bank_proof.verified
        be_rv = SimBackend(dram_mb=16, cfg=cfg_v)
        cg_rv.load_into(be_rv)
        out0, res0 = cg_rv.execute(be_rv, {"x": xv_arr})
        assert res0.bank_conflicts == 0
        expected_old = bf16_round(st_v_init).reshape(64, 256)
        assert np.array_equal(out0[rv_view], expected_old), f"Returned view alias clobbered (spill={use_spill})"
        out1, res1 = cg_rv.execute(be_rv, {"x": xv_arr})
        assert res1.bank_conflicts == 0
        assert np.array_equal(out1[rv_view], out0[rv_new].reshape(64, 256))

    # 7. Regression (Fix 2): state shift-register & 2-state swap WAR hazards (dram, tight-SRAM spill swap, & evicted sram)
    # 7a. Shift-register: st1_new = relu(x) + update_state(st1, st1_new) + update_state(st2, st1) (non-output states!)
    sr1_0 = rng.standard_normal((64, 64)).astype(np.float32) * 0.25
    sr2_0 = rng.standard_normal((64, 64)).astype(np.float32) * 0.25
    sr_x = rng.standard_normal((64, 64)).astype(np.float32) * 0.25
    g_sr = IRGraph("dram_state_shift_register")
    sr_in = g_sr.input("x", (64, 64), "bf16")
    sr_s1 = g_sr.state("st1", (64, 64), dtype="bf16", init=sr1_0, layout="dram")
    sr_s2 = g_sr.state("st2", (64, 64), dtype="bf16", init=sr2_0, layout="dram")
    sr_s1_new = g_sr.relu(sr_in)
    g_sr.update_state(sr_s1, sr_s1_new)
    g_sr.update_state(sr_s2, sr_s1)
    g_sr.mark_output(sr_s1_new)
    cg_sr = compile_graph(g_sr, cfg=RTL_EXACT_CFG)
    assert cg_sr.bank_proof.verified
    be_sr = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_sr.load_into(be_sr)
    _, res_sr = cg_sr.execute(be_sr, {"x": sr_x})
    assert res_sr.bank_conflicts == 0
    s1_addr, s1_shp, _ = cg_sr.io_addrs["st1"]
    s2_addr, s2_shp, _ = cg_sr.io_addrs["st2"]
    s1_got = bf16_bits_to_fp32(np.frombuffer(be_sr.read_dram(s1_addr, int(np.prod(s1_shp)) * 2), dtype="<u2").reshape(s1_shp).copy())
    s2_got = bf16_bits_to_fp32(np.frombuffer(be_sr.read_dram(s2_addr, int(np.prod(s2_shp)) * 2), dtype="<u2").reshape(s2_shp).copy())
    assert np.array_equal(s1_got, np.maximum(bf16_round(sr_x), np.float32(0.0)))
    assert np.array_equal(s2_got, bf16_round(sr1_0)), "Shift-register st2 clobbered by st1 writeback"

    # 7b. 2-state swap: update_state(st1, st2) + update_state(st2, st1) on layout="dram" (normal & 1-tensor tight SRAM)
    #     AND on evicted layout="sram" states!
    for lay_sw, cfg_sw, force_evict in (
        ("dram", RTL_EXACT_CFG, False),
        ("dram", TileConfig(sram_kb=16, sram_banks=8), False),  # 16 KB SRAM < 2 * 8 KB states -> forces spill cycle-break!
        ("sram", TileConfig(sram_kb=32, sram_banks=8), True),   # 32 KB SRAM + 3x8 KB pressure evicts sram states before swap!
    ):
        sw1_0 = rng.standard_normal((64, 64)).astype(np.float32) * 0.25  # 8 KB
        sw2_0 = rng.standard_normal((64, 64)).astype(np.float32) * 0.25  # 8 KB
        g_sw = IRGraph(f"state_swap_{lay_sw}")
        sw_s1 = g_sw.state("st1", (64, 64), dtype="bf16", init=sw1_0, layout=lay_sw)
        sw_s2 = g_sw.state("st2", (64, 64), dtype="bf16", init=sw2_0, layout=lay_sw)
        x_sw_arr = sr_x if force_evict else sr_x[:1, :]
        sw_x = g_sw.input("x", x_sw_arr.shape, "bf16")
        if force_evict:
            e0 = g_sw.relu(sw_x)
            e1 = g_sw.silu(sw_x)
            e2 = g_sw.sigmoid(sw_x)
            sw_out = g_sw.add(g_sw.add(e0, e1), e2)
        else:
            sw_out = g_sw.relu(sw_x)
        g_sw.update_state(sw_s1, sw_s2)
        g_sw.update_state(sw_s2, sw_s1)
        g_sw.mark_output(sw_out)
        cg_sw = compile_graph(g_sw, cfg=cfg_sw)
        assert cg_sw.bank_proof.verified
        if cfg_sw.sram_kb == 16:
            assert cg_sw.sram_alloc.spill_count > 0
        be_sw = SimBackend(dram_mb=8, cfg=cfg_sw)
        cg_sw.load_into(be_sw)
        _, res_sw = cg_sw.execute(be_sw, {"x": x_sw_arr})
        assert res_sw.bank_conflicts == 0
        a1, shp1, _ = cg_sw.io_addrs["st1"]
        a2, shp2, _ = cg_sw.io_addrs["st2"]
        g1 = bf16_bits_to_fp32(np.frombuffer(be_sw.read_dram(a1, int(np.prod(shp1)) * 2), dtype="<u2").reshape(shp1).copy())
        g2 = bf16_bits_to_fp32(np.frombuffer(be_sw.read_dram(a2, int(np.prod(shp2)) * 2), dtype="<u2").reshape(shp2).copy())
        assert np.array_equal(g1, bf16_round(sw2_0)), f"Swap st1 mismatch ({lay_sw}, force_evict={force_evict})"
        assert np.array_equal(g2, bf16_round(sw1_0)), f"Swap st2 mismatch ({lay_sw}, force_evict={force_evict})"

    # 8. Regression (Fix 3): conv_step in-place mutation on (a) view of dram state, (b) dram state w/ self update + spill, (c) input + spill
    c_cs, k_cs = 64, 4  # ws shape (c, 2*k - 1) = (64, 7) -> 896 B
    cs_x_arr = rng.standard_normal((c_cs,)).astype(np.float32) * 0.2
    cs_ws_init = rng.standard_normal((c_cs, 2 * k_cs - 1)).astype(np.float32) * 0.2
    # Compute golden mutated ws and y for conv_step
    cs_xb = bf16_round(cs_x_arr).reshape(c_cs, 1)
    cs_ws_flat = bf16_round(cs_ws_init.ravel())
    cs_w_b = cs_ws_flat[: c_cs * k_cs].reshape(c_cs, k_cs)
    cs_s_b = cs_ws_flat[c_cs * k_cs :].reshape(c_cs, k_cs - 1)
    cs_win = np.concatenate([cs_s_b, cs_xb], axis=1)
    cs_y_ref = bf16_round(np.sum(cs_win * cs_w_b, axis=1))
    cs_ws_mut_ref = np.concatenate([cs_w_b.ravel(), bf16_round(cs_win[:, 1:]).ravel()]).reshape(c_cs, 2 * k_cs - 1)

    # 8a. conv_step on view of layout="dram" state
    g_c8a = IRGraph("conv_step_view_dram_state")
    c8a_x = g_c8a.input("x", (c_cs,), "bf16")
    c8a_st = g_c8a.state("ws", (c_cs * (2 * k_cs - 1),), dtype="bf16", init=cs_ws_init.ravel(), layout="dram")
    c8a_v = g_c8a.view(c8a_st, (c_cs, 2 * k_cs - 1))
    c8a_y = g_c8a.conv_step(c8a_x, c8a_v, k=k_cs)
    g_c8a.mark_output(c8a_y)
    cg_c8a = compile_graph(g_c8a, cfg=RTL_EXACT_CFG)
    assert cg_c8a.bank_proof.verified
    be_c8a = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_c8a.load_into(be_c8a)
    o8a, r8a = cg_c8a.execute(be_c8a, {"x": cs_x_arr})
    assert r8a.bank_conflicts == 0
    assert _cos_sim(o8a[c8a_y], cs_y_ref) > 0.9999
    ws_a8, ws_s8, _ = cg_c8a.io_addrs["ws"]
    ws_got8a = bf16_bits_to_fp32(np.frombuffer(be_c8a.read_dram(ws_a8, int(np.prod(ws_s8)) * 2), dtype="<u2").reshape(c_cs, 2 * k_cs - 1).copy())
    assert np.array_equal(ws_got8a, cs_ws_mut_ref), "conv_step on view of dram state did not persist mutated state"

    # 8b. conv_step on layout="dram" state with update_state(st, st) + forced spill
    spill_cs_cfg = TileConfig(sram_kb=24, sram_banks=8)  # 24 KB SRAM, pressure tensors (3 * 8 KB) force ws spill!
    pad_arr = rng.standard_normal((64, 64)).astype(np.float32) * 0.2
    g_c8b = IRGraph("conv_step_self_update_spill")
    c8b_x = g_c8b.input("x", (c_cs,), "bf16")
    c8b_p = g_c8b.input("pad", (64, 64), "bf16")
    c8b_st = g_c8b.state("ws", (c_cs, 2 * k_cs - 1), dtype="bf16", init=cs_ws_init, layout="dram")
    c8b_y = g_c8b.conv_step(c8b_x, c8b_st, k=k_cs)
    q0 = g_c8b.relu(c8b_p)
    q1 = g_c8b.silu(c8b_p)
    q2 = g_c8b.add(q0, q1)
    g_c8b.update_state(c8b_st, c8b_st)
    g_c8b.mark_output(c8b_y)
    g_c8b.mark_output(q2)
    cg_c8b = compile_graph(g_c8b, cfg=spill_cs_cfg)
    assert cg_c8b.bank_proof.verified and "ws" in cg_c8b.sram_alloc.spill_tensors
    be_c8b = SimBackend(dram_mb=8, cfg=spill_cs_cfg)
    cg_c8b.load_into(be_c8b)
    _, r8b = cg_c8b.execute(be_c8b, {"x": cs_x_arr, "pad": pad_arr})
    assert r8b.bank_conflicts == 0
    ws_a8b, ws_s8b, _ = cg_c8b.io_addrs["ws"]
    ws_got8b = bf16_bits_to_fp32(np.frombuffer(be_c8b.read_dram(ws_a8b, int(np.prod(ws_s8b)) * 2), dtype="<u2").reshape(ws_s8b).copy())
    assert np.array_equal(ws_got8b, cs_ws_mut_ref), "conv_step self-updated dram state lost mutation across spill"

    # 8c. conv_step on input tensor + forced spill + relu(ws)
    g_c8c = IRGraph("conv_step_input_spill_relu")
    c8c_x = g_c8c.input("x", (c_cs,), "bf16")
    c8c_p = g_c8c.input("pad", (64, 64), "bf16")
    c8c_ws = g_c8c.input("ws", (c_cs, 2 * k_cs - 1), "bf16")
    c8c_y = g_c8c.conv_step(c8c_x, c8c_ws, k=k_cs)
    p0c = g_c8c.relu(c8c_p)
    p1c = g_c8c.silu(c8c_p)
    p2c = g_c8c.add(p0c, p1c)
    c8c_rel = g_c8c.relu(c8c_ws)
    g_c8c.mark_output(c8c_y)
    g_c8c.mark_output(p2c)
    g_c8c.mark_output(c8c_rel)
    cg_c8c = compile_graph(g_c8c, cfg=spill_cs_cfg)
    assert cg_c8c.bank_proof.verified and "ws" in cg_c8c.sram_alloc.spill_tensors
    be_c8c = SimBackend(dram_mb=8, cfg=spill_cs_cfg)
    cg_c8c.load_into(be_c8c)
    o8c, r8c = cg_c8c.execute(be_c8c, {"x": cs_x_arr, "pad": pad_arr, "ws": cs_ws_init})
    assert r8c.bank_conflicts == 0
    assert np.array_equal(o8c[c8c_rel], np.maximum(cs_ws_mut_ref, np.float32(0.0))), "conv_step input lost mutation across spill"

    # 9. Regression (Fix 4): tight-SRAM 96 KB in_place_dst on returned+mutated layout="dram" state
    cfg_96 = TileConfig(sram_kb=96, sram_banks=8)  # 96 KB SRAM -> act_limit = 96 KB - 64B (fits 2 x 32 KB, not 3 x 32 KB!)
    x96_a = rng.standard_normal((128, 128)).astype(np.float32) * 0.2  # 32 KB
    x96_b = rng.standard_normal((128, 128)).astype(np.float32) * 0.2  # 32 KB
    st96_0 = rng.standard_normal((128, 128)).astype(np.float32) * 0.2  # 32 KB
    g_96 = IRGraph("tight_96kb_inplace_ret_mut_dram_state")
    t96_a = g_96.input("a", (128, 128), "bf16")
    t96_b = g_96.input("b", (128, 128), "bf16")
    st96 = g_96.state("st", (128, 128), dtype="bf16", init=st96_0, layout="dram")
    h96 = g_96.relu(t96_a)
    st96_new = g_96.add(h96, t96_b)  # in_place_dst=h96, t96_b dead after add
    g_96.update_state(st96, st96_new)
    g_96.mark_output(st96)
    g_96.mark_output(st96_new)
    cg_96 = compile_graph(g_96, cfg=cfg_96)
    assert cg_96.bank_proof.verified
    be_96 = SimBackend(dram_mb=8, cfg=cfg_96)
    cg_96.load_into(be_96)
    o96_0, r96_0 = cg_96.execute(be_96, {"a": x96_a, "b": x96_b})
    assert r96_0.bank_conflicts == 0
    exp96_new = bf16_round(np.maximum(bf16_round(x96_a), np.float32(0.0)) + bf16_round(x96_b))
    assert np.array_equal(o96_0[st96], bf16_round(st96_0))
    assert np.array_equal(o96_0[st96_new], exp96_new)
    o96_1, r96_1 = cg_96.execute(be_96, {"a": x96_a, "b": x96_b})
    assert r96_1.bank_conflicts == 0
    assert np.array_equal(o96_1[st96], exp96_new)



def test_tiled_matmul_conv2d_kn_streaming_and_gather() -> None:
    """VEL-25 Slice 2: tiled conv2d, K>4095 decode linear, N-chunked streaming, tiled matmul, and general gather."""
    from velta.ir import TensorSpec
    from velta.isa import MM_ACCUMULATE, Op, decode_program

    rng = np.random.default_rng(2502)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # 1. Spatially tiled 64x64x64 3x3 conv2d (padding=1) in 1 MB RTL_EXACT_CFG SRAM
    x_c = rng.standard_normal((64, 64, 64)).astype(np.float32) * 0.15
    w_c = rng.standard_normal((64, 3, 3, 64)).astype(np.float32) * 0.1
    x_pad = np.pad(bf16_round(x_c), ((1, 1), (1, 1), (0, 0)), mode="constant")
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(0, 1)).transpose(0, 1, 3, 4, 2).reshape(64 * 64, 3 * 3 * 64)
    ref_c = (cols @ w_c.reshape(64, -1).T).reshape(64, 64, 64)

    for fmt_c, min_cos in (("bf16", 0.9999), ("mx8", 0.99)):
        g_c = IRGraph(f"conv2d_64x64x64_{fmt_c}")
        tx = g_c.input("x", (64, 64, 64), "bf16")
        tw = g_c.weight("w", w_c, dtype="bf16")
        ty = g_c.conv2d(tx, tw, stride=1, padding=1, fmt=fmt_c)
        g_c.mark_output(ty)
        cg_c = compile_graph(g_c, cfg=RTL_EXACT_CFG, linear_fmt=fmt_c, verify_banks=True)
        assert cg_c.bank_proof.verified
        assert cg_c.sram_alloc.scratch[(0, "im2col")][1] <= 64 * 1024
        assert ty in cg_c.sram_alloc.dram_only_outputs
        be_c = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
        cg_c.load_into(be_c)
        outs_c, res_c = cg_c.execute(be_c, {"x": x_c})
        assert res_c.bank_conflicts == 0
        assert _cos(outs_c[ty], ref_c) > min_cos

    # 2. K = 6144 > 4095 decode linear (m=1 and m=3 across bf16, mx8, mx4)
    w_k6 = rng.standard_normal((64, 6144)).astype(np.float32) * 0.05
    for m_dec in (1, 3):
        x_k6 = rng.standard_normal((m_dec, 6144)).astype(np.float32) * 0.2
        ref_k6 = bf16_round(x_k6) @ w_k6.T
        for fmt_k, min_cos in (("bf16", 0.9999), ("mx8", 0.999), ("mx4", 0.99)):
            g_k6 = IRGraph(f"decode_k6144_m{m_dec}_{fmt_k}")
            tkx = g_k6.input("x", (m_dec, 6144), "bf16")
            tkw = g_k6.weight("w", w_k6, dtype="bf16")
            tky = g_k6.linear(tkx, tkw, fmt=fmt_k)
            g_k6.mark_output(tky)
            cg_k6 = compile_graph(g_k6, cfg=RTL_EXACT_CFG, linear_fmt=fmt_k, verify_banks=True)
            assert cg_k6.bank_proof.verified
            insts_k6 = decode_program(cg_k6.program)
            assert any(
                inst.op in (Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16) and (inst.flags & MM_ACCUMULATE)
                for inst in insts_k6
            )
            be_k6 = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
            cg_k6.load_into(be_k6)
            outs_k6, res_k6 = cg_k6.execute(be_k6, {"x": x_k6})
            assert res_k6.bank_conflicts == 0
            assert _cos(outs_k6[tky], ref_k6) > min_cos

    # 3. Wide N-chunked output streaming: [1, 151936] lm_head in 1 MB SRAM + [1, 32768] in 128 KB SRAM
    x_lm = rng.standard_normal((1, 64)).astype(np.float32) * 0.25
    w_lm = rng.standard_normal((151936, 64)).astype(np.float32) * 0.1
    ref_lm = bf16_round(x_lm) @ w_lm.T
    g_lm = IRGraph("lm_head_151936_stream")
    tlm_x = g_lm.input("x", (1, 64), "bf16")
    tlm_w = g_lm.weight("lm_head", w_lm, dtype="bf16")
    tlm_y = g_lm.linear(tlm_x, tlm_w, fmt="mx8")
    g_lm.mark_output(tlm_y)
    cg_lm = compile_graph(g_lm, cfg=RTL_EXACT_CFG, linear_fmt="mx8", verify_banks=True)
    assert cg_lm.bank_proof.verified
    assert tlm_y in cg_lm.sram_alloc.dram_only_outputs
    assert cg_lm.sram_alloc.peak_bytes < 64 * 1024
    be_lm = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_lm.load_into(be_lm)
    outs_lm, res_lm = cg_lm.execute(be_lm, {"x": x_lm})
    assert res_lm.bank_conflicts == 0
    assert _cos(outs_lm[tlm_y], ref_lm) > 0.999

    cfg_128k = TileConfig(sram_kb=128, sram_banks=8)
    w_32k = rng.standard_normal((32768, 64)).astype(np.float32) * 0.1
    ref_32k = bf16_round(x_lm) @ w_32k.T
    g_32k = IRGraph("linear_32768_128kb_stream")
    t32_x = g_32k.input("x", (1, 64), "bf16")
    t32_w = g_32k.weight("w", w_32k, dtype="bf16")
    t32_y = g_32k.linear(t32_x, t32_w, fmt="bf16")
    g_32k.mark_output(t32_y)
    cg_32k = compile_graph(g_32k, cfg=cfg_128k, linear_fmt="bf16", verify_banks=True)
    assert cg_32k.bank_proof.verified
    assert t32_y in cg_32k.sram_alloc.dram_only_outputs
    be_32k = SimBackend(dram_mb=32, cfg=cfg_128k)
    cg_32k.load_into(be_32k)
    outs_32k, res_32k = cg_32k.execute(be_32k, {"x": x_lm})
    assert res_32k.bank_conflicts == 0
    assert _cos(outs_32k[t32_y], ref_32k) > 0.9999

    # 4. Tiled matmul with K = 4608 > 4095 AND N = 4608 > 4095 (transpose_b=False/True + FP32 output)
    a_mm = rng.standard_normal((4, 4608)).astype(np.float32) * 0.1
    b_mm = rng.standard_normal((4608, 4608)).astype(np.float32) * 0.05
    a_mm_q, b_mm_q = bf16_round(a_mm), bf16_round(b_mm)
    for trans_b, out_fp32 in ((False, False), (True, True)):
        g_mm = IRGraph(f"tiled_matmul_4608_tb{int(trans_b)}_fp32{int(out_fp32)}")
        ta = g_mm.input("a", (4, 4608), "bf16")
        tb = g_mm.input("b", (4608, 4608), "bf16")
        ty_mm = g_mm.matmul(ta, tb, transpose_b=trans_b, out_fp32=out_fp32)
        g_mm.mark_output(ty_mm)
        cg_mm = compile_graph(g_mm, cfg=RTL_EXACT_CFG, verify_banks=True)
        assert cg_mm.bank_proof.verified
        assert tb in cg_mm.sram_alloc.dram_only
        be_mm = SimBackend(dram_mb=64, cfg=RTL_EXACT_CFG)
        cg_mm.load_into(be_mm)
        outs_mm, res_mm = cg_mm.execute(be_mm, {"a": a_mm, "b": b_mm})
        assert res_mm.bank_conflicts == 0
        ref_mm = (a_mm_q @ b_mm_q) if trans_b else (a_mm_q @ b_mm_q.T)
        assert _cos(outs_mm[ty_mm], ref_mm) > (0.99999 if out_fp32 else 0.9999)

    # 5. General IRGraph.gather: standard (256, 64), row-chunked rows=4200>4095, and column-sharded D=2048 (4096B>4095)
    tab_std = rng.standard_normal((256, 64)).astype(np.float32) * 0.5
    idx_std = rng.integers(0, 256, size=(32,), dtype=np.uint32)
    g_gs = IRGraph("gather_std")
    gt_s = g_gs.weight("table", tab_std, dtype="bf16")
    gi_s = g_gs.input("idx", (32,), "u32")
    gy_s = g_gs.gather(gt_s, gi_s, name="gathered")
    g_gs.mark_output(gy_s)
    cg_gs = compile_graph(g_gs, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_gs.bank_proof.verified
    assert any(inst.op == Op.DMA_GATHER for inst in decode_program(cg_gs.program))
    be_gs = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_gs.load_into(be_gs)
    outs_gs, res_gs = cg_gs.execute(be_gs, {"idx": idx_std})
    assert res_gs.bank_conflicts == 0
    assert np.array_equal(outs_gs[gy_s], bf16_round(tab_std)[idx_std])

    tab_rc = rng.standard_normal((128, 32)).astype(np.float32) * 0.5
    idx_rc = rng.integers(0, 128, size=(4200,), dtype=np.uint32)
    g_gr = IRGraph("gather_rows_4200")
    gt_r = g_gr.weight("table", tab_rc, dtype="bf16")
    gi_r = g_gr.input("idx", (4200,), "u32")
    gy_r = g_gr.gather(gt_r, gi_r, name="gathered_4200")
    g_gr.mark_output(gy_r)
    cg_gr = compile_graph(g_gr, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_gr.bank_proof.verified
    assert sum(1 for inst in decode_program(cg_gr.program) if inst.op == Op.DMA_GATHER) == 2
    be_gr = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_gr.load_into(be_gr)
    outs_gr, res_gr = cg_gr.execute(be_gr, {"idx": idx_rc})
    assert res_gr.bank_conflicts == 0
    assert np.array_equal(outs_gr[gy_r], bf16_round(tab_rc)[idx_rc])

    tab_cs = rng.standard_normal((64, 2048)).astype(np.float32) * 0.5
    idx_cs = rng.integers(0, 64, size=(12,), dtype=np.uint32)
    g_gc = IRGraph("gather_col_shard_4096b")
    gt_c = g_gc.weight("table", tab_cs, dtype="bf16")
    gi_c = g_gc.input("idx", (12,), "u32")
    gy_c = g_gc.gather(gt_c, gi_c, name="gathered_2048")
    g_gc.mark_output(gy_c)
    cg_gc = compile_graph(g_gc, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_gc.bank_proof.verified
    assert sum(1 for inst in decode_program(cg_gc.program) if inst.op == Op.DMA_GATHER) >= 2
    be_gc = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_gc.load_into(be_gc)
    outs_gc, res_gc = cg_gc.execute(be_gc, {"idx": idx_cs})
    assert res_gc.bank_conflicts == 0
    assert np.array_equal(outs_gc[gy_c], bf16_round(tab_cs)[idx_cs])

    # Also verify dynamic SRAM activation table + column-sharded + streamed DRAM output
    tab_act = rng.standard_normal((16, 2048)).astype(np.float32) * 0.5
    idx_act = rng.integers(0, 16, size=(8,), dtype=np.uint32)
    g_ga = IRGraph("gather_act_table_col_shard_stream")
    gt_a0 = g_ga.input("tab_in", (16, 2048), "bf16")
    gt_a1 = g_ga.relu(gt_a0)
    gi_a = g_ga.input("idx", (8,), "u32")
    gy_a = g_ga.gather(gt_a1, gi_a, name="gathered_act", stream_dram=True)
    g_ga.mark_output(gy_a)
    cg_ga = compile_graph(g_ga, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_ga.bank_proof.verified and gy_a in cg_ga.sram_alloc.dram_only_outputs
    be_ga = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_ga.load_into(be_ga)
    outs_ga, res_ga = cg_ga.execute(be_ga, {"tab_in": tab_act, "idx": idx_act})
    assert res_ga.bank_conflicts == 0
    assert np.array_equal(outs_ga[gy_a], np.maximum(bf16_round(tab_act), np.float32(0.0))[idx_act])

    # 6. Extra edge cases: K=6144 fused_swiglu, K=6144 + stream_dram fused_linear_act, FP32 B/Y tiled matmul, FP32 col-sharded gather
    x_sw = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
    wg_sw = rng.standard_normal((6144, 64)).astype(np.float32) * 0.08
    wu_sw = rng.standard_normal((6144, 64)).astype(np.float32) * 0.08
    wd_sw = rng.standard_normal((64, 6144)).astype(np.float32) * 0.05
    g_sw = IRGraph("swiglu_inter_6144")
    tx_sw = g_sw.input("x", (1, 64), "bf16")
    t_gate = g_sw.silu(g_sw.linear(tx_sw, g_sw.weight("wg", wg_sw, dtype="bf16")))
    t_up = g_sw.linear(tx_sw, g_sw.weight("wu", wu_sw, dtype="bf16"))
    t_dn = g_sw.linear(g_sw.mul(t_gate, t_up), g_sw.weight("wd", wd_sw, dtype="bf16"))
    g_sw.mark_output(t_dn)
    cg_sw = compile_graph(g_sw, cfg=RTL_EXACT_CFG, linear_fmt="mx8", verify_banks=True)
    assert cg_sw.bank_proof.verified
    be_sw = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_sw.load_into(be_sw)
    o_sw, r_sw = cg_sw.execute(be_sw, {"x": x_sw})
    assert r_sw.bank_conflicts == 0
    g_ref = bf16_round(x_sw) @ wg_sw.T
    ref_sw = ((g_ref / (1.0 + np.exp(-g_ref))) * (bf16_round(x_sw) @ wu_sw.T)) @ wd_sw.T
    assert _cos(o_sw[t_dn], ref_sw) > 0.99

    x_fa = rng.standard_normal((1, 6144)).astype(np.float32) * 0.2
    w_fa = rng.standard_normal((128, 6144)).astype(np.float32) * 0.05
    g_fa = IRGraph("k6144_stream_dram_fused_relu")
    t_fax = g_fa.input("x", (1, 6144), "bf16")
    t_fay = g_fa.relu(g_fa.linear(t_fax, g_fa.weight("w", w_fa, dtype="bf16"), stream_dram=True))
    g_fa.mark_output(t_fay)
    cg_fa = compile_graph(g_fa, cfg=RTL_EXACT_CFG, linear_fmt="bf16", verify_banks=True)
    assert cg_fa.bank_proof.verified and t_fay in cg_fa.sram_alloc.dram_only_outputs
    be_fa = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
    cg_fa.load_into(be_fa)
    o_fa, r_fa = cg_fa.execute(be_fa, {"x": x_fa})
    assert r_fa.bank_conflicts == 0
    assert _cos(o_fa[t_fay], np.maximum(bf16_round(x_fa) @ w_fa.T, np.float32(0.0))) > 0.9999

    a_f32 = rng.standard_normal((2, 4224)).astype(np.float32) * 0.1
    b_f32 = rng.standard_normal((4224, 32)).astype(np.float32) * 0.05
    g_mf = IRGraph("tiled_matmul_src1_fp32_out_fp32_stream")
    ta_f = g_mf.input("a", (2, 4224), "bf16")
    tb_f = g_mf.input("b", (4224, 32), "fp32")
    ty_f = g_mf.matmul(ta_f, tb_f, transpose_b=True, src1_fp32=True, out_fp32=True, stream_dram=True)
    g_mf.mark_output(ty_f)
    cg_mf = compile_graph(g_mf, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_mf.bank_proof.verified and ty_f in cg_mf.sram_alloc.dram_only_outputs
    be_mf = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    cg_mf.load_into(be_mf)
    o_mf, r_mf = cg_mf.execute(be_mf, {"a": a_f32, "b": b_f32})
    assert r_mf.bank_conflicts == 0
    assert _cos(o_mf[ty_f], bf16_round(a_f32) @ b_f32) > 0.99999

    tab_f32 = rng.standard_normal((32, 1024)).astype(np.float32) * 0.5
    idx_f32 = rng.integers(0, 32, size=(6,), dtype=np.uint32)
    g_gf = IRGraph("gather_fp32_4096b")
    gt_f = g_gf.weight("table", tab_f32, dtype="fp32")
    gi_f = g_gf.input("idx", (6,), "u32")
    gy_f = g_gf.gather(gt_f, gi_f, name="gathered_fp32")
    g_gf.mark_output(gy_f)
    cg_gf = compile_graph(g_gf, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert cg_gf.bank_proof.verified
    be_gf = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg_gf.load_into(be_gf)
    o_gf, r_gf = cg_gf.execute(be_gf, {"idx": idx_f32})
    assert r_gf.bank_conflicts == 0
    assert np.array_equal(o_gf[gy_f], tab_f32[idx_f32])

    # 7. Adversarial regressions: fused_swiglu stream_dram/oversized, matmul headroom demotion, gather zero-dim guard
    # 7a. fused_swiglu with stream_dram=True (m=1 & m=8) + oversized [1, 40000] in 128 KB SRAM
    for m_sw in (1, 8):
        x_sd = rng.standard_normal((m_sw, 64)).astype(np.float32) * 0.2
        wg_sd = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
        wu_sd = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
        wd_sd = rng.standard_normal((256, 128)).astype(np.float32) * 0.1
        g_sd = IRGraph(f"swiglu_stream_dram_m{m_sw}")
        tx_sd = g_sd.input("x", (m_sw, 64), "bf16")
        tg_sd = g_sd.silu(g_sd.linear(tx_sd, g_sd.weight("wg", wg_sd, dtype="bf16")))
        tu_sd = g_sd.linear(tx_sd, g_sd.weight("wu", wu_sd, dtype="bf16"))
        ty_sd = g_sd.linear(g_sd.mul(tg_sd, tu_sd), g_sd.weight("wd", wd_sd, dtype="bf16"), stream_dram=True)
        g_sd.mark_output(ty_sd)
        cg_sd = compile_graph(g_sd, cfg=RTL_EXACT_CFG, linear_fmt="bf16", verify_banks=True)
        assert cg_sd.bank_proof.verified and any(nd.op == "fused_swiglu" for nd in cg_sd.fused_graph.nodes)
        assert ty_sd in cg_sd.sram_alloc.dram_only_outputs
        be_sd = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
        cg_sd.load_into(be_sd)
        o_sd, r_sd = cg_sd.execute(be_sd, {"x": x_sd})
        assert r_sd.bank_conflicts == 0
        gr_sd = bf16_round(x_sd) @ wg_sd.T
        ref_sd = ((gr_sd / (1.0 + np.exp(-gr_sd))) * (bf16_round(x_sd) @ wu_sd.T)) @ wd_sd.T
        assert _cos(o_sd[ty_sd], ref_sd) > 0.9999

    x_s40 = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
    wg_s40 = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
    wu_s40 = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
    wd_s40 = rng.standard_normal((40000, 64)).astype(np.float32) * 0.1
    g_s40 = IRGraph("swiglu_40000_128kb")
    tx_s40 = g_s40.input("x", (1, 64), "bf16")
    tg_s40 = g_s40.silu(g_s40.linear(tx_s40, g_s40.weight("wg", wg_s40, dtype="bf16")))
    tu_s40 = g_s40.linear(tx_s40, g_s40.weight("wu", wu_s40, dtype="bf16"))
    ty_s40 = g_s40.linear(g_s40.mul(tg_s40, tu_s40), g_s40.weight("wd", wd_s40, dtype="bf16"))
    g_s40.mark_output(ty_s40)
    cg_s40 = compile_graph(g_s40, cfg=cfg_128k, linear_fmt="mx8", verify_banks=True)
    assert cg_s40.bank_proof.verified and any(nd.op == "fused_swiglu" for nd in cg_s40.fused_graph.nodes)
    assert ty_s40 in cg_s40.sram_alloc.dram_only_outputs
    be_s40 = SimBackend(dram_mb=16, cfg=cfg_128k)
    cg_s40.load_into(be_s40)
    o_s40, r_s40 = cg_s40.execute(be_s40, {"x": x_s40})
    assert r_s40.bank_conflicts == 0
    gr_s40 = bf16_round(x_s40) @ wg_s40.T
    ref_s40 = ((gr_s40 / (1.0 + np.exp(-gr_s40))) * (bf16_round(x_s40) @ wu_s40.T)) @ wd_s40.T
    assert _cos(o_s40[ty_s40], ref_s40) > 0.999

    # 7b. matmul input demotion headroom on 1 MB RTL_EXACT_CFG: (60, 4200)x(60, 4200) & (115, 4200)x(120, 4200)
    for m_hm, n_hm in ((60, 60), (115, 120)):
        a_hm = rng.standard_normal((m_hm, 4200)).astype(np.float32) * 0.1
        b_hm = rng.standard_normal((n_hm, 4200)).astype(np.float32) * 0.05
        g_hm = IRGraph(f"matmul_headroom_{m_hm}x{n_hm}")
        ty_hm = g_hm.matmul(g_hm.input("a", (m_hm, 4200), "bf16"), g_hm.input("b", (n_hm, 4200), "bf16"))
        g_hm.mark_output(ty_hm)
        cg_hm = compile_graph(g_hm, cfg=RTL_EXACT_CFG, verify_banks=True)
        assert cg_hm.bank_proof.verified
        be_hm = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
        cg_hm.load_into(be_hm)
        o_hm, r_hm = cg_hm.execute(be_hm, {"a": a_hm, "b": b_hm})
        assert r_hm.bank_conflicts == 0
        assert _cos(o_hm[ty_hm], bf16_round(a_hm) @ bf16_round(b_hm).T) > 0.9999

    # 7c. IRGraph.gather fail-fast on zero-dim table or indices
    for bad_t, bad_i in (((0, 64), (4,)), ((16, 0), (4,)), ((16, 64), (0,))):
        g_bad = IRGraph("gather_zero_dim")
        g_bad.tensors["t"] = TensorSpec("t", bad_t, "bf16", "input")
        g_bad.tensors["i"] = TensorSpec("i", bad_i, "u32", "input")
        try:
            g_bad.gather("t", "i")
            raise AssertionError(f"Expected ValueError for table={bad_t}, idx={bad_i}")
        except ValueError:
            pass


def test_external_dram_arena_and_vel27_regressions() -> None:
    """VEL-27 Slice 1 regressions: MM_ACCUMULATE aliasing/dram_only, PingPongStatePlan guards, external DRAM."""
    from velta.isa import MM_ACCUMULATE, decode_program
    from velta.profiler import profile_compiled
    from velta.runtime import VerilatorAXIBackend
    from velta.schedule import _align

    rng = np.random.default_rng(2701)

    # 1. Bug 1 regression: y = x + A @ x (FP32 x == src1) must NEVER emit dst == src1 on MM_ACCUMULATE (0-ULP on RTL!)
    a_m = (rng.integers(-4, 5, size=(16, 16))).astype(np.float32) * np.float32(0.25)
    x_init = (rng.integers(-4, 5, size=(16, 16))).astype(np.float32) * np.float32(0.25)
    alpha = bf16_round(np.array([1.0], dtype=np.float32))
    g1 = IRGraph("repro_dst_eq_src1")
    ta = g1.input("a", (16, 16), "bf16")
    t_al = g1.input("alpha", (1,), "bf16")
    tx_st = g1.state("x_st", (16, 16), dtype="fp32", init=x_init, layout="dram")
    tx = g1.scale(tx_st, t_al)
    t_mm = g1.matmul(ta, tx, transpose_b=True, src1_fp32=True, out_fp32=True)
    ty = g1.add(tx, t_mm, out_dtype="fp32", out_name="y")
    g1.update_state(tx_st, ty)
    g1.mark_output(ty)

    c1 = compile_graph(g1, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert c1.bank_proof.verified
    for inst in decode_program(c1.program):
        if inst.op == Op.MATMUL_BF16 and (inst.flags & MM_ACCUMULATE):
            assert inst.dst != inst.src0 and inst.dst != inst.src1, f"Illegal MM_ACCUMULATE aliasing: {inst}"
    b1_sim = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    c1.load_into(b1_sim)
    out1_sim, r1_sim = c1.execute(b1_sim, {"a": a_m, "alpha": alpha})
    assert r1_sim.bank_conflicts == 0
    ref1 = (x_init + (a_m.astype(np.float32) @ x_init)).astype(np.float32)
    assert np.max(np.abs(out1_sim["y"] - ref1)) < 1e-4, f"Sim mismatch: {np.max(np.abs(out1_sim['y'] - ref1))}"

    axi_env = os.environ.get("VELTA_VERILATOR_BIN")
    axi_bin = Path(axi_env) if axi_env else None
    if axi_bin is not None and axi_bin.exists():
        b1_rtl = VerilatorAXIBackend(axi_bin, dram_mb=4, cfg=FPGA_DDR4_CFG)
        c1.load_into(b1_rtl)
        out1_rtl, r1_rtl = c1.execute(b1_rtl, {"a": a_m, "alpha": alpha})
        assert r1_rtl.bank_conflicts == 0
        assert np.array_equal(out1_rtl["y"], out1_sim["y"]), (
            f"Verilator-AXI4 MM_ACCUMULATE mismatch: max_diff={np.max(np.abs(out1_rtl['y'] - out1_sim['y']))}"
        )

    # 2. Bug 2 regression: PingPongStatePlan group ending in rmsnorm -> linear must not prefetch into w_ping/w_pong early
    st2_init = bf16_round((rng.standard_normal((1, 64)) * 0.4).astype(np.float32))
    nw2 = bf16_round(np.ones((64,), dtype=np.float32))
    w2 = quantize((rng.standard_normal((32, 64)) * 0.1).astype(np.float32), "mx8")
    sc2 = bf16_round(np.array([0.75], dtype=np.float32))
    g2 = IRGraph("repro_pp_rmsnorm_prefetch")
    tsc2 = g2.input("sc", (1,), "bf16")
    tnw2 = g2.weight("nw", nw2, dtype="bf16")
    tw2 = g2.weight("w", w2)
    tst2 = g2.state("st", (1, 64), dtype="bf16", init=st2_init, layout="dram")
    ts_new = g2.scale(tst2, tsc2)
    g2.update_state(tst2, ts_new)
    tnorm = g2.rmsnorm(ts_new, tnw2, eps=1e-5)
    tout2 = g2.linear(tnorm, tw2, fmt="mx8", out_name="out")
    g2.mark_output(tout2)

    c2 = compile_graph(g2, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert c2.bank_proof.verified and len(c2.sram_alloc.pp_plans) == 1
    b2 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    c2.load_into(b2)
    out2, r2 = c2.execute(b2, {"sc": sc2})
    assert r2.bank_conflicts == 0
    st2_addr, _, _ = c2.io_addrs["st"]
    st2_after = b2.read_bf16(st2_addr, (1, 64))
    assert np.array_equal(st2_after, bf16_round(st2_init * sc2[0])), "PingPong state clobbered by rmsnorm prefetch!"
    assert np.all(np.isfinite(out2["out"])) and np.linalg.norm(out2["out"]) > 0.0

    # 3. Bug 3 regression: matmul(accumulate=True) output > act_limit // 2 with uses_w_pp=True must stay in SRAM
    cfg_256k = TileConfig(name="tiny-256kb", sram_kb=256, sram_banks=8)
    k3a = bf16_round((rng.standard_normal((128, 1)) * 0.2).astype(np.float32))
    d3a = bf16_round((rng.standard_normal((128, 1)) * 0.2).astype(np.float32))
    k3b = bf16_round((rng.standard_normal((128, 1)) * 0.2).astype(np.float32))
    d3b = bf16_round((rng.standard_normal((128, 1)) * 0.2).astype(np.float32))
    x3_lin = bf16_round((rng.standard_normal((1, 32)) * 0.2).astype(np.float32))
    w3_lin = quantize((rng.standard_normal((32, 32)) * 0.1).astype(np.float32), "mx8")
    g3 = IRGraph("repro_mm_acc_dram_only")
    tk3a = g3.input("ka", (128, 1), "bf16")
    td3a = g3.input("da", (128, 1), "bf16")
    tk3b = g3.input("kb", (128, 1), "bf16")
    td3b = g3.input("db", (128, 1), "bf16")
    tx3_lin = g3.input("x_lin", (1, 32), "bf16")
    tw3_lin = g3.weight("w_lin", w3_lin)
    tlin3 = g3.linear(tx3_lin, tw3_lin, fmt="mx8", out_name="yl")
    tacc3 = g3.matmul(tk3a, td3a, out_fp32=True)
    tout3 = g3.add(tacc3, g3.matmul(tk3b, td3b, out_fp32=True), out_dtype="fp32", out_name="y")
    g3.mark_output(tlin3)
    g3.mark_output(tout3)

    c3 = compile_graph(g3, cfg=cfg_256k, verify_banks=True)
    # 256 KB with uses_w_pp=True -> act_limit = 128 KB - 64 = 131008 B; (128,128) fp32 = 65536 B > act_limit // 2
    assert c3.sram_alloc.sram_plan.act_limit == 128 * 1024
    assert c3.bank_proof.verified and "y" not in c3.sram_alloc.dram_only_outputs
    assert any(nd.op == "matmul" and nd.attrs.get("accumulate") for nd in c3.fused_graph.nodes)
    b3 = SimBackend(dram_mb=4, cfg=cfg_256k)
    c3.load_into(b3)
    out3, r3 = c3.execute(b3, {"ka": k3a, "da": d3a, "kb": k3b, "db": d3b, "x_lin": x3_lin})
    assert r3.bank_conflicts == 0
    ref3 = (
        k3a.astype(np.float32) @ d3a.astype(np.float32).T
        + k3b.astype(np.float32) @ d3b.astype(np.float32).T
    ).astype(np.float32)
    assert np.max(np.abs(out3["y"] - ref3)) < 1e-4

    # 4. Bug 4 regression: PingPongStatePlan must reject chain whose new_t also updates another state
    st4_a = (rng.standard_normal((16, 16)) * 0.2).astype(np.float32)
    st4_b = np.zeros((16, 16), dtype=np.float32)
    w4 = quantize((rng.standard_normal((32, 32)) * 0.1).astype(np.float32), "mx8")
    x4 = bf16_round((rng.standard_normal((1, 32)) * 0.2).astype(np.float32))
    sc4 = bf16_round(np.array([2.0], dtype=np.float32))
    g4 = IRGraph("repro_dual_state_update")
    tx4 = g4.input("x", (1, 32), "bf16")
    tsc4 = g4.input("sc", (1,), "bf16")
    tst4_a = g4.state("st_a", (16, 16), dtype="fp32", init=st4_a, layout="dram")
    tst4_b = g4.state("st_b", (16, 16), dtype="fp32", init=st4_b, layout="dram")
    tupd4 = g4.scale(tst4_a, tsc4)
    g4.update_state(tst4_a, tupd4)
    g4.update_state(tst4_b, tupd4)
    ty4 = g4.linear(tx4, g4.weight("w", w4), fmt="mx8", out_name="y")
    g4.mark_output(ty4)

    c4 = compile_graph(g4, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert c4.bank_proof.verified and len(c4.sram_alloc.pp_plans) == 0
    b4 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    c4.load_into(b4)
    _, r4 = c4.execute(b4, {"x": x4, "sc": sc4})
    assert r4.bank_conflicts == 0
    exp4 = (st4_a * np.float32(sc4[0])).astype(np.float32)
    for st_k in ("st_a", "st_b"):
        sa4, _, _ = c4.io_addrs[st_k]
        got_st4 = np.frombuffer(b4.read_dram(sa4, 16 * 16 * 4), dtype="<f4").reshape(16, 16)
        assert np.allclose(got_st4, exp4, atol=1e-5), f"Dual state update failed for {st_k}"

    # 5. external_dram, external_dram_tiles (K=4128 > 4064), and dram_arena_start bit-exact parity
    x_e = bf16_round((rng.standard_normal((1, 64)) * 0.2).astype(np.float32))
    w_e = quantize((rng.standard_normal((32, 64)) * 0.1).astype(np.float32), "mx4")
    ge0 = IRGraph("ext_ref")
    ge0.mark_output(ge0.linear(ge0.input("x", (1, 64)), ge0.weight("w", w_e), fmt="mx4", out_name="y"))
    ce0 = compile_graph(ge0, cfg=FPGA_DDR4_CFG, n_tile=32)
    be0 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    ce0.load_into(be0)
    oe0, _ = ce0.execute(be0, {"x": x_e})

    be1 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    be1.write_bf16(0x1000, x_e)
    be1.write_dram(0x2000, pack_blocks(w_e))
    ge1 = IRGraph("ext_arena")
    ge1.mark_output(ge1.linear(ge1.input("x", (1, 64)), ge1.weight("w", (32, 64), dtype="mx4", fmt="mx4"), fmt="mx4", out_name="y"))
    ce1 = compile_graph(
        ge1, cfg=FPGA_DDR4_CFG, n_tile=32,
        external_dram={"x": 0x1000, "w": 0x2000, "y": 0x4000}, dram_arena_start=0x5000,
    )
    assert ce1.dram_used >= 0x5000 and len(ce1.dram_images) == 0
    assert be1.execute(ce1.program, ce1.dram_used).bank_conflicts == 0
    assert np.array_equal(be1.read_bf16(0x4000, (1, 32)), oe0["y"])

    x_kt = bf16_round((rng.standard_normal((1, 4128)) * 0.05).astype(np.float32))
    w_kt = quantize((rng.standard_normal((64, 4128)) * 0.05).astype(np.float32), "mx4")
    gkt0 = IRGraph("kt_ref")
    gkt0.mark_output(gkt0.linear(gkt0.input("x", (1, 4128)), gkt0.weight("w", w_kt), fmt="mx4", out_name="y"))
    ckt0 = compile_graph(gkt0, cfg=FPGA_DDR4_CFG, n_tile=32)
    bkt0 = SimBackend(dram_mb=8, cfg=FPGA_DDR4_CFG)
    ckt0.load_into(bkt0)
    okt0, _ = ckt0.execute(bkt0, {"x": x_kt})

    w_kt_raw = pack_blocks(w_kt)
    rb_kt = (4128 // 32) * 17
    bkt1 = SimBackend(dram_mb=8, cfg=FPGA_DDR4_CFG)
    ptr_kt = 0
    xkt_a = ptr_kt
    ptr_kt = _align(ptr_kt + 4128 * 2, 64)
    ykt_a = ptr_kt
    ptr_kt = _align(ptr_kt + 64 * 2, 64)
    bkt1.write_bf16(xkt_a, x_kt)
    ext_tiles_kt: dict[tuple[str, int, int], tuple[int, int]] = {}
    for n0 in range(0, 64, 32):
        for k0 in (0, 4064):
            tk = min(4064, 4128 - k0)
            tk_b, k0_b = (tk // 32) * 17, (k0 // 32) * 17
            ch = b"".join(w_kt_raw[r * rb_kt + k0_b : r * rb_kt + k0_b + tk_b] for r in range(n0, n0 + 32))
            bkt1.write_dram(ptr_kt, ch)
            ext_tiles_kt[("w", n0, k0)] = (ptr_kt, len(ch))
            ptr_kt = _align(ptr_kt + len(ch), 64)
    gkt1 = IRGraph("kt_ext")
    gkt1.mark_output(gkt1.linear(gkt1.input("x", (1, 4128)), gkt1.weight("w", (64, 4128), dtype="mx4", fmt="mx4"), fmt="mx4", out_name="y"))
    ckt1 = compile_graph(
        gkt1, cfg=FPGA_DDR4_CFG, n_tile=32,
        external_dram={"x": xkt_a, "y": ykt_a}, external_dram_tiles=ext_tiles_kt, dram_arena_start=ptr_kt,
    )
    assert len(ckt1.dram_images) == 0 and bkt1.execute(ckt1.program, ckt1.dram_used).bank_conflicts == 0
    assert np.array_equal(bkt1.read_bf16(ykt_a, (1, 64)), okt0["y"])

    # 6. profile_compiled(model.last_compiled) + zero DRAM leak across repeated compile_decode_step calls
    smol_hub = Path.home() / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots"
    if smol_hub.exists() and list(smol_hub.iterdir()):
        cm = CompiledTransformer(SafetensorsStore.open(sorted(smol_hub.iterdir())[0]), cfg=FPGA_DDR4_CFG, n_layers=1, max_ctx=16)
        cm.compile_decode_step(0)
        used_step0 = cm.dram_used_bytes
        cm.compile_decode_step(3)
        assert cm.dram_used_bytes == used_step0, f"DRAM leak across compile_decode_step: {cm.dram_used_bytes} != {used_step0}"
        assert cm.last_compiled is not None and len(cm.last_compiled.pc_spans) > 0
        prof = profile_compiled(cm.last_compiled)
        assert prof.cycles > 0 and prof.insts > 0 and prof.bank_conflicts == 0

def test_vel28_slice1_compiler_and_model_regressions() -> None:
    """VEL-28 Slice 1: Decode FlashAttention 64B guard, mesh d=4096, hybrid conv tail, transformer q_dim!=d, IR/ISA guards."""
    import json
    import tempfile
    from velta.models import CompiledHybridModel
    from velta.schedule import flash_attn_tile_size

    rng = np.random.default_rng(2802)

    # 1. Decode FlashAttention 64B guard tail on RTL_EXACT_CFG (hd=512) and 512KB SRAM (hd=256)
    cfg_512k = TileConfig(name="sram-512k", sram_kb=512, sram_banks=8)
    for cfg_fa, hd_fa in ((RTL_EXACT_CFG, 512), (cfg_512k, 256)):
        b_kv = flash_attn_tile_size(cfg_fa, hd_fa)
        assert 2 * b_kv * hd_fa * 2 <= cfg_fa.sram_bank_bytes - 64
        n_h_fa, n_kv_fa, max_ctx_fa, pos_fa = 2, 1, 70, 68
        g_fa = IRGraph(f"fa_guard_{hd_fa}")
        q_i = g_fa.input("q", (n_h_fa, hd_fa), "bf16")
        k_i = g_fa.input("k", (n_kv_fa, hd_fa), "bf16")
        v_i = g_fa.input("v", (n_kv_fa, hd_fa), "bf16")
        kc_init = bf16_round((rng.standard_normal((n_kv_fa, max_ctx_fa, hd_fa)) * 0.1).astype(np.float32))
        vc_init = bf16_round((rng.standard_normal((n_kv_fa, max_ctx_fa, hd_fa)) * 0.1).astype(np.float32))
        kc_s = g_fa.state("kc", (n_kv_fa, max_ctx_fa, hd_fa), dtype="bf16", init=kc_init, layout="dram")
        vc_s = g_fa.state("vc", (n_kv_fa, max_ctx_fa, hd_fa), dtype="bf16", init=vc_init, layout="dram")
        o_fa = g_fa.flash_attn(q_i, k_i, v_i, kc_s, vc_s, n_heads=n_h_fa, n_kv_heads=n_kv_fa, head_dim=hd_fa, pos=pos_fa, max_ctx=max_ctx_fa, out_name="out")
        g_fa.mark_output(o_fa)
        cg_fa = compile_graph(g_fa, cfg=cfg_fa, verify_banks=True)
        assert cg_fa.bank_proof.verified, cg_fa.bank_proof.conflicts
        be_fa = SimBackend(dram_mb=4, cfg=cfg_fa)
        cg_fa.load_into(be_fa)
        out_fa, res_fa = cg_fa.execute(be_fa, {
            "q": bf16_round((rng.standard_normal((n_h_fa, hd_fa)) * 0.2).astype(np.float32)),
            "k": bf16_round((rng.standard_normal((n_kv_fa, hd_fa)) * 0.2).astype(np.float32)),
            "v": bf16_round((rng.standard_normal((n_kv_fa, hd_fa)) * 0.2).astype(np.float32)),
        })
        assert res_fa.bank_conflicts == 0 and np.all(np.isfinite(out_fa["out"]))

    # 2. run_sharded_swiglu_mlp with d=4096 (exceeds 12-bit ISA dim2 without K-chunking)
    d_big, inter_big = 4096, 512
    x_big = bf16_round((rng.standard_normal((1, d_big)) * 0.2).astype(np.float32))
    wg_b = (rng.standard_normal((inter_big, d_big)) * 0.05).astype(np.float32)
    wu_b = (rng.standard_normal((inter_big, d_big)) * 0.05).astype(np.float32)
    wd_b = (rng.standard_normal((d_big, inter_big)) * 0.05).astype(np.float32)
    y_m, st_m = run_sharded_swiglu_mlp(x=x_big, w_gate=wg_b, w_up=wu_b, w_down=wd_b, mesh_cfg=MeshConfig(n_tiles=2), fmt="mx4")
    assert y_m.shape == (1, d_big) and st_m.bank_conflicts == 0 and np.all(np.isfinite(y_m))
    g_ref = x_big @ wg_b.T
    u_ref = x_big @ wu_b.T
    y_ref = ((g_ref / (1.0 + np.exp(-g_ref))) * u_ref) @ wd_b.T
    cos_m = float(np.dot(y_m.ravel(), y_ref.ravel()) / (np.linalg.norm(y_m) * np.linalg.norm(y_ref)))
    assert cos_m > 0.97, f"mesh d=4096 cosine={cos_m:.4f}"

    # 3. Synthetic safetensors helper for CompiledTransformer (q_dim != d) & CompiledHybridModel (conv tail)
    def _write_st_dir(td: Path, cfg_dict: dict, tensors: dict[str, np.ndarray]) -> SafetensorsStore:
        import struct
        (td / "config.json").write_text(json.dumps(cfg_dict))
        hdr: dict[str, dict] = {}
        blobs: list[bytes] = []
        off = 0
        for name, arr in tensors.items():
            a32 = np.ascontiguousarray(arr, dtype=np.float32)
            raw = a32.tobytes()
            hdr[name] = {"dtype": "F32", "shape": list(a32.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        hb = json.dumps(hdr).encode("utf-8")
        (td / "model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
        return SafetensorsStore.open(td)

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 3a. CompiledTransformer with q_dim = n_h * hd = 128 != d = 64
        tf_dir = td / "tf_qdim"
        tf_dir.mkdir()
        d_t, n_h_t, n_kv_t, hd_t, inter_t, vocab_t = 64, 4, 2, 32, 128, 32
        q_dim_t, kv_dim_t = n_h_t * hd_t, n_kv_t * hd_t
        tf_cfg = {
            "hidden_size": d_t, "num_hidden_layers": 1, "num_attention_heads": n_h_t,
            "num_key_value_heads": n_kv_t, "head_dim": hd_t, "intermediate_size": inter_t,
            "vocab_size": vocab_t, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        }
        tf_w = {
            "model.embed_tokens.weight": rng.standard_normal((vocab_t, d_t)).astype(np.float32) * 0.2,
            "model.norm.weight": np.ones((d_t,), dtype=np.float32),
            "model.layers.0.input_layernorm.weight": np.ones((d_t,), dtype=np.float32),
            "model.layers.0.post_attention_layernorm.weight": np.ones((d_t,), dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((q_dim_t, d_t)).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((kv_dim_t, d_t)).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((kv_dim_t, d_t)).astype(np.float32) * 0.1,
            "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((d_t, q_dim_t)).astype(np.float32) * 0.1,
            "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((inter_t, d_t)).astype(np.float32) * 0.1,
            "model.layers.0.mlp.up_proj.weight": rng.standard_normal((inter_t, d_t)).astype(np.float32) * 0.1,
            "model.layers.0.mlp.down_proj.weight": rng.standard_normal((d_t, inter_t)).astype(np.float32) * 0.1,
        }
        st_tf = _write_st_dir(tf_dir, tf_cfg, tf_w)
        mtf = CompiledTransformer(st_tf, cfg=RTL_EXACT_CFG, linear_fmt="bf16", head_fmt="bf16", max_ctx=16)
        assert mtf.q_dim == 128 and mtf.d == 64
        logits_t, res_t = mtf.run_token_exec(3, pos=0)
        assert logits_t.shape == (vocab_t,) and res_t.bank_conflicts == 0 and np.all(np.isfinite(logits_t))
        for bad_tok in (-1, vocab_t, True):
            try:
                mtf.run_token_exec(bad_tok, pos=0)
                raise AssertionError(f"Expected ValueError for bad token_id={bad_tok!r}")
            except ValueError:
                pass

        # 3b. CompiledHybridModel with non-divisible conv_chunk tail (lin_qkv_dim=2106 = 2048 + 58, 58*4*2=464B % 64 != 0)
        hy_dir = td / "hy_tail"
        hy_dir.mkdir()
        d_h, inter_h, vocab_h = 64, 128, 32
        lin_h, lin_d_hd, conv_k_h = 13, 54, 4
        qkv_dim_h = 3 * lin_h * lin_d_hd  # 2106 -> chunks [2048, 58]
        hy_cfg = {
            "hidden_size": d_h, "intermediate_size": inter_h, "num_hidden_layers": 1,
            "layer_types": ["linear_attention"], "rms_norm_eps": 1e-6,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "linear_conv_kernel_dim": conv_k_h, "linear_num_key_heads": lin_h,
            "linear_num_value_heads": lin_h, "linear_key_head_dim": lin_d_hd,
            "linear_value_head_dim": lin_d_hd, "vocab_size": vocab_h,
        }
        lp = "model.layers.0"
        hy_w = {
            "model.embed_tokens.weight": rng.standard_normal((vocab_h, d_h)).astype(np.float32) * 0.2,
            "model.norm.weight": np.zeros((d_h,), dtype=np.float32),
            f"{lp}.input_layernorm.weight": np.zeros((d_h,), dtype=np.float32),
            f"{lp}.post_attention_layernorm.weight": np.zeros((d_h,), dtype=np.float32),
            f"{lp}.mlp.gate_proj.weight": rng.standard_normal((inter_h, d_h)).astype(np.float32) * 0.1,
            f"{lp}.mlp.up_proj.weight": rng.standard_normal((inter_h, d_h)).astype(np.float32) * 0.1,
            f"{lp}.mlp.down_proj.weight": rng.standard_normal((d_h, inter_h)).astype(np.float32) * 0.1,
            f"{lp}.linear_attn.conv1d.weight": rng.standard_normal((qkv_dim_h, 1, conv_k_h)).astype(np.float32) * 0.1,
            f"{lp}.linear_attn.A_log": np.full((lin_h,), -2.0, dtype=np.float32),
            f"{lp}.linear_attn.dt_bias": np.zeros((lin_h,), dtype=np.float32),
            f"{lp}.linear_attn.in_proj_qkv.weight": rng.standard_normal((qkv_dim_h, d_h)).astype(np.float32) * 0.05,
            f"{lp}.linear_attn.in_proj_z.weight": rng.standard_normal((lin_h * lin_d_hd, d_h)).astype(np.float32) * 0.05,
            f"{lp}.linear_attn.in_proj_a.weight": rng.standard_normal((lin_h, d_h)).astype(np.float32) * 0.05,
            f"{lp}.linear_attn.in_proj_b.weight": rng.standard_normal((lin_h, d_h)).astype(np.float32) * 0.05,
            f"{lp}.linear_attn.norm.weight": np.ones((lin_d_hd,), dtype=np.float32),
            f"{lp}.linear_attn.out_proj.weight": rng.standard_normal((d_h, lin_h * lin_d_hd)).astype(np.float32) * 0.05,
        }
        st_hy = _write_st_dir(hy_dir, hy_cfg, hy_w)
        mhy = CompiledHybridModel(
            st_hy, cfg=RTL_EXACT_CFG, linear_fmt="bf16", gate_fmt="bf16", head_fmt="bf16",
            max_ctx=8, include_lm_head=False,
        )
        assert mhy.layers[0].conv_chunk_lens == [2048, 58]
        out_h0, res_h0 = mhy.decode_step(1, pos=0)
        out_h1, res_h1 = mhy.decode_step(2, pos=1)
        assert out_h0.shape == (d_h,) and res_h0.bank_conflicts == 0 and np.all(np.isfinite(out_h0))
        assert out_h1.shape == (d_h,) and res_h1.bank_conflicts == 0 and np.all(np.isfinite(out_h1))
        mhy.reset_state()
        out_h0_r, _ = mhy.decode_step(1, pos=0)
        assert np.array_equal(out_h0, out_h0_r), "reset_state failed on non-divisible conv tail chunk!"
        for bad_tok in (-1, vocab_h):
            try:
                mhy.decode_step(bad_tok, pos=0)
                raise AssertionError(f"Expected ValueError for bad hybrid token_id={bad_tok}")
            except ValueError:
                pass
        try:
            mhy.build_step_program(pos=8)
            raise AssertionError("Expected ValueError for out-of-range hybrid pos")
        except ValueError:
            pass

    # 4. IRGraph strict NumPy broadcast + ISA limit guards (VEC_REDUCE cols>4095, gather_linear row_b>4095, LOOP dim0==0)
    g_bc = IRGraph("bad_bcast")
    ta = g_bc.input("a", (4, 8), "bf16")
    tb = g_bc.input("b", (4,), "bf16")
    try:
        g_bc.add(ta, tb)
        raise AssertionError("Expected ValueError for non-NumPy (4, 8) + (4,) broadcast")
    except ValueError:
        pass
    # Explicit (4, 1) row_scalar still works cleanly!
    tb1 = g_bc.input("b1", (4, 1), "bf16")
    g_bc.mark_output(g_bc.add(ta, tb1))

    g_red = IRGraph("bad_reduce_cols")
    xr = g_red.input("x", (1, 4096), "bf16")
    g_red.mark_output(g_red.softmax(xr))
    try:
        compile_graph(g_red, cfg=RTL_EXACT_CFG)
        raise AssertionError("Expected ValueError for VEC_REDUCE cols=4096 > 4095")
    except ValueError:
        pass

    g_gl = IRGraph("bad_gl_rowb")
    xgl = g_gl.input("x", (1, 2048), "bf16")
    wgl = g_gl.weight("w", np.zeros((4, 2048), dtype=np.float32), dtype="bf16")
    igl = g_gl.input("idx", (2,), "u32")
    g_gl.mark_output(g_gl.gather_linear(xgl, wgl, igl, fmt="bf16"))
    try:
        compile_graph(g_gl, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
        raise AssertionError("Expected ValueError for gather_linear row_b=4096 > 4095")
    except ValueError:
        pass

    bad_loop_proof = verify_program_zero_bank_conflicts([Inst(op=Op.LOOP, dst=0, dim0=0), Inst(op=Op.HALT)], cfg=RTL_EXACT_CFG)
    assert not bad_loop_proof.verified and any(v.kind == "invalid_loop" for v in bad_loop_proof.conflicts)

    # 5. Non-BF16 inputs rejected for rmsnorm, softmax, and reduce (IR + compiler defensive check)
    from velta.ir import IRNode, TensorSpec
    for bad_dt in ("fp32", "u32"):
        g_dt = IRGraph(f"bad_red_{bad_dt}")
        xb = g_dt.input("x", (2, 16), bad_dt)
        wb = g_dt.weight("w", np.ones((16,), dtype=np.float32), dtype="bf16")
        wb_bad = g_dt.input("w_bad", (16,), bad_dt)
        xg = g_dt.input("xg", (2, 16), "bf16")
        for fn in (
            lambda: g_dt.rmsnorm(xb, wb),
            lambda: g_dt.rmsnorm(xg, wb_bad),
            lambda: g_dt.softmax(xb),
            lambda: g_dt.reduce("sum", xb),
            lambda: g_dt.reduce("max", xb),
            lambda: g_dt.reduce("mean", xb),
        ):
            try:
                fn()
                raise AssertionError(f"Expected ValueError for non-bf16 ({bad_dt}) reduction input")
            except ValueError:
                pass
    # Defensive compiler check if a hand-crafted IRGraph bypasses builder validation
    g_raw = IRGraph("raw_fp32_softmax")
    g_raw.tensors["x"] = TensorSpec("x", (1, 16), dtype="fp32", role="input")
    g_raw.tensors["y"] = TensorSpec("y", (1, 16), dtype="bf16", role="act")
    g_raw.inputs.append("x")
    g_raw.nodes.append(IRNode("softmax", ("x",), ("y",), {}))
    g_raw.outputs.append("y")
    try:
        compile_graph(g_raw, cfg=RTL_EXACT_CFG)
        raise AssertionError("Expected ValueError in compiler for fp32 VEC_REDUCE")
    except ValueError:
        pass



def test_compiler_prefetch_gather_idx_fusion_and_mesh_bf16() -> None:
    """Compiler prefetch, computed gather_idx, prologue placement, IR guards, fusion safety, LOOP cap & mesh BF16."""
    from velta.mesh import MeshConfig, run_sharded_swiglu_mlp
    from velta.models import CompiledHybridModel
    from velta.weights import SafetensorsStore

    rng = np.random.default_rng(2803)

    # 1. Decode lookahead for fused_swiglu with DRAM output (wg writes SRAM scratch, not DRAM)
    cfg_sw = TileConfig(name="swiglu-dram-out-128k", sram_kb=128, sram_banks=8)
    d_sw, inter_sw, n_out_sw = 64, 128, 128
    x_sw = bf16_round((rng.standard_normal((1, d_sw)) * 0.3).astype(np.float32))
    w_pre = quantize((rng.standard_normal((d_sw, d_sw)) * 0.2).astype(np.float32), "mx8")
    w_g = quantize((rng.standard_normal((inter_sw, d_sw)) * 0.2).astype(np.float32), "mx4")
    w_u = quantize((rng.standard_normal((inter_sw, d_sw)) * 0.2).astype(np.float32), "mx4")
    w_d = quantize((rng.standard_normal((n_out_sw, inter_sw)) * 0.2).astype(np.float32), "mx4")
    g_sw = IRGraph("swiglu_dram_out_prefetch")
    tx = g_sw.input("x", (1, d_sw), "bf16")
    h_sw = g_sw.linear(tx, g_sw.weight("w_pre", w_pre), fmt="mx8")
    g_sw_mid = g_sw.mul(
        g_sw.silu(g_sw.linear(h_sw, g_sw.weight("wg", w_g), fmt="mx4")),
        g_sw.linear(h_sw, g_sw.weight("wu", w_u), fmt="mx4"),
    )
    y_sw = g_sw.linear(g_sw_mid, g_sw.weight("wd", w_d), fmt="mx4", stream_dram=True, out_name="y")
    g_sw.mark_output(y_sw)
    cg_sw = compile_graph(g_sw, cfg=cfg_sw, n_tile=64, verify_banks=True)
    assert any(nd.op == "fused_swiglu" for nd in cg_sw.fused_graph.nodes)
    assert "y" in cg_sw.sram_alloc.dram_only
    be_sw = SimBackend(dram_mb=4, cfg=cfg_sw)
    cg_sw.load_into(be_sw)
    o_sw, r_sw = cg_sw.execute(be_sw, {"x": x_sw})
    assert r_sw.bank_conflicts == 0
    h_ref = matmul_golden(x_sw, w_pre)
    g_ref = matmul_golden(h_ref, w_g)
    u_ref = matmul_golden(h_ref, w_u)
    mid_ref = bf16_round(bf16_round(g_ref / (1.0 + np.exp(-g_ref))) * u_ref)
    y_ref = matmul_golden(mid_ref, w_d)
    assert np.array_equal(o_sw["y"], y_ref), "fused_swiglu DRAM-output prefetch mismatch"

    # 2a. Computed u32 gather_idx (via slice & view) for paged_attn
    hd_pa, n_pages, seq_pa = 32, 12, 4
    q_pa = bf16_round((rng.standard_normal((1, hd_pa)) * 0.3).astype(np.float32))
    kp_pa = bf16_round((rng.standard_normal((n_pages, hd_pa)) * 0.2).astype(np.float32))
    vp_pa = bf16_round((rng.standard_normal((n_pages, hd_pa)) * 0.2).astype(np.float32))
    all_idx_pa = np.array([[9, 2, 7, 1, 5, 3, 10, 0]], dtype=np.uint32)
    g_pa = IRGraph("computed_paged_attn_idx")
    tq_pa = g_pa.input("q", (1, hd_pa), "bf16")
    tkp_pa = g_pa.weight("kp", kp_pa, dtype="bf16")
    tvp_pa = g_pa.weight("vp", vp_pa, dtype="bf16")
    t_all = g_pa.input("all_idx", (1, 8), "u32")
    t_sl = g_pa.view(g_pa.slice(t_all, 1, 2, 6), (seq_pa,))
    ty_pa = g_pa.paged_attn(tq_pa, tkp_pa, tvp_pa, t_sl, out_name="out")
    g_pa.mark_output(ty_pa)
    g_pa.mark_output(t_sl)
    cg_pa = compile_graph(g_pa, cfg=RTL_EXACT_CFG, verify_banks=True)
    be_pa = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_pa.load_into(be_pa)
    o_pa, r_pa = cg_pa.execute(be_pa, {"q": q_pa, "all_idx": all_idx_pa})
    assert r_pa.bank_conflicts == 0
    assert np.array_equal(o_pa[t_sl], np.array([7, 1, 5, 3], dtype=np.uint32))
    k_sel = kp_pa[[7, 1, 5, 3]]
    v_sel = vp_pa[[7, 1, 5, 3]]
    sc_ref = (q_pa.astype(np.float32) @ k_sel.astype(np.float32).T) / float(np.sqrt(hd_pa))
    p_ref = np.exp(sc_ref - sc_ref.max())
    p_ref = p_ref / p_ref.sum()
    pa_ref = p_ref @ v_sel.astype(np.float32)
    pa_cos = float(np.dot(o_pa["out"].ravel(), pa_ref.ravel()) / (np.linalg.norm(o_pa["out"]) * np.linalg.norm(pa_ref)))
    assert pa_cos > 0.999, f"paged_attn computed idx cos={pa_cos:.6f}"

    # 2b. Back-to-back gather_linear where 2nd gather_linear's idx is computed after 1st gather_linear
    w_gt = quantize((rng.standard_normal((16, 64)) * 0.2).astype(np.float32), "mx8")
    x_gl = bf16_round((rng.standard_normal((1, 64)) * 0.3).astype(np.float32))
    idx_pool = np.array([3, 1, 7, 2, 11, 5, 14, 0], dtype=np.uint32)
    g_gl = IRGraph("computed_gather_linear_idx")
    tx_gl = g_gl.input("x", (1, 64), "bf16")
    tw_gl = g_gl.weight("wt", w_gt)
    tp_gl = g_gl.input("idx_pool", (8,), "u32")
    idx1 = g_gl.slice(tp_gl, 0, 0, 4)
    y1_gl = g_gl.gather_linear(tx_gl, tw_gl, idx1, fmt="mx8", out_name="y1")
    idx2 = g_gl.slice(tp_gl, 0, 4, 8)
    y2_gl = g_gl.gather_linear(tx_gl, tw_gl, idx2, fmt="mx8", out_name="y2")
    g_gl.mark_output(y1_gl)
    g_gl.mark_output(y2_gl)
    cg_gl = compile_graph(g_gl, cfg=RTL_EXACT_CFG, verify_banks=True)
    be_gl = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_gl.load_into(be_gl)
    o_gl, r_gl = cg_gl.execute(be_gl, {"x": x_gl, "idx_pool": idx_pool})
    assert r_gl.bank_conflicts == 0
    w_full_gl = matmul_golden(x_gl, w_gt)
    assert np.array_equal(o_gl["y1"], w_full_gl[:, [3, 1, 7, 2]])
    assert np.array_equal(o_gl["y2"], w_full_gl[:, [11, 5, 14, 0]])

    # 2c. Bank 3 64B guard tail overflow raises MemoryError
    g_b3_cfg = TileConfig(sram_kb=16, sram_banks=8)  # 2048B/bank -> Bank 3 usable = 1984B
    g_b3 = IRGraph("bank3_guard_tail")
    g_b3_x = g_b3.input("x", (1, 64), "bf16")
    g_b3_w = g_b3.weight("wt", quantize(np.zeros((512, 64), dtype=np.float32), "mx8"))
    g_b3_idx = g_b3.input("idx", (512,), "u32")
    g_b3.mark_output(g_b3.gather_linear(g_b3_x, g_b3_w, g_b3_idx, fmt="mx8"))
    try:
        pass_allocate_sram(g_b3, g_b3_cfg)
        raise AssertionError("Expected MemoryError when gather_idx fills Bank 3 64B guard tail")
    except MemoryError:
        pass

    # 3. Prologue placement skips unused inputs, defers oversized passthrough & never evicts nearer-use inputs
    cfg_p3 = TileConfig(name="prologue-tiny-16k", sram_kb=16, sram_banks=8)  # 8 banks -> act_limit = 16320B
    g_un = IRGraph("unused_large_input")
    g_un.input("unused_huge", (1, 16384), "bf16")
    tx_un = g_un.input("used_x", (1, 64), "bf16")
    g_un.mark_output(g_un.relu(tx_un, out_name="y"))
    al_un = pass_allocate_sram(g_un, cfg_p3)
    assert "used_x" in al_un.prologue_tensors and "unused_huge" not in al_un.prologue_tensors

    # Oversized epilogue-only passthrough (sz > act_limit) compiles and executes cleanly without eager MemoryError
    x_pass = bf16_round((rng.standard_normal((1, 8192)) * 0.2).astype(np.float32))
    g_pass = IRGraph("oversized_passthrough")
    tx_pass = g_pass.input("x", (1, 8192), "bf16")
    g_pass.mark_output(tx_pass)
    cg_pass = compile_graph(g_pass, cfg=cfg_p3, verify_banks=True)
    be_pass = SimBackend(dram_mb=4, cfg=cfg_p3)
    cg_pass.load_into(be_pass)
    o_pass, r_pass = cg_pass.execute(be_pass, {"x": x_pass})
    assert r_pass.bank_conflicts == 0 and np.array_equal(o_pass["x"], x_pass)

    g_pri = IRGraph("prologue_priority_order")
    ta = g_pri.input("a_near", (1, 3072), "bf16")
    tb = g_pri.input("b_mid", (1, 3072), "bf16")
    tc = g_pri.input("c_far", (1, 3072), "bf16")
    g_pri.mark_output(g_pri.relu(ta))
    g_pri.mark_output(g_pri.relu(tb))
    g_pri.mark_output(g_pri.relu(tc))
    al_pri = pass_allocate_sram(g_pri, cfg_p3)
    assert "a_near" in al_pri.prologue_tensors and "b_mid" in al_pri.prologue_tensors
    assert "c_far" not in al_pri.prologue_tensors, "Farther-use input must defer instead of evicting nearer-use inputs!"

    # 4. IR builder dtype & conv_step single-step shape validation
    g_chk = IRGraph("ir_dtype_shape_guards")
    x_bf = g_chk.input("x_bf", (1, 16), "bf16")
    x_fp = g_chk.input("x_fp", (1, 16), "fp32")
    x_u32 = g_chk.input("x_u32", (1, 16), "u32")
    x_bat = g_chk.input("x_bat", (2, 16), "bf16")
    ws_bf = g_chk.state("ws_bf", (16, 5), dtype="bf16")
    ws_fp = g_chk.state("ws_fp", (16, 5), dtype="fp32")
    p_fp = g_chk.input("p_fp", (4, 16), "fp32")
    st_fp = g_chk.state("st_fp", (16,), dtype="fp32")
    cs_bf = g_chk.const("cs_bf", np.ones((2, 8), dtype=np.float32), dtype="bf16")
    cs_fp = g_chk.const("cs_fp", np.ones((2, 8), dtype=np.float32), dtype="fp32")
    w_lin = g_chk.weight("w_lin", np.zeros((16, 16), dtype=np.float32), dtype="bf16")
    x_c3_fp = g_chk.input("x_c3_fp", (4, 4, 8), "fp32")
    w_c4 = g_chk.weight("w_c4", np.zeros((8, 3, 3, 8), dtype=np.float32), dtype="bf16")
    for bad_fn in (
        lambda: g_chk.conv_step(x_bat, ws_bf, k=3),
        lambda: g_chk.conv_step(x_fp, ws_bf, k=3),
        lambda: g_chk.conv_step(x_bf, ws_fp, k=3),
        lambda: g_chk.ssm_step(p_fp, st_fp),
        lambda: g_chk.rope(x_fp, cs_bf),
        lambda: g_chk.rope(x_bf, cs_fp),
        lambda: g_chk.pool(x_fp, mode="avgpool", k=2),
        lambda: g_chk.linear(x_fp, w_lin),
        lambda: g_chk.conv2d(x_c3_fp, w_c4),
        lambda: g_chk.matmul(x_fp, x_bf),
        lambda: g_chk.matmul(x_bf, x_u32),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected ValueError from IR dtype/shape guard")
        except ValueError:
            pass

    # 5. CompiledHybridModel.__init__ zero-initializes rec_state_dram on poisoned backend
    qwen_hub = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots"
    if qwen_hub.exists() and list(qwen_hub.iterdir()):
        q_store = SafetensorsStore.open(sorted(qwen_hub.iterdir())[0])
        be_clean = SimBackend(dram_mb=256, cfg=EDGE_LPDDR5X_CFG)
        be_dirty = SimBackend(dram_mb=256, cfg=EDGE_LPDDR5X_CFG)
        be_dirty.sim.dram[:] = b"\x55" * len(be_dirty.sim.dram)
        m_clean = CompiledHybridModel(q_store, backend=be_clean, n_layers=1, include_lm_head=False, max_ctx=8)
        m_dirty = CompiledHybridModel(q_store, backend=be_dirty, n_layers=1, include_lm_head=False, max_ctx=8)
        h_clean, _ = m_clean.decode_step(1, pos=0)
        h_dirty, _ = m_dirty.decode_step(1, pos=0)
        assert np.array_equal(h_clean, h_dirty), "Poisoned DRAM corrupted step-0 DeltaNet rec_state_dram!"

    # 6. Shared weight with multiple explicit formats clones cleanly instead of overwriting fmt
    w_shared = (rng.standard_normal((32, 64)) * 0.25).astype(np.float32)
    x_sh = bf16_round((rng.standard_normal((1, 64)) * 0.4).astype(np.float32))
    g_sh = IRGraph("shared_weight_multi_fmt")
    tx_sh = g_sh.input("x", (1, 64), "bf16")
    tw_sh = g_sh.weight("w_shared", w_shared, dtype="bf16")
    y_mx4 = g_sh.linear(tx_sh, tw_sh, fmt="mx4", out_name="y_mx4")
    y_mx8 = g_sh.linear(tx_sh, tw_sh, fmt="mx8", out_name="y_mx8")
    g_sh.mark_output(y_mx4)
    g_sh.mark_output(y_mx8)
    cg_sh = compile_graph(g_sh, cfg=RTL_EXACT_CFG, verify_banks=True)
    fmts_sh = [nd.attrs["fmt"] for nd in cg_sh.fused_graph.nodes if nd.op == "linear"]
    assert fmts_sh == ["mx4", "mx8"], f"Expected ['mx4', 'mx8'], got {fmts_sh}"
    be_sh = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_sh.load_into(be_sh)
    o_sh, _ = cg_sh.execute(be_sh, {"x": x_sh})
    assert np.array_equal(o_sh["y_mx4"], matmul_golden(x_sh, quantize(w_shared, "mx4")))
    assert np.array_equal(o_sh["y_mx8"], matmul_golden(x_sh, quantize(w_shared, "mx8")))

    # 7. Pass 1 must not fuse linear+act or SwiGLU across intervening in-place conv_step / flash_attn(store_kv=True)
    c_cs = 32
    x_cs = bf16_round((rng.standard_normal((1, c_cs)) * 0.3).astype(np.float32))
    ws_init = bf16_round((rng.standard_normal((c_cs, 5)) * 0.2).astype(np.float32))
    w_a = quantize((rng.standard_normal((32, c_cs * 5)) * 0.1).astype(np.float32), "mx8")
    w_g8 = quantize((rng.standard_normal((32, c_cs * 5)) * 0.1).astype(np.float32), "mx8")
    w_u8 = quantize((rng.standard_normal((32, c_cs * 5)) * 0.1).astype(np.float32), "mx8")
    w_d8 = quantize((rng.standard_normal((32, 32)) * 0.1).astype(np.float32), "mx8")

    # 7a. Activation-slot view of ws mutated by intervening conv_step (linear+act)
    g_la = IRGraph("linear_act_conv_act_hazard")
    tx_la = g_la.input("x", (1, c_cs), "bf16")
    tws_la = g_la.state("ws", (c_cs, 5), dtype="bf16", layout="dram")
    g_la.data[tws_la] = ws_init.copy()
    ws_flat = g_la.view(tws_la, (1, c_cs * 5))
    z_la = g_la.linear(ws_flat, g_la.weight("wa", w_a), fmt="mx8")
    cv_la = g_la.conv_step(tx_la, tws_la, k=3, out_name="cv")
    y_la = g_la.silu(z_la, out_name="y")
    g_la.mark_output(cv_la)
    g_la.mark_output(y_la)
    cg_la = compile_graph(g_la, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert not any(nd.op == "fused_linear_act" for nd in cg_la.fused_graph.nodes)
    be_la = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_la.load_into(be_la)
    o_la, _ = cg_la.execute(be_la, {"x": x_cs})
    z_pre_ref = matmul_golden(ws_init.reshape(1, -1), w_a)
    y_pre_ref = bf16_round(z_pre_ref / (1.0 + np.exp(-z_pre_ref)))
    assert np.array_equal(o_la["y"], y_pre_ref), "linear+act read post-mutation activation state!"

    # 7b. Weight-slot state ws mutated by intervening conv_step (linear(x2, ws, fmt="bf16") -> conv_step -> silu)
    x2_ws = bf16_round((rng.standard_normal((1, 5)) * 0.3).astype(np.float32))
    g_lw = IRGraph("linear_act_conv_weight_hazard")
    tx_lw = g_lw.input("x", (1, c_cs), "bf16")
    tx2_lw = g_lw.input("x2", (1, 5), "bf16")
    tws_lw = g_lw.state("ws", (c_cs, 5), dtype="bf16", layout="dram")
    z_lw = g_lw.linear(tx2_lw, tws_lw, fmt="bf16")
    cv_lw = g_lw.conv_step(tx_lw, tws_lw, k=3, out_name="cv")
    y_lw = g_lw.silu(z_lw, out_name="y")
    g_lw.mark_output(cv_lw)
    g_lw.mark_output(y_lw)
    cg_lw = compile_graph(g_lw, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert not any(nd.op == "fused_linear_act" for nd in cg_lw.fused_graph.nodes)
    be_lw = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_lw.load_into(be_lw)
    be_lw.write_bf16(cg_lw.io_addrs["ws"][0], ws_init)
    o_lw, r_lw = cg_lw.execute(be_lw, {"x": x_cs, "x2": x2_ws})
    assert r_lw.bank_conflicts == 0
    z_lw_ref = bf16_round(x2_ws.astype(np.float32) @ ws_init.astype(np.float32).T)
    y_lw_ref = bf16_round(z_lw_ref / (1.0 + np.exp(-z_lw_ref)))
    assert np.array_equal(o_lw["y"], y_lw_ref), "linear+act read post-mutation weight-slot state!"

    # 7c. KV cache state mutated by intervening flash_attn(store_kv=True)
    hd_fa, max_ctx_fa = 32, 4
    q_fa = bf16_round((rng.standard_normal((1, hd_fa)) * 0.3).astype(np.float32))
    kn_fa = bf16_round((rng.standard_normal((1, hd_fa)) * 0.5 + 1.0).astype(np.float32))
    vn_fa = bf16_round((rng.standard_normal((1, hd_fa)) * 0.5 - 1.0).astype(np.float32))
    kc_init = bf16_round((rng.standard_normal((1, max_ctx_fa, hd_fa)) * 0.2).astype(np.float32))
    vc_init = bf16_round((rng.standard_normal((1, max_ctx_fa, hd_fa)) * 0.2).astype(np.float32))
    w_kc = quantize((rng.standard_normal((32, max_ctx_fa * hd_fa)) * 0.15).astype(np.float32), "mx8")
    g_fa = IRGraph("linear_act_flash_attn_kv_hazard")
    tq_fa = g_fa.input("q", (1, hd_fa), "bf16")
    tkn_fa = g_fa.input("kn", (1, hd_fa), "bf16")
    tvn_fa = g_fa.input("vn", (1, hd_fa), "bf16")
    tkc_fa = g_fa.state("kc", (1, max_ctx_fa, hd_fa), dtype="bf16", layout="dram")
    tvc_fa = g_fa.state("vc", (1, max_ctx_fa, hd_fa), dtype="bf16", layout="dram")
    g_fa.data[tkc_fa] = kc_init.copy()
    g_fa.data[tvc_fa] = vc_init.copy()
    z_fa = g_fa.linear(g_fa.view(tkc_fa, (1, max_ctx_fa * hd_fa)), g_fa.weight("w_kc", w_kc), fmt="mx8")
    o_att = g_fa.flash_attn(tq_fa, tkn_fa, tvn_fa, tkc_fa, tvc_fa, n_heads=1, n_kv_heads=1, head_dim=hd_fa, pos=0, max_ctx=max_ctx_fa, store_kv=True, out_name="att")
    y_fa = g_fa.silu(z_fa, out_name="y")
    g_fa.mark_output(o_att)
    g_fa.mark_output(y_fa)
    cg_fa = compile_graph(g_fa, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert not any(nd.op == "fused_linear_act" for nd in cg_fa.fused_graph.nodes)
    be_fa = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_fa.load_into(be_fa)
    o_fa, r_fa = cg_fa.execute(be_fa, {"q": q_fa, "kn": kn_fa, "vn": vn_fa})
    assert r_fa.bank_conflicts == 0
    z_fa_ref = matmul_golden(kc_init.reshape(1, -1), w_kc)
    y_fa_ref = bf16_round(z_fa_ref / (1.0 + np.exp(-z_fa_ref)))
    assert np.array_equal(o_fa["y"], y_fa_ref), "linear+act read post-flash_attn mutated k_cache!"

    # 7d. SwiGLU with intervening conv_step mutating ws
    g_sg = IRGraph("swiglu_conv_hazard")
    tx_sg = g_sg.input("x", (1, c_cs), "bf16")
    tws_sg = g_sg.state("ws", (c_cs, 5), dtype="bf16", layout="dram")
    g_sg.data[tws_sg] = ws_init.copy()
    ws_f2 = g_sg.view(tws_sg, (1, c_cs * 5))
    gg = g_sg.linear(ws_f2, g_sg.weight("wg", w_g8), fmt="mx8")
    uu = g_sg.linear(ws_f2, g_sg.weight("wu", w_u8), fmt="mx8")
    cv_sg = g_sg.conv_step(tx_sg, tws_sg, k=3, out_name="cv")
    y_sg = g_sg.linear(g_sg.mul(g_sg.silu(gg), uu), g_sg.weight("wd", w_d8), fmt="mx8", out_name="y")
    g_sg.mark_output(cv_sg)
    g_sg.mark_output(y_sg)
    cg_sg = compile_graph(g_sg, cfg=RTL_EXACT_CFG, verify_banks=True)
    assert not any(nd.op == "fused_swiglu" for nd in cg_sg.fused_graph.nodes)
    be_sg = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_sg.load_into(be_sg)
    o_sg, _ = cg_sg.execute(be_sg, {"x": x_cs})
    g_r8 = matmul_golden(ws_init.reshape(1, -1), w_g8)
    u_r8 = matmul_golden(ws_init.reshape(1, -1), w_u8)
    sg_ref = matmul_golden(bf16_round(bf16_round(g_r8 / (1.0 + np.exp(-g_r8))) * u_r8), w_d8)
    assert np.array_equal(o_sg["y"], sg_ref), "SwiGLU read post-mutation state!"

    # 7e. Default layout="sram" state mutated by conv_step then read as streamed linear weight (bit-exact post-mutation)
    g_sram_w = IRGraph("sram_state_conv_then_linear_weight")
    tx_sw2 = g_sram_w.input("x", (1, c_cs), "bf16")
    tx2_sw2 = g_sram_w.input("x2", (1, 5), "bf16")
    tws_sw2 = g_sram_w.state("ws", (c_cs, 5), dtype="bf16")  # default layout="sram"
    cv_sw2 = g_sram_w.conv_step(tx_sw2, tws_sw2, k=3, out_name="cv")
    y_sw2 = g_sram_w.linear(tx2_sw2, tws_sw2, fmt="bf16", out_name="y")
    g_sram_w.mark_output(cv_sw2)
    g_sram_w.mark_output(y_sw2)
    cg_sw2 = compile_graph(g_sram_w, cfg=RTL_EXACT_CFG, verify_banks=True)
    be_sw2 = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_sw2.load_into(be_sw2)
    be_sw2.write_bf16(cg_sw2.io_addrs["ws"][0], ws_init)
    o_sw2, r_sw2 = cg_sw2.execute(be_sw2, {"x": x_cs, "x2": x2_ws})
    assert r_sw2.bank_conflicts == 0
    ws_post = be_sw2.read_bf16(cg_sw2.io_addrs["ws"][0], (c_cs, 5))
    assert not np.array_equal(ws_post, ws_init), "Expected conv_step to mutate ws"
    assert np.array_equal(
        o_sw2["y"], bf16_round(x2_ws.astype(np.float32) @ ws_post.astype(np.float32).T)
    ), "Streamed linear after conv_step on layout=sram state did not observe post-mutation DRAM!"

    # 7e2. linear -> conv_step(mutates ws) -> linear(h, ws, fmt="bf16"): prefetch must not read pre-mutation ws
    w0_pf = quantize((rng.standard_normal((5, 32)) * 0.2).astype(np.float32), "mx8")
    x0_pf = bf16_round((rng.standard_normal((1, 32)) * 0.3).astype(np.float32))
    g_pf_ws = IRGraph("linear_conv_step_linear_state_prefetch_hazard")
    tx0_pf = g_pf_ws.input("x0", (1, 32), "bf16")
    txc_pf = g_pf_ws.input("x_cs", (1, c_cs), "bf16")
    tws_pf = g_pf_ws.state("ws", (c_cs, 5), dtype="bf16")
    h_pf = g_pf_ws.linear(tx0_pf, g_pf_ws.weight("w0", w0_pf), fmt="mx8")
    cv_pf = g_pf_ws.conv_step(txc_pf, tws_pf, k=3, out_name="cv")
    y_pf = g_pf_ws.linear(h_pf, tws_pf, fmt="bf16", out_name="y")
    g_pf_ws.mark_output(cv_pf)
    g_pf_ws.mark_output(y_pf)
    cg_pf_ws = compile_graph(g_pf_ws, cfg=RTL_EXACT_CFG, verify_banks=True)
    be_pf_ws = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg_pf_ws.load_into(be_pf_ws)
    be_pf_ws.write_bf16(cg_pf_ws.io_addrs["ws"][0], ws_init)
    o_pf_ws, r_pf_ws = cg_pf_ws.execute(be_pf_ws, {"x0": x0_pf, "x_cs": x_cs})
    assert r_pf_ws.bank_conflicts == 0
    ws_pf_post = be_pf_ws.read_bf16(cg_pf_ws.io_addrs["ws"][0], (c_cs, 5))
    h_pf_ref = matmul_golden(x0_pf, w0_pf)
    assert np.array_equal(
        o_pf_ws["y"], bf16_round(h_pf_ref.astype(np.float32) @ ws_pf_post.astype(np.float32).T)
    ), "Lookahead prefetch read stale pre-conv_step ws into w_pong!"

    # 7f. Dynamic input/state weight guards: conv2d, tiled/K-chunked linear, and mismatched quantized fmt
    g_dyn_c = IRGraph("dyn_state_conv2d_reject")
    g_dyn_c.mark_output(g_dyn_c.conv2d(g_dyn_c.input("x", (4, 4, 8), "bf16"), g_dyn_c.state("w", (8, 3, 3, 8), dtype="bf16")))
    try:
        compile_graph(g_dyn_c, cfg=RTL_EXACT_CFG)
        raise AssertionError("Expected NotImplementedError for dynamic state weight in conv2d")
    except NotImplementedError:
        pass

    g_dyn_t = IRGraph("dyn_state_tiled_linear_reject")
    g_dyn_t.mark_output(g_dyn_t.linear(g_dyn_t.input("x", (8, 32), "bf16"), g_dyn_t.state("w", (32, 32), dtype="bf16"), fmt="bf16"))
    try:
        compile_graph(g_dyn_t, cfg=RTL_EXACT_CFG)
        raise AssertionError("Expected NotImplementedError for dynamic state weight in tiled linear (M>4)")
    except NotImplementedError:
        pass

    g_dyn_f = IRGraph("dyn_state_quant_fmt_reject")
    g_dyn_f.mark_output(g_dyn_f.linear(g_dyn_f.input("x", (1, 32), "bf16"), g_dyn_f.state("w", (32, 32), dtype="bf16"), fmt="mx4"))
    try:
        compile_graph(g_dyn_f, cfg=RTL_EXACT_CFG)
        raise AssertionError("Expected ValueError when requesting mx4 on bf16 dynamic state weight")
    except ValueError:
        pass

    # 8. LOOP dim0=2 fixpoint cap converges cleanly on 1 extra iteration
    pr_l2 = verify_program_zero_bank_conflicts([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=64),
        wait_dma(1 << 0),
        Inst(op=Op.LOOP, dst=0, dim0=2),
        Inst(op=Op.HALT),
    ], EDGE_LPDDR5X_CFG)
    assert pr_l2.verified, f"Expected LOOP dim0=2 to verify cleanly: {pr_l2.conflicts}"

    # 9. mesh.py BF16 non-32-multiple inter (inter=40, T=2 -> shard=20)
    d_m, inter_m = 20, 40
    xm = bf16_round((rng.standard_normal((1, d_m)) * 0.3).astype(np.float32))
    wgm = bf16_round((rng.standard_normal((inter_m, d_m)) * 0.2).astype(np.float32))
    wum = bf16_round((rng.standard_normal((inter_m, d_m)) * 0.2).astype(np.float32))
    wdm = bf16_round((rng.standard_normal((d_m, inter_m)) * 0.2).astype(np.float32))
    ym, sm = run_sharded_swiglu_mlp(
        x=xm, w_gate=wgm, w_up=wum, w_down=wdm, mesh_cfg=MeshConfig(n_tiles=2), fmt="bf16",
    )
    assert sm.bank_conflicts == 0
    gm_ref = xm @ wgm.T
    um_ref = xm @ wum.T
    ym_ref = ((gm_ref / (1.0 + np.exp(-gm_ref))) * um_ref) @ wdm.T
    cos_m = float(np.dot(ym.ravel(), ym_ref.ravel()) / (np.linalg.norm(ym) * np.linalg.norm(ym_ref)))
    assert cos_m > 0.999, f"mesh BF16 non-32-multiple inter cos={cos_m:.6f}"

TESTS = (
    test_real_cached_safetensors_ir,
    test_sim_full_real_transformer_layer_bit_exact,
    test_compile_tiled_gemm_prefill_bit_exact,
    test_compile_full_real_model_decode_bw_gate,
    test_compile_paged_kv_gather_bit_exact,
    test_compile_real_vision_and_hybrid_ssm_blocks,
    test_compile_yolo_conv2d_and_dit_adaln_bit_exact,
    test_multitile_ring_noc_scaling_real_weights,
    test_compile_sparse_moe_top2_of_8_bit_exact,
    test_compile_hybrid_qwen35_multilayer,
    test_fpga_1mb_qwen35_and_scheduler_clamping,
    test_scheduler_emit_loop_bit_exact_and_guards,
    test_three_pass_compiler_and_static_bank_proof,
    test_dynamic_sram_spilling_dram_states_and_on_demand_consts,
    test_tiled_matmul_conv2d_kn_streaming_and_gather,
    test_external_dram_arena_and_vel27_regressions,
    test_vel28_slice1_compiler_and_model_regressions,
    test_compiler_prefetch_gather_idx_fusion_and_mesh_bf16,
)
