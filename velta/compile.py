"""Backwards-compatible re-exports and thin IRGraph block compiler wrappers.

Low-level SRAM/DMA/FlashAttention scheduling lives in `velta.schedule`, and
full-model compilers (`CompiledTransformer`, `CompiledHybridModel`) live in
`velta.models`.
"""

from __future__ import annotations

import numpy as np

from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.isa import wait_comp, wait_dma
from velta.models import CompiledLayerAddr, CompiledTransformer, _ModelCompilerMixin
from velta.quant import GROUP_SIZE, QuantTensor
from velta.schedule import (
    DoubleBufferScheduler,
    FlashAttnSRAM,
    SRAMPlan,
    _align,
    _matmul_op_and_flags,
    _row_bytes,
    alloc_flash_attn_sram,
    build_flash_attn_consts,
    emit_tiled_flash_attention,
    flash_attn_tile_size,
)
from velta.sim import TileSim

__all__ = [
    "SRAMPlan",
    "DoubleBufferScheduler",
    "FlashAttnSRAM",
    "flash_attn_tile_size",
    "build_flash_attn_consts",
    "alloc_flash_attn_sram",
    "emit_tiled_flash_attention",
    "CompiledLayerAddr",
    "CompiledTransformer",
    "compile_tiled_gemm",
    "compile_paged_kv_attention",
    "compile_vision_mlp_and_pool",
    "compile_hybrid_shortconv_block",
    "compile_conv2d_im2col",
    "compile_dit_adaln_mlp_block",
    "compile_sparse_moe_block",
    "_ModelCompilerMixin",
    "_align",
    "_row_bytes",
    "_matmul_op_and_flags",
    "wait_comp",
    "wait_dma",
]


def _stack_quant_rows(qs: list[QuantTensor]) -> QuantTensor:
    q0 = qs[0]
    shape = (sum(q.shape[0] for q in qs), *q0.shape[1:])
    data = np.concatenate([q.data for q in qs], axis=0)
    scales = None if q0.scales is None else np.concatenate([q.scales for q in qs], axis=0)
    return QuantTensor(fmt=q0.fmt, shape=shape, data=data, scales=scales, group_size=q0.group_size)


def compile_tiled_gemm(
    *,
    sim: TileSim,
    a: np.ndarray,
    w_q: QuantTensor,
    m_tile: int = 32,
    n_tile: int = 128,
    k_tile: int = 256,
) -> tuple[bytes, int, int]:
    """Compile a dual-regime tiled GEMM (M>=16 prefill/ViT/DiT) with K-accumulation.

    Returns (encoded_program, y_dram_addr, dram_bytes_used).
    """
    _, k = a.shape
    _, wk = w_q.shape
    assert k == wk and k % GROUP_SIZE == 0
    g = IRGraph("tiled_gemm")
    x_t = g.input("a", a.shape, dtype="bf16")
    g.data[x_t] = a
    w_t = g.weight("w", w_q)
    g.mark_output(g.linear(x_t, w_t, fmt=w_q.fmt, out_name="y"))
    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=w_q.fmt, m_tile=m_tile, n_tile=n_tile, k_tile=k_tile)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["y"][0], cg.dram_used


def compile_paged_kv_attention(
    *,
    sim: TileSim,
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    page_indices: np.ndarray,
) -> tuple[bytes, int, int]:
    """Compile single-head attention over non-contiguous DRAM KV pages via DMA_GATHER.

    q: [1, hd], k_pool/v_pool: [num_pages, hd], page_indices: [seq_len] uint32.
    Returns (encoded_program, out_dram_addr, dram_bytes_used).
    """
    g = IRGraph("paged_kv_attention")
    q_t = g.input("q", q.shape, dtype="bf16")
    k_t = g.input("k_pool", k_pool.shape, dtype="bf16")
    v_t = g.input("v_pool", v_pool.shape, dtype="bf16")
    idx_t = g.input("page_indices", page_indices.shape, dtype="u32")
    g.data[q_t], g.data[k_t], g.data[v_t] = q, k_pool, v_pool
    g.data[idx_t] = np.ascontiguousarray(page_indices, dtype=np.uint32)
    g.mark_output(g.paged_attn(q_t, k_t, v_t, idx_t, out_name="out"))
    cg = compile_graph(g, cfg=sim.cfg)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["out"][0], cg.dram_used


def compile_vision_mlp_and_pool(
    *,
    sim: TileSim,
    patches: np.ndarray,
    w_fc1_q: QuantTensor,
    pool_k: int = 2,
    n_tile: int = 128,
    k_tile: int = 256,
) -> tuple[bytes, int, int, int]:
    """Compile a Vision/ViT block: 2D patch load -> tiled MATMUL_MX8 -> GELU -> RESIZE_POOL.

    patches: [M, K] BF16 (M = H_p * W_p), w_fc1_q: [N, K] MX8.
    Returns (encoded_program, fc1_dram_addr, pool_dram_addr, dram_bytes_used).
    """
    _, k = patches.shape
    _, wk = w_fc1_q.shape
    assert k == wk and w_fc1_q.fmt in ("mx8", "int8")
    g = IRGraph("vision_mlp_and_pool")
    x_t = g.input("patches", patches.shape, dtype="bf16")
    g.data[x_t] = patches
    w1_t = g.weight("w_fc1", w_fc1_q)
    fc1 = g.gelu(g.linear(x_t, w1_t, fmt=w_fc1_q.fmt), out_name="fc1")
    g.mark_output(fc1)
    g.mark_output(g.pool(fc1, mode="avgpool", k=pool_k, out_name="pooled"))
    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=w_fc1_q.fmt, n_tile=n_tile, k_tile=k_tile)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["fc1"][0], cg.io_addrs["pooled"][0], cg.dram_used


def compile_hybrid_shortconv_block(
    *,
    sim: TileSim,
    x: np.ndarray,
    norm_w: np.ndarray,
    in_proj_q: QuantTensor,
    conv_w: np.ndarray,
    out_proj_q: QuantTensor,
    eps_pow: int = 6,
    n_tile: int = 256,
) -> tuple[bytes, int, int]:
    """Compile a hybrid SSM/short-conv decode step (LFM2 / Qwen3.5 linear_attn):
    RMSNorm -> MX4 in_proj -> CONV_STEP(K=4) -> SiLU -> MX4 out_proj -> Residual.
    """
    c, k_conv = conv_w.shape
    conv_ws = np.concatenate([
        np.ascontiguousarray(conv_w, dtype=np.float32).ravel(),
        np.zeros(c * (k_conv - 1), dtype=np.float32),
    ]).reshape(c, 2 * k_conv - 1)

    g = IRGraph("hybrid_shortconv_block")
    x_t = g.input("x", x.shape, dtype="bf16")
    g.data[x_t] = x
    nw_t = g.const("norm_w", norm_w, dtype="bf16")
    cw_t = g.const("conv_ws", conv_ws, dtype="bf16")
    w_in = g.weight("in_proj", in_proj_q)
    w_out = g.weight("out_proj", out_proj_q)
    h = g.rmsnorm(x_t, nw_t, eps=10.0 ** (-eps_pow))
    mid = g.silu(g.conv_step(g.linear(h, w_in, fmt=in_proj_q.fmt), cw_t, k=k_conv))
    g.mark_output(g.add(x_t, g.linear(mid, w_out, fmt=out_proj_q.fmt), out_name="y"))
    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=in_proj_q.fmt, n_tile=n_tile)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["y"][0], cg.dram_used


def compile_conv2d_im2col(
    *,
    sim: TileSim,
    x_nhwc: np.ndarray,
    w_conv: np.ndarray,
    stride: int = 1,
    fmt: str = "mx8",
) -> tuple[bytes, int, int, tuple[int, int, int]]:
    """Compile a YOLO/CNN Conv2D + ReLU block using DMA_LOAD_2D im2col + MATMUL_MX8.

    x_nhwc: [H, W, C_in] BF16, w_conv: [C_out, K_h, K_w, C_in] (padded K_col % 32 == 0).
    Returns (encoded_program, out_dram_addr, dram_bytes_used, (oh, ow, c_out)).
    """
    h, w, cin = x_nhwc.shape
    cout, kh, kw, w_cin = w_conv.shape
    assert cin == w_cin
    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1
    k_pad = ((kh * kw * cin + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
    w_slot = SRAMPlan.for_cfg(sim.cfg).w_slot_bytes
    if cout * _row_bytes(k_pad, fmt) > w_slot or cout > 4095:
        raise MemoryError(
            f"Conv2D weights ({cout} rows x {_row_bytes(k_pad, fmt)}B) exceed single weight slot "
            f"({w_slot}B) or dim1 limit"
        )

    g = IRGraph("conv2d_im2col")
    x_t = g.input("x_nhwc", x_nhwc.shape, dtype="bf16")
    g.data[x_t] = x_nhwc
    w_t = g.weight("w_conv", w_conv, fmt=fmt)
    g.mark_output(g.relu(g.conv2d(x_t, w_t, stride=stride, fmt=fmt), out_name="y"))
    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=fmt, n_tile=cout, k_tile=k_pad)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["y"][0], cg.dram_used, (oh, ow, cout)


def compile_dit_adaln_mlp_block(
    *,
    sim: TileSim,
    tokens: np.ndarray,
    norm_w: np.ndarray,
    scale_mod: np.ndarray,
    shift_mod: np.ndarray,
    gate_mod: np.ndarray,
    w_fc1_q: QuantTensor,
    w_fc2_q: QuantTensor,
    eps_pow: int = 6,
) -> tuple[bytes, int, int]:
    """Compile a DiT / world-model AdaLN-Zero MLP block on M tokens (MX8 weights):
    h = RMSNorm(x) * scale + shift -> fc1 (MX8) -> GELU -> fc2 (MX8) -> y = x + gate * out.
    """
    m, d = tokens.shape
    g = IRGraph("dit_adaln_mlp_block")
    x_t = g.input("tokens", tokens.shape, dtype="bf16")
    g.data[x_t] = tokens
    nw_t = g.const("norm_w", norm_w, dtype="bf16")
    sc_t = g.const("scale_mod", np.broadcast_to(scale_mod, (m, d)), dtype="bf16")
    sh_t = g.const("shift_mod", np.broadcast_to(shift_mod, (m, d)), dtype="bf16")
    gt_t = g.const("gate_mod", np.broadcast_to(gate_mod, (m, d)), dtype="bf16")
    w1_t = g.weight("w_fc1", w_fc1_q)
    w2_t = g.weight("w_fc2", w_fc2_q)

    h = g.add(g.mul(g.rmsnorm(x_t, nw_t, eps=10.0 ** (-eps_pow)), sc_t), sh_t)
    mid = g.gelu(g.linear(h, w1_t, fmt=w_fc1_q.fmt))
    out = g.linear(mid, w2_t, fmt=w_fc2_q.fmt)
    g.mark_output(g.add(x_t, g.mul(out, gt_t), out_name="y"))
    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=w_fc1_q.fmt)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["y"][0], cg.dram_used


def compile_sparse_moe_block(
    *,
    sim: TileSim,
    x: np.ndarray,
    w_router_q: QuantTensor,
    experts_gate: list[QuantTensor],
    experts_up: list[QuantTensor],
    experts_down: list[QuantTensor],
    active_ids: list[int],
    gate_weights: np.ndarray,
) -> tuple[bytes, int, int, int]:
    """Compile a Sparse MoE block (Mixtral / Qwen3-MoE / DeepSeek pattern):
      1. Router logits [1, E] via MATMUL_MX8 + SOFTMAX
      2. For each active top-k expert, stream ONLY active expert MX4 weights via DMA_GATHER
         (zero DRAM reads for inactive E - k experts!), compute SwiGLU, scale by gate weight,
         and accumulate into output [1, d].
    Returns (encoded_program, router_probs_dram, out_dram, dram_bytes_used).
    """
    m, d = x.shape
    n_exp = w_router_q.shape[0]
    inter = experts_gate[0].shape[0]
    assert m == 1 and len(experts_gate) == n_exp and len(active_ids) == len(gate_weights) and len(active_ids) > 0
    fmt_e = experts_gate[0].fmt

    g = IRGraph("sparse_moe_block")
    x_t = g.input("x", x.shape, dtype="bf16")
    g.data[x_t] = x
    wr_t = g.weight("w_router", w_router_q)
    wg_t = g.weight("experts_gate", _stack_quant_rows(experts_gate))
    wu_t = g.weight("experts_up", _stack_quant_rows(experts_up))
    wd_t = g.weight("experts_down", _stack_quant_rows(experts_down))

    probs = g.softmax(g.linear(x_t, wr_t, fmt=w_router_q.fmt), out_name="router_probs")
    g.mark_output(probs)

    acc: str | None = None
    for k_i, (ei, gw) in enumerate(zip(active_ids, gate_weights)):
        idx_gu = g.const(f"idx_gu_{k_i}", np.arange(ei * inter, (ei + 1) * inter, dtype=np.uint32), dtype="u32")
        idx_dn = g.const(f"idx_dn_{k_i}", np.arange(ei * d, (ei + 1) * d, dtype=np.uint32), dtype="u32")
        gw_t = g.const(f"gw_{k_i}", np.array([float(gw)], dtype=np.float32), dtype="bf16")
        eg = g.gather_linear(x_t, wg_t, idx_gu, fmt=fmt_e)
        eu = g.gather_linear(x_t, wu_t, idx_gu, fmt=fmt_e)
        ed = g.gather_linear(g.mul(g.silu(eg), eu), wd_t, idx_dn, fmt=fmt_e)
        is_last = k_i == len(active_ids) - 1
        e_scaled = g.scale(ed, gw_t, out_name="out" if (acc is None and is_last) else None)
        acc = e_scaled if acc is None else g.add(acc, e_scaled, out_name="out" if is_last else None)
    assert acc is not None
    g.mark_output(acc)

    cg = compile_graph(g, cfg=sim.cfg, linear_fmt=fmt_e)
    cg.load_into(sim)
    return cg.program, cg.io_addrs["router_probs"][0], cg.io_addrs["out"][0], cg.dram_used
