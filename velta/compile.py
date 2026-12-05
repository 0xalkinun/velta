"""Minimal compiler for Velta: dual-regime tiling, static SRAM layout,
and async double-buffered DMA scheduling emitting 16-opcode binary ISA.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from velta.ir import SafetensorsStore, default_weight_fmt
from velta.isa import (
    FMT_TO_CODE,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SUBFMT_ALT,
    MM_TRANSPOSE_B,
    Op,
    ReduceOp,
    VecOp,
    encode_program,
    wait_comp,
    wait_dma,
)
from velta.quant import BLOCK_NBYTES, GROUP_SIZE, QuantTensor, bf16_round, pack_blocks, quantize
from velta.sim import EDGE_LPDDR5X_CFG, SimStats, TileConfig, TileSim


def _align(x: int, a: int = 64) -> int:
    return (x + a - 1) & ~(a - 1)


def _row_bytes(k: int, fmt: str) -> int:
    if fmt == "bf16":
        return k * 2
    return (k // GROUP_SIZE) * BLOCK_NBYTES[fmt]


def _matmul_op_and_flags(fmt: str) -> tuple[Op, int]:
    if fmt == "mx4":
        return Op.MATMUL_MX4, 0
    if fmt == "int4":
        return Op.MATMUL_MX4, MM_SUBFMT_ALT
    if fmt == "mx8":
        return Op.MATMUL_MX8, 0
    if fmt == "int8":
        return Op.MATMUL_MX8, MM_SUBFMT_ALT
    if fmt == "bf16":
        return Op.MATMUL_BF16, 0
    raise ValueError(f"Unsupported matmul fmt: {fmt!r}")


@dataclass
class SRAMPlan:
    """Bank-separated static SRAM partition (zero DMA/MAC bank conflicts)."""

    act_base: int
    act_limit: int
    w_ping: int
    w_pong: int
    w_slot_bytes: int
    _cursor: int = 0

    @classmethod
    def for_cfg(cls, cfg: TileConfig) -> SRAMPlan:
        bank = cfg.sram_bank_bytes
        # Banks 0..3: activations/KV/norms; Banks 4..5: weight PING; Banks 6..7: weight PONG.
        return cls(
            act_base=0,
            act_limit=4 * bank,
            w_ping=4 * bank,
            w_pong=6 * bank,
            w_slot_bytes=2 * bank,
            _cursor=0,
        )

    def alloc(self, nbytes: int, align: int = 64) -> int:
        addr = _align(self._cursor, align)
        nxt = addr + nbytes
        if nxt > self.act_limit:
            raise MemoryError(f"SRAM activation partition overflow: need {nxt} > {self.act_limit}")
        self._cursor = nxt
        return addr


class DoubleBufferScheduler:
    """Schedules tiled linear projections with bank-separated ping-pong DMA overlap.

    Keeps one prefetched tile in flight even across consecutive linear projections
    and vector ops, maximizing sustained commodity DRAM bandwidth.
    """

    def __init__(self, sram: SRAMPlan):
        self.sram = sram
        self.prog: list[Inst] = []
        self._bufs = (sram.w_ping, sram.w_pong)
        self._toggle = 0  # 0 -> PING (slot 0), 1 -> PONG (slot 1)
        # Pending prefetched tile: (slot, sram_addr, dram_addr, size) or None
        self._prefetched: tuple[int, int] | None = None

    def _issue_load(self, dram_addr: int, nbytes: int, fmt: str) -> tuple[int, int]:
        slot = self._toggle
        buf = self._bufs[slot]
        if nbytes > self.sram.w_slot_bytes:
            raise MemoryError(f"Tile {nbytes}B exceeds weight slot {self.sram.w_slot_bytes}B")
        self.prog.append(
            Inst(
                op=Op.DMA_LOAD,
                slot=slot,
                fmt=int(FMT_TO_CODE[fmt]),
                sram_addr=buf,
                dram_addr=dram_addr,
                size=nbytes,
            )
        )
        self._toggle ^= 1
        return slot, buf

    def prefetch_first_tile(self, dram_addr: int, n: int, k: int, fmt: str, n_tile: int) -> None:
        """Start DMA for the first tile of an upcoming linear projection (hides vector/norm latency)."""
        assert self._prefetched is None
        nt = min(n, n_tile)
        nb = nt * _row_bytes(k, fmt)
        self._prefetched = self._issue_load(dram_addr, nb, fmt)

    def emit_linear_decode(
        self,
        *,
        dst_sram: int,
        src_sram: int,
        w_dram: int,
        m: int,
        n: int,
        k: int,
        fmt: str,
        n_tile: int = 256,
        next_prefetch: tuple[int, int, int, str, int] | None = None,
    ) -> None:
        """Emit double-buffered skinny GEMV (M=1..4) streaming output channels N."""
        op, base_flags = _matmul_op_and_flags(fmt)
        rbytes = _row_bytes(k, fmt)
        # Cap n_tile so each tile fits in a single weight bank slot (<=4095 dim1 limit)
        max_n = min(4095, self.sram.w_slot_bytes // rbytes)
        nt = max(32, min(n_tile, max_n))
        tiles = [(n0, min(nt, n - n0)) for n0 in range(0, n, nt)]

        if self._prefetched is not None:
            cur_slot, cur_buf = self._prefetched
            self._prefetched = None
        else:
            n0, tn = tiles[0]
            cur_slot, cur_buf = self._issue_load(w_dram + n0 * rbytes, tn * rbytes, fmt)

        for idx, (n0, tn) in enumerate(tiles):
            # Wait only for the current tile's DMA slot
            self.prog.append(wait_dma(1 << cur_slot))
            # Immediately launch next tile (or next projection's tile 0) into the opposite bank!
            if idx + 1 < len(tiles):
                n1, tn1 = tiles[idx + 1]
                nxt_slot, nxt_buf = self._issue_load(w_dram + n1 * rbytes, tn1 * rbytes, fmt)
            elif next_prefetch is not None:
                nd, nn, nk, nf, nnt = next_prefetch
                nr = _row_bytes(nk, nf)
                nmax = min(4095, self.sram.w_slot_bytes // nr)
                t0 = min(nn, max(32, min(nnt, nmax)))
                self._prefetched = self._issue_load(nd, t0 * nr, nf)
                nxt_slot, nxt_buf = -1, -1
            else:
                nxt_slot, nxt_buf = -1, -1

            # Compute overlaps 100% with the in-flight DMA in the opposite SRAM bank
            for row in range(m):
                self.prog.append(
                    Inst(
                        op=op,
                        flags=base_flags,
                        dst=dst_sram + (row * n + n0) * 2,
                        src0=src_sram + row * k * 2,
                        src1=cur_buf,
                        dim0=1,
                        dim1=tn,
                        dim2=k,
                    )
                )
            cur_slot, cur_buf = nxt_slot, nxt_buf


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
    m, k = a.shape
    n, wk = w_q.shape
    assert k == wk and k % GROUP_SIZE == 0
    fmt = w_q.fmt
    op, base_flags = _matmul_op_and_flags(fmt)

    # Repack weights into (n_blocks, k_blocks) contiguous DRAM tiles so each (N_t, K_t) is 1 DMA burst
    dram_ptr = 0
    def dalloc(sz: int) -> int:
        nonlocal dram_ptr
        addr = dram_ptr
        dram_ptr = _align(dram_ptr + sz, 64)
        return addr

    a_dram = dalloc(m * k * 2)
    sim.dram_write_bf16(a_dram, a)
    y_dram = dalloc(m * n * 2)

    # Pre-tile weight blocks in DRAM along (N, K) for single-burst 1D DMA
    tile_w_dram: dict[tuple[int, int], tuple[int, int]] = {}
    w_full = pack_blocks(w_q)
    full_row_b = _row_bytes(k, fmt)
    for n0 in range(0, n, n_tile):
        tn = min(n_tile, n - n0)
        for k0 in range(0, k, k_tile):
            tk = min(k_tile, k - k0)
            tk_b = _row_bytes(tk, fmt)
            k0_b = _row_bytes(k0, fmt)
            chunk = bytearray()
            for r in range(n0, n0 + tn):
                off = r * full_row_b + k0_b
                chunk.extend(w_full[off : off + tk_b])
            addr = dalloc(len(chunk))
            sim.dram_write(addr, bytes(chunk))
            tile_w_dram[(n0, k0)] = (addr, len(chunk))

    sram = SRAMPlan.for_cfg(sim.cfg)
    s_a = sram.alloc(m_tile * k_tile * 2)
    s_acc = sram.alloc(m_tile * n_tile * 4)
    s_out = sram.alloc(m_tile * n_tile * 2)
    sched = DoubleBufferScheduler(sram)

    # Iterate (m0, n0, k0): reuse loaded weights across all m_tile tokens/patches!
    for m0 in range(0, m, m_tile):
        tm = min(m_tile, m - m0)
        for n0 in range(0, n, n_tile):
            tn = min(n_tile, n - n0)
            k_steps = list(range(0, k, k_tile))
            # Prologue: load first weight tile
            w_addr0, w_sz0 = tile_w_dram[(n0, k_steps[0])]
            cur_slot, cur_buf = sched._issue_load(w_addr0, w_sz0, fmt)
            for ki, k0 in enumerate(k_steps):
                tk = min(k_tile, k - k0)
                # Load A[m0:m0+tm, k0:k0+tk] via 2D DMA into activation bank
                sched.prog.append(
                    Inst(
                        op=Op.DMA_LOAD_2D,
                        slot=2,
                        fmt=int(FMT_TO_CODE["bf16"]),
                        sram_addr=s_a,
                        dram_addr=a_dram + (m0 * k + k0) * 2,
                        size=(tm << 12) | (tk * 2),
                        stride=k * 2,
                    )
                )
                sched.prog.append(wait_dma((1 << cur_slot) | (1 << 2)))
                if ki + 1 < len(k_steps):
                    w_addr1, w_sz1 = tile_w_dram[(n0, k_steps[ki + 1])]
                    nxt_slot, nxt_buf = sched._issue_load(w_addr1, w_sz1, fmt)
                else:
                    nxt_slot, nxt_buf = -1, -1

                is_first = ki == 0
                is_last = ki == len(k_steps) - 1
                flags = base_flags
                if not is_first:
                    flags |= MM_ACCUMULATE
                if not is_last:
                    flags |= MM_OUT_FP32
                dst = s_out if is_last else s_acc
                if not is_first and is_last:
                    # Accumulate into s_acc (FP32) and write BF16 to s_acc? Use s_acc then copy or accumulate in s_acc!
                    # Write final BF16 directly into s_acc (since s_acc has FP32 input read before overwrite!)
                    dst = s_acc
                sched.prog.append(
                    Inst(op=op, flags=flags, dst=dst, src0=s_a, src1=cur_buf, dim0=tm, dim1=tn, dim2=tk)
                )
                cur_slot, cur_buf = nxt_slot, nxt_buf
                if is_last:
                    sched.prog.append(wait_comp())
                    # Store each output row [m0+r, n0:n0+tn] back to DRAM
                    for r in range(tm):
                        sched.prog.append(
                            Inst(
                                op=Op.DMA_STORE,
                                slot=3,
                                fmt=int(FMT_TO_CODE["bf16"]),
                                sram_addr=dst + r * tn * 2,
                                dram_addr=y_dram + ((m0 + r) * n + n0) * 2,
                                size=tn * 2,
                            )
                        )
                    sched.prog.append(wait_dma(1 << 3))

    sched.prog.append(Inst(op=Op.HALT))
    return encode_program(sched.prog), y_dram, dram_ptr


# ---------------------------------------------------------------------------
# Full-model Transformer Compiler (real HF safetensors -> deterministic decode)
# ---------------------------------------------------------------------------

@dataclass
class CompiledLayerAddr:
    norm1_dram: int
    norm2_dram: int
    q_dram: int
    k_dram: int
    v_dram: int
    o_dram: int
    gate_dram: int
    up_dram: int
    down_dram: int
    fmts: dict[str, str]
    k_cache_dram: int
    v_cache_dram: int


class CompiledTransformer:
    """Full multi-layer Transformer compiled to Velta's 16-opcode ISA on TileSim."""

    def __init__(
        self,
        store: SafetensorsStore,
        *,
        cfg: TileConfig = EDGE_LPDDR5X_CFG,
        linear_fmt: str = "mx4",
        head_fmt: str = "mx8",
        max_ctx: int = 128,
        n_layers: int | None = None,
        n_tile: int = 256,
    ):
        self.cfg = cfg
        self.mc = store.config
        self.d = int(self.mc["hidden_size"])
        self.n_layers = int(n_layers if n_layers is not None else self.mc["num_hidden_layers"])
        self.n_h = int(self.mc["num_attention_heads"])
        self.n_kv = int(self.mc.get("num_key_value_heads", self.n_h))
        self.hd = int(self.mc.get("head_dim", self.d // self.n_h))
        self.kv_dim = self.n_kv * self.hd
        self.inter = int(self.mc["intermediate_size"])
        self.vocab = int(self.mc["vocab_size"])
        self.eps_pow = int(round(-math.log10(float(self.mc.get("rms_norm_eps", 1e-5)))))
        self.rope_theta = float(self.mc.get("rope_theta", 10000.0))
        self.max_ctx = max_ctx
        self.n_tile = n_tile

        # Size DRAM generously for packed weights + embeddings + KV cache
        self.sim = TileSim(dram_mb=256, cfg=cfg)
        self._dram_ptr = 0

        # Embeddings (host lookup table or DRAM) + quantized lm_head
        emb = store.load("model.embed_tokens.weight")
        self.embed_table = bf16_round(emb)
        lm_w = store.load("lm_head.weight") if "lm_head.weight" in store else emb
        self.head_fmt = head_fmt
        self.lm_head_q = quantize(lm_w, head_fmt)
        self.lm_head_dram = self._write_quant(self.lm_head_q)
        self.final_norm_dram = self._write_bf16(store.load("model.norm.weight"))

        # Precompute RoPE [max_ctx, 2, hd//2] in DRAM
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))
        self.rope_dram: list[int] = []
        for pos in range(max_ctx):
            ang = pos * inv_freq
            cs = np.stack([np.cos(ang), np.sin(ang)], axis=0)
            self.rope_dram.append(self._write_bf16(cs))

        self.scale_dram = self._write_bf16(np.array([1.0 / math.sqrt(self.hd)], dtype=np.float32))
        self.x_dram = self._alloc_dram(self.d * 2)
        self.logits_dram = self._alloc_dram(self.vocab * 2)

        # Pack all layers into DRAM
        self.layers: list[CompiledLayerAddr] = []
        self.quant_weights: list[dict[str, QuantTensor | np.ndarray]] = []
        for li in range(self.n_layers):
            pfx = f"model.layers.{li}"
            wdict: dict[str, QuantTensor | np.ndarray] = {}
            n1 = store.load(f"{pfx}.input_layernorm.weight")
            n2 = store.load(f"{pfx}.post_attention_layernorm.weight")
            wdict["norm1"] = n1
            wdict["norm2"] = n2

            fmts: dict[str, str] = {}
            addrs: dict[str, int] = {}
            for short, sub in [
                ("q_proj", "self_attn.q_proj.weight"),
                ("k_proj", "self_attn.k_proj.weight"),
                ("v_proj", "self_attn.v_proj.weight"),
                ("o_proj", "self_attn.o_proj.weight"),
                ("gate_proj", "mlp.gate_proj.weight"),
                ("up_proj", "mlp.up_proj.weight"),
                ("down_proj", "mlp.down_proj.weight"),
            ]:
                w = store.load(f"{pfx}.{sub}")
                fmt = default_weight_fmt(short, w.shape, linear_fmt=linear_fmt)
                q = quantize(w, fmt)
                fmts[short] = fmt
                wdict[short] = q
                addrs[short] = self._write_quant(q)

            # DRAM KV cache: K[n_kv, max_ctx, hd], V[n_kv, hd, max_ctx] (BF16)
            kc_dram = self._alloc_dram(self.n_kv * max_ctx * self.hd * 2)
            vc_dram = self._alloc_dram(self.n_kv * self.hd * max_ctx * 2)
            self.layers.append(
                CompiledLayerAddr(
                    norm1_dram=self._write_bf16(n1),
                    norm2_dram=self._write_bf16(n2),
                    q_dram=addrs["q_proj"],
                    k_dram=addrs["k_proj"],
                    v_dram=addrs["v_proj"],
                    o_dram=addrs["o_proj"],
                    gate_dram=addrs["gate_proj"],
                    up_dram=addrs["up_proj"],
                    down_dram=addrs["down_proj"],
                    fmts=fmts,
                    k_cache_dram=kc_dram,
                    v_cache_dram=vc_dram,
                )
            )
            self.quant_weights.append(wdict)

        self.dram_used_bytes = self._dram_ptr

    def _alloc_dram(self, nbytes: int) -> int:
        addr = self._dram_ptr
        self._dram_ptr = _align(self._dram_ptr + nbytes, 64)
        return addr

    def _write_bf16(self, arr: np.ndarray) -> int:
        addr = self._alloc_dram(arr.size * 2)
        self.sim.dram_write_bf16(addr, arr)
        return addr

    def _write_quant(self, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        addr = self._alloc_dram(len(raw))
        self.sim.dram_write(addr, raw)
        return addr

    def compile_decode_step(self, pos: int) -> bytes:
        """Compile a complete deterministic multi-layer decode step at sequence index `pos`."""
        seq_len = pos + 1
        sram = SRAMPlan.for_cfg(self.cfg)
        d, kv_dim, hd, n_h, n_kv, inter = self.d, self.kv_dim, self.hd, self.n_h, self.n_kv, self.inter
        group = n_h // n_kv

        s_x = sram.alloc(d * 2)
        s_h = sram.alloc(d * 2)
        s_n1 = sram.alloc(d * 2)
        s_n2 = sram.alloc(d * 2)
        s_rope = sram.alloc(hd * 2)
        s_scale = sram.alloc(64)
        s_q = sram.alloc(d * 2)
        s_k = sram.alloc(kv_dim * 2)
        s_v = sram.alloc(kv_dim * 2)
        s_attn = sram.alloc(d * 2)
        s_o = sram.alloc(d * 2)
        s_gate = sram.alloc(inter * 2)
        s_up = sram.alloc(inter * 2)
        s_scores = sram.alloc(self.max_ctx * 2)
        s_kc = sram.alloc(n_kv * self.max_ctx * hd * 2)
        s_vc = sram.alloc(n_kv * hd * self.max_ctx * 2)
        s_logits = sram.alloc(self.vocab * 2)

        sched = DoubleBufferScheduler(sram)
        prog = sched.prog

        # Load input embedding, RoPE[pos], attention scale, and prefetch layer 0 q_proj immediately!
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_x, dram_addr=self.x_dram, size=d * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_rope, dram_addr=self.rope_dram[pos], size=hd * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_scale, dram_addr=self.scale_dram, size=2))

        for li, ly in enumerate(self.layers):
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_n1, dram_addr=ly.norm1_dram, size=d * 2))
            prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_n2, dram_addr=ly.norm2_dram, size=d * 2))
            prog.append(wait_dma(1 << 2))
            if li == 0:
                sched.prefetch_first_tile(ly.q_dram, d, d, ly.fmts["q_proj"], self.n_tile)

            prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n1, dim0=1, dim1=d, dim2=self.eps_pow))
            prog.append(wait_comp())

            # Q -> K -> V chained with cross-op double-buffered prefetching
            sched.emit_linear_decode(
                dst_sram=s_q, src_sram=s_h, w_dram=ly.q_dram, m=1, n=d, k=d, fmt=ly.fmts["q_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.k_dram, kv_dim, d, ly.fmts["k_proj"], self.n_tile),
            )
            sched.emit_linear_decode(
                dst_sram=s_k, src_sram=s_h, w_dram=ly.k_dram, m=1, n=kv_dim, k=d, fmt=ly.fmts["k_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.v_dram, kv_dim, d, ly.fmts["v_proj"], self.n_tile),
            )
            sched.emit_linear_decode(
                dst_sram=s_v, src_sram=s_h, w_dram=ly.v_dram, m=1, n=kv_dim, k=d, fmt=ly.fmts["v_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.o_dram, d, d, ly.fmts["o_proj"], self.n_tile),
            )
            prog.append(wait_comp())

            # RoPE on Q and K
            prog.append(Inst(op=Op.ROPE, dst=s_q, src0=s_q, src1=s_rope, dim0=n_h, dim1=hd, dim2=pos))
            prog.append(Inst(op=Op.ROPE, dst=s_k, src0=s_k, src1=s_rope, dim0=n_kv, dim1=hd, dim2=pos))
            prog.append(wait_comp())

            # Persist new K[pos] and V[pos] into contiguous DRAM KV cache (1 burst per head!)
            for h_kv in range(n_kv):
                off = (h_kv * self.max_ctx + pos) * hd * 2
                prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_k + h_kv * hd * 2, dram_addr=ly.k_cache_dram + off, size=hd * 2))
                prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_v + h_kv * hd * 2, dram_addr=ly.v_cache_dram + off, size=hd * 2))
            for h_kv in range(n_kv):
                d_off = h_kv * self.max_ctx * hd * 2
                s_off = h_kv * seq_len * hd * 2
                prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_kc + s_off, dram_addr=ly.k_cache_dram + d_off, size=seq_len * hd * 2))
                prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_vc + s_off, dram_addr=ly.v_cache_dram + d_off, size=seq_len * hd * 2))
            prog.append(wait_dma(1 << 2))

            # GQA Attention in SRAM (V read directly as [seq_len, hd] via MM_TRANSPOSE_B)
            for h in range(n_h):
                h_kv = h // group
                kv_off = h_kv * seq_len * hd * 2
                prog.extend([
                    Inst(op=Op.MATMUL_BF16, dst=s_scores, src0=s_q + h * hd * 2, src1=s_kc + kv_off, dim0=1, dim1=seq_len, dim2=hd),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=s_scores, src0=s_scores, src1=s_scale, dim0=1, dim1=seq_len),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=s_scores, src0=s_scores, dim0=1, dim1=seq_len),
                    Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=s_attn + h * hd * 2, src0=s_scores, src1=s_vc + kv_off, dim0=1, dim1=hd, dim2=seq_len),
                ])
            prog.append(wait_comp())

            # O_proj (already prefetched!) -> prefetch gate_proj -> residual + RMSNorm2
            sched.emit_linear_decode(
                dst_sram=s_o, src_sram=s_attn, w_dram=ly.o_dram, m=1, n=d, k=d, fmt=ly.fmts["o_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.gate_dram, inter, d, ly.fmts["gate_proj"], self.n_tile),
            )
            prog.append(wait_comp())
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_o, dim0=1, dim1=d))
            prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n2, dim0=1, dim1=d, dim2=self.eps_pow))
            prog.append(wait_comp())

            # SwiGLU MLP: gate -> up -> SiLU*up -> down -> prefetch next layer q_proj (or lm_head!)
            sched.emit_linear_decode(
                dst_sram=s_gate, src_sram=s_h, w_dram=ly.gate_dram, m=1, n=inter, k=d, fmt=ly.fmts["gate_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.up_dram, inter, d, ly.fmts["up_proj"], self.n_tile),
            )
            sched.emit_linear_decode(
                dst_sram=s_up, src_sram=s_h, w_dram=ly.up_dram, m=1, n=inter, k=d, fmt=ly.fmts["up_proj"], n_tile=self.n_tile,
                next_prefetch=(ly.down_dram, d, inter, ly.fmts["down_proj"], self.n_tile),
            )
            prog.append(wait_comp())
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_gate, src0=s_gate, dim0=1, dim1=inter))
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_gate, src0=s_gate, src1=s_up, dim0=1, dim1=inter))
            prog.append(wait_comp())

            if li + 1 < self.n_layers:
                nxt = self.layers[li + 1]
                nxt_pre = (nxt.q_dram, d, d, nxt.fmts["q_proj"], self.n_tile)
            else:
                nxt_pre = (self.lm_head_dram, self.vocab, d, self.head_fmt, self.n_tile)

            sched.emit_linear_decode(
                dst_sram=s_o, src_sram=s_gate, w_dram=ly.down_dram, m=1, n=d, k=inter, fmt=ly.fmts["down_proj"], n_tile=self.n_tile,
                next_prefetch=nxt_pre,
            )
            prog.append(wait_comp())
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_o, dim0=1, dim1=d))

        # Final RMSNorm + MX8 lm_head -> DMA_STORE logits -> HALT
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_n1, dram_addr=self.final_norm_dram, size=d * 2))
        prog.append(wait_dma(1 << 2))
        prog.append(wait_comp())
        prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n1, dim0=1, dim1=d, dim2=self.eps_pow))
        prog.append(wait_comp())
        sched.emit_linear_decode(
            dst_sram=s_logits, src_sram=s_h, w_dram=self.lm_head_dram, m=1, n=self.vocab, k=d, fmt=self.head_fmt, n_tile=self.n_tile
        )
        prog.append(wait_comp())
        prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_logits, dram_addr=self.logits_dram, size=self.vocab * 2))
        prog.append(wait_dma(1 << 2))
        prog.append(Inst(op=Op.HALT))
        return encode_program(prog)

    def run_token(self, token_id: int, pos: int) -> tuple[np.ndarray, SimStats]:
        """Run one full autoregressive decode step on TileSim and return (logits, stats)."""
        self.sim.dram_write_bf16(self.x_dram, self.embed_table[token_id : token_id + 1])
        prog = self.compile_decode_step(pos)
        stats = self.sim.run(prog)
        logits = self.sim.dram_read_bf16(self.logits_dram, (self.vocab,))
        return logits, stats
