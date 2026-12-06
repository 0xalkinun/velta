"""Minimal compiler for Velta: dual-regime tiling, static SRAM layout,
and async double-buffered DMA scheduling emitting 16-opcode binary ISA.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from velta.ir import GGUFStore, SafetensorsStore, default_weight_fmt
from velta.isa import (
    FMT_TO_CODE,
    Inst,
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
from velta.runtime import ExecResult, SimBackend, VeltaBackend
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
        # Reserve 64B guard tail on weight slots so 256-bit compute reads never spill into the next bank.
        return cls(
            act_base=0,
            act_limit=4 * bank,
            w_ping=4 * bank,
            w_pong=6 * bank,
            w_slot_bytes=2 * bank - 64,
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
        # Pending prefetched tile: (slot, sram_addr) or None
        self._prefetched: tuple[int, int] | None = None
        self._loop_depth = 0

    def _clamp_n_tile(self, n: int, k: int, fmt: str, n_tile: int) -> int:
        if n <= 0 or n_tile <= 0:
            raise ValueError(f"n and n_tile must be positive (got n={n}, n_tile={n_tile})")
        rbytes = _row_bytes(k, fmt)
        if rbytes <= 0:
            raise ValueError(f"Invalid row size ({rbytes}B) for K={k}, fmt={fmt}")
        max_n = min(4095, self.sram.w_slot_bytes // rbytes)
        if max_n < 1:
            raise MemoryError(
                f"Single weight row ({rbytes}B for K={k}, fmt={fmt}) exceeds weight slot {self.sram.w_slot_bytes}B"
            )
        return min(n, n_tile, max_n)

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

    def prefetch_first_tile(self, dram_addr: int, n: int, k: int, fmt: str, n_tile: int) -> int:
        """Start DMA for the first tile of an upcoming linear projection (hides vector/norm latency)."""
        if self._prefetched is not None:
            raise ValueError("Cannot prefetch while another prefetched tile is pending")
        nt = self._clamp_n_tile(n, k, fmt, n_tile)
        nb = nt * _row_bytes(k, fmt)
        self._prefetched = self._issue_load(dram_addr, nb, fmt)
        return nt

    def emit_loop(self, count: int, body_fn: Callable[[], None]) -> None:
        """Emit a hardware Op.LOOP block repeating `body_fn()` `count` times (max depth 4)."""
        if isinstance(count, bool) or not (1 <= count <= 65535):
            raise ValueError(f"Loop count must be in [1, 65535] (got {count!r})")
        if self._loop_depth >= 4:
            raise ValueError("Hardware loop nesting depth cannot exceed 4")
        if self._prefetched is not None:
            raise ValueError("Cannot enter emit_loop with a pending prefetched tile")
        if count == 1:
            body_fn()
            if self._prefetched is not None:
                raise ValueError("emit_loop body left a pending prefetched tile")
            return

        start_pc = len(self.prog)
        if start_pc > 0xFFFFFF:
            raise ValueError(f"Loop target PC {start_pc} exceeds 24-bit ISA dst field")
        start_toggle = self._toggle
        self._loop_depth += 1
        try:
            body_fn()
        finally:
            self._loop_depth -= 1
        if len(self.prog) <= start_pc:
            raise ValueError("emit_loop body must emit at least one instruction")
        if self._prefetched is not None:
            raise ValueError("emit_loop body left a pending prefetched tile")
        if self._toggle != start_toggle:
            raise ValueError(
                "emit_loop body changed ping-pong toggle parity; "
                "odd weight-tile loads inside a loop would corrupt banks across iterations"
            )
        self.prog.append(Inst(op=Op.LOOP, dst=start_pc, dim0=count))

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
        nt = self._clamp_n_tile(n, k, fmt, n_tile)
        tiles = [(n0, min(nt, n - n0)) for n0 in range(0, n, nt)]

        if self._prefetched is not None:
            cur_slot, cur_buf = self._prefetched
            self._prefetched = None
        else:
            n0, tn = tiles[0]
            cur_slot, cur_buf = self._issue_load(w_dram + n0 * rbytes, tn * rbytes, fmt)

        for idx, (n0, tn) in enumerate(tiles):
            # Wait for current tile's DMA slot + ensure previous MAC finished reading the opposite bank
            # (0 stall cycles when DRAM-bound; guarantees zero WAR hazard on any MAC/DMA ratio).
            self.prog.append(wait_dma(1 << cur_slot))
            self.prog.append(wait_comp())
            # Immediately launch next tile (or next projection's tile 0) into the opposite bank!
            if idx + 1 < len(tiles):
                n1, tn1 = tiles[idx + 1]
                nxt_slot, nxt_buf = self._issue_load(w_dram + n1 * rbytes, tn1 * rbytes, fmt)
            elif next_prefetch is not None:
                nd, nn, nk, nf, nnt = next_prefetch
                t0 = self._clamp_n_tile(nn, nk, nf, nnt)
                self._prefetched = self._issue_load(nd, t0 * _row_bytes(nk, nf), nf)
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


@dataclass(frozen=True)
class FlashAttnSRAM:
    """Bank-separated SRAM layout for ping-pong tiled online-softmax FlashAttention."""

    b_kv: int
    hd: int
    group: int
    consts: int
    ones: int
    zeros: int
    rms_x_tmpl: int
    rms_w: int
    pair_m: int
    l_fp32: int
    l_bf16: int
    o_fp32: int
    scores: int
    mvec: int
    m_new: int
    alpha: int
    rms_x: int
    inv_l: int
    ssm_l: int
    ssm_o: int
    kc_ping: int
    vc_ping: int
    kc_pong: int
    vc_pong: int


def flash_attn_tile_size(cfg: TileConfig, hd: int) -> int:
    """Pick KV tile length B_kv so one (K_t, V_t) tile fits strictly inside a single SRAM bank."""
    if hd <= 0:
        raise ValueError(f"head_dim must be positive (got {hd})")
    bank = cfg.sram_bank_bytes
    b_kv = min(64, max(16, bank // (4 * hd)))
    if 2 * b_kv * hd * 2 > bank:
        raise MemoryError(
            f"Single FlashAttention KV tile (B_kv={b_kv}, hd={hd}, {2 * b_kv * hd * 2}B) exceeds SRAM bank {bank}B"
        )
    return b_kv


def build_flash_attn_consts(b_kv: int, hd: int) -> tuple[np.ndarray, dict[str, int]]:
    """Build packed BF16 constant table for tiled online-softmax FlashAttention.

    Layout (contiguous BF16):
      - ones       : [max(b_kv, hd)] of 1.0
      - zeros      : [hd] of 0.0
      - rms_x_tmpl : [4] = [2**-16, 0.0, 0.0, 0.0] (exact in BF16)
      - rms_w      : [4] = [32768.0, 0.0, 0.0, 0.0] (2**15, exact in BF16)
    """
    if b_kv <= 0 or hd <= 0:
        raise ValueError(f"b_kv and hd must be positive (got b_kv={b_kv}, hd={hd})")
    n_ones = max(b_kv, hd)
    n_zeros = max(hd, 2)
    ones = np.ones((n_ones,), dtype=np.float32)
    zeros = np.zeros((n_zeros,), dtype=np.float32)
    rms_x_tmpl = np.array([2.0**-16, 0.0, 0.0, 0.0], dtype=np.float32)
    rms_w = np.array([32768.0, 0.0, 0.0, 0.0], dtype=np.float32)
    packed = np.concatenate([ones, zeros, rms_x_tmpl, rms_w])
    offsets = {
        "ones": 0,
        "zeros": n_ones * 2,
        "rms_x_tmpl": (n_ones + n_zeros) * 2,
        "rms_w": (n_ones + n_zeros + 4) * 2,
        "nbytes": int(packed.size * 2),
    }
    return packed, offsets


def alloc_flash_attn_sram(
    sram: SRAMPlan,
    cfg: TileConfig,
    *,
    hd: int,
    group: int,
    b_kv: int | None = None,
) -> FlashAttnSRAM:
    """Allocate Bank 0 FlashAttention scratch/consts and reserve Bank 1/2 KV ping-pong tiles."""
    if hd <= 0 or group <= 0:
        raise ValueError(f"hd and group must be positive (got hd={hd}, group={group})")
    bank = cfg.sram_bank_bytes
    b_kv_eff = flash_attn_tile_size(cfg, hd) if b_kv is None else b_kv
    if b_kv_eff <= 0:
        raise ValueError(f"b_kv must be positive (got {b_kv_eff})")
    _, meta = build_flash_attn_consts(b_kv_eff, hd)

    s_consts = sram.alloc(meta["nbytes"])
    s_pair_m = sram.alloc(group * 4)
    s_l_fp32 = sram.alloc(group * 4)
    s_l_bf16 = sram.alloc(group * 2)
    s_o_fp32 = sram.alloc(group * hd * 4)
    s_scores = sram.alloc(b_kv_eff * 2)
    s_mvec = sram.alloc(b_kv_eff * 2)
    # Pack scalar/small scratch in one 64B-aligned Bank 0 block (all 4B-aligned)
    s_scalar = sram.alloc(64)
    s_ssm_o = sram.alloc(4 * hd * 2)
    if sram._cursor > bank:
        raise MemoryError(f"FlashAttention Bank 0 overflow: {sram._cursor} > {bank}")

    tile_bytes = b_kv_eff * hd * 2
    kc_ping = bank
    vc_ping_aligned = _align(kc_ping + tile_bytes, 64)
    vc_ping = vc_ping_aligned if vc_ping_aligned + tile_bytes <= 2 * bank else (kc_ping + tile_bytes)
    kc_pong = 2 * bank
    vc_pong_aligned = _align(kc_pong + tile_bytes, 64)
    vc_pong = vc_pong_aligned if vc_pong_aligned + tile_bytes <= 3 * bank else (kc_pong + tile_bytes)
    if vc_ping + tile_bytes > 2 * bank or vc_pong + tile_bytes > 3 * bank:
        raise MemoryError(f"FlashAttention KV tile ({tile_bytes}B x 2) overflows single SRAM bank ({bank}B)")

    return FlashAttnSRAM(
        b_kv=b_kv_eff,
        hd=hd,
        group=group,
        consts=s_consts,
        ones=s_consts + meta["ones"],
        zeros=s_consts + meta["zeros"],
        rms_x_tmpl=s_consts + meta["rms_x_tmpl"],
        rms_w=s_consts + meta["rms_w"],
        pair_m=s_pair_m,
        l_fp32=s_l_fp32,
        l_bf16=s_l_bf16,
        o_fp32=s_o_fp32,
        scores=s_scores,
        mvec=s_mvec,
        m_new=s_scalar + 0,
        alpha=s_scalar + 4,
        rms_x=s_scalar + 8,
        inv_l=s_scalar + 16,
        ssm_l=s_scalar + 24,
        ssm_o=s_ssm_o,
        kc_ping=kc_ping,
        vc_ping=vc_ping,
        kc_pong=kc_pong,
        vc_pong=vc_pong,
    )


def emit_tiled_flash_attention(
    prog: list[Inst],
    *,
    fa: FlashAttnSRAM,
    s_q: int,
    s_k: int | None,
    s_v: int | None,
    s_o: int,
    s_scale: int,
    k_cache_dram: int,
    v_cache_dram: int,
    n_h: int,
    n_kv: int,
    hd: int,
    pos: int,
    max_ctx: int,
    store_kv: bool = True,
) -> None:
    """Emit bank-separated ping-pong tiled online-softmax GQA FlashAttention.

    Uses frozen v0.1 ISA opcodes only (zero bank conflicts across Bank 0 activations,
    Bank 1 KV ping / slot 2, Bank 2 KV pong / slot 3, and Banks 4..7 weights / slots 0..1).
    """
    if not (0 <= pos < max_ctx):
        raise ValueError(f"pos={pos} out of range [0, {max_ctx})")
    if n_kv <= 0 or n_h <= 0 or n_h % n_kv != 0:
        raise ValueError(f"Invalid GQA head counts: n_h={n_h}, n_kv={n_kv}")

    seq_len = pos + 1
    group = n_h // n_kv
    if fa.hd != hd or fa.group != group:
        raise ValueError(f"FlashAttnSRAM geometry mismatch: fa=(hd={fa.hd}, group={fa.group}) vs (hd={hd}, group={group})")
    b_kv = fa.b_kv
    kv_stride = max_ctx * hd * 2
    bf16_fmt = int(FMT_TO_CODE["bf16"])

    # 1. Persist K[pos] and V[pos] into DRAM KV cache before loading any KV tiles
    if store_kv:
        if s_k is None or s_v is None:
            raise ValueError("s_k and s_v must be provided when store_kv=True")
        for kvh in range(n_kv):
            off = kvh * kv_stride + pos * hd * 2
            prog.append(
                Inst(
                    op=Op.DMA_STORE,
                    slot=2,
                    fmt=bf16_fmt,
                    sram_addr=s_k + kvh * hd * 2,
                    dram_addr=k_cache_dram + off,
                    size=hd * 2,
                )
            )
            prog.append(
                Inst(
                    op=Op.DMA_STORE,
                    slot=2,
                    fmt=bf16_fmt,
                    sram_addr=s_v + kvh * hd * 2,
                    dram_addr=v_cache_dram + off,
                    size=hd * 2,
                )
            )
        prog.append(wait_dma(1 << 2))

    # 2. Fast path (seq_len <= b_kv): single tile in Bank 1, exact single-pass softmax
    if seq_len <= b_kv:
        kv_b = seq_len * hd * 2
        for kvh in range(n_kv):
            prog.extend([
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.kc_ping, dram_addr=k_cache_dram + kvh * kv_stride, size=kv_b),
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.vc_ping, dram_addr=v_cache_dram + kvh * kv_stride, size=kv_b),
                wait_dma(1 << 2),
            ])
            for g in range(group):
                h = kvh * group + g
                qh = s_q + h * hd * 2
                oh = s_o + h * hd * 2
                prog.extend([
                    Inst(op=Op.MATMUL_BF16, dst=fa.scores, src0=qh, src1=fa.kc_ping, dim0=1, dim1=seq_len, dim2=hd),
                    wait_comp(),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.scores, src0=fa.scores, src1=s_scale, dim0=1, dim1=seq_len),
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=fa.scores, src0=fa.scores, dim0=1, dim1=seq_len),
                    wait_comp(),
                    Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=oh, src0=fa.scores, src1=fa.vc_ping, dim0=1, dim1=hd, dim2=seq_len),
                    wait_comp(),
                ])
        return

    # 3. Multi-tile online-softmax FlashAttention (FP32 accumulation via SSM_STEP + MM_OUT_FP32)
    # One-time Bank 0 setup: s_ssm_l[2..3]=1.0, s_rms_x=[2**-16, 0, 0, 0], s_l_fp32[0..group-1]=0.0
    prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_l + 4, src0=fa.ones, dim0=1, dim1=2))
    prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.rms_x, src0=fa.rms_x_tmpl, dim0=1, dim1=4))
    if 2 * group <= hd:
        prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.l_fp32, src0=fa.zeros, dim0=1, dim1=2 * group))
    else:
        for g in range(group):
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.l_fp32 + g * 4, src0=fa.zeros, dim0=1, dim1=2))
    prog.append(wait_comp())

    n_tiles = (seq_len + b_kv - 1) // b_kv
    kv_banks = ((2, fa.kc_ping, fa.vc_ping), (3, fa.kc_pong, fa.vc_pong))

    for kvh in range(n_kv):
        k_head_dram = k_cache_dram + kvh * kv_stride
        v_head_dram = v_cache_dram + kvh * kv_stride

        # Prefetch tile 0 into Bank 1 (slot 2)
        b0 = min(b_kv, seq_len)
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.kc_ping, dram_addr=k_head_dram, size=b0 * hd * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.vc_ping, dram_addr=v_head_dram, size=b0 * hd * 2))

        # Restore s_ssm_o rows 2 (b=1.0) & 3 (c=1.0) in Bank 0 (overlaps with Bank 1 DMA!)
        prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_o + 2 * hd * 2, src0=fa.ones, dim0=1, dim1=hd))
        prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_o + 3 * hd * 2, src0=fa.ones, dim0=1, dim1=hd))
        prog.append(wait_comp())

        for t in range(n_tiles):
            cur_slot, cur_kc, cur_vc = kv_banks[t & 1]
            t0 = t * b_kv
            b_t = min(b_kv, seq_len - t0)

            prog.append(wait_dma(1 << cur_slot))
            if t + 1 < n_tiles:
                nxt_slot, nxt_kc, nxt_vc = kv_banks[(t + 1) & 1]
                t1 = (t + 1) * b_kv
                b_nxt = min(b_kv, seq_len - t1)
                prog.append(
                    Inst(op=Op.DMA_LOAD, slot=nxt_slot, fmt=bf16_fmt, sram_addr=nxt_kc, dram_addr=k_head_dram + t1 * hd * 2, size=b_nxt * hd * 2)
                )
                prog.append(
                    Inst(op=Op.DMA_LOAD, slot=nxt_slot, fmt=bf16_fmt, sram_addr=nxt_vc, dram_addr=v_head_dram + t1 * hd * 2, size=b_nxt * hd * 2)
                )

            for g in range(group):
                h = kvh * group + g
                qh = s_q + h * hd * 2
                oh = s_o + h * hd * 2
                pm_g = fa.pair_m + g * 4
                lf_g = fa.l_fp32 + g * 4
                lb_g = fa.l_bf16 + g * 2
                of_g = fa.o_fp32 + g * hd * 4

                prog.extend([
                    Inst(op=Op.MATMUL_BF16, dst=fa.scores, src0=qh, src1=cur_kc, dim0=1, dim1=b_t, dim2=hd),
                    wait_comp(),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.scores, src0=fa.scores, src1=s_scale, dim0=1, dim1=b_t),
                ])
                if t == 0:
                    prog.extend([
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.MAX, dst=pm_g, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.mvec, src0=fa.ones, src1=pm_g, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.scores, src0=fa.scores, src1=fa.mvec, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.scores, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SUM, dst=fa.ssm_l, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_l + 2, src0=fa.zeros, dim0=1, dim1=1),
                        Inst(op=Op.SSM_STEP, dst=lb_g, src0=fa.ssm_l, src1=lf_g, dim0=1),
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B | MM_OUT_FP32, dst=of_g, src0=fa.scores, src1=cur_vc, dim0=1, dim1=hd, dim2=b_t),
                        wait_comp(),
                    ])
                else:
                    prog.extend([
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.MAX, dst=pm_g + 2, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.MAX, dst=fa.m_new, src0=pm_g, dim0=1, dim1=2),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.alpha, src0=pm_g, src1=fa.m_new, dim0=1, dim1=1),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.alpha, src0=fa.alpha, dim0=1, dim1=1),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=pm_g, src0=fa.m_new, dim0=1, dim1=1),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.mvec, src0=fa.ones, src1=fa.m_new, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.scores, src0=fa.scores, src1=fa.mvec, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.scores, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SUM, dst=fa.ssm_l, src0=fa.scores, dim0=1, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_l + 2, src0=fa.alpha, dim0=1, dim1=1),
                        Inst(op=Op.SSM_STEP, dst=lb_g, src0=fa.ssm_l, src1=lf_g, dim0=1),
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=fa.ssm_o, src0=fa.scores, src1=cur_vc, dim0=1, dim1=hd, dim2=b_t),
                        wait_comp(),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.ssm_o + hd * 2, src0=fa.ones, src1=fa.alpha, dim0=1, dim1=hd),
                        Inst(op=Op.SSM_STEP, dst=oh, src0=fa.ssm_o, src1=of_g, dim0=hd),
                        wait_comp(),
                    ])

        # Finalize: inv_l = 1.0 / l_acc via RMSNORM trick, then oh = bf16(inv_l * o_fp32) via SSM_STEP
        prog.extend([
            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_o + hd * 2, src0=fa.ones, dim0=1, dim1=hd),
            Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.ssm_o + 2 * hd * 2, src0=fa.zeros, dim0=1, dim1=hd),
        ])
        for g in range(group):
            h = kvh * group + g
            oh = s_o + h * hd * 2
            lb_g = fa.l_bf16 + g * 2
            of_g = fa.o_fp32 + g * hd * 4
            prog.extend([
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.rms_x + 2, src0=lb_g, dim0=1, dim1=1),
                Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=fa.inv_l, src0=fa.rms_x, src1=fa.rms_w, dim0=1, dim1=4, dim2=8),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.ssm_o + 3 * hd * 2, src0=fa.ones, src1=fa.inv_l, dim0=1, dim1=hd),
                Inst(op=Op.SSM_STEP, dst=oh, src0=fa.ssm_o, src1=of_g, dim0=hd),
            ])
        prog.append(wait_comp())
        prog.append(wait_dma((1 << 2) | (1 << 3)))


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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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


class _ModelCompilerMixin:
    """Shared DRAM arena and SwiGLU MLP emitters for compiled model runners."""

    backend: VeltaBackend
    _dram_ptr: int
    d: int
    inter: int
    n_tile: int
    eps_pow: int

    def _alloc_dram(self, nbytes: int) -> int:
        addr = self._dram_ptr
        self._dram_ptr = _align(addr + nbytes, 64)
        return addr

    def _write_bf16(self, arr: np.ndarray) -> int:
        addr = self._alloc_dram(arr.size * 2)
        self.backend.write_bf16(addr, arr)
        return addr

    def _write_quant(self, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        addr = self._alloc_dram(len(raw))
        self.backend.write_dram(addr, raw)
        return addr

    def _emit_swiglu_mlp(
        self,
        sched: DoubleBufferScheduler,
        *,
        s_x: int,
        s_norm: int,
        s_gate: int,
        s_up: int,
        s_o: int,
        gate_dram: int,
        up_dram: int,
        down_chunks_dram: list[int],
        down_chunk_k: int,
        gate_fmt: str,
        up_fmt: str,
        down_fmt: str,
        s_tmp: int = 0,
        norm2_dram: int | None = None,
        s_norm_w: int = 0,
        next_prefetch: tuple[int, int, int, str, int] | None = None,
    ) -> None:
        d, inter = self.d, self.inter
        if norm2_dram is not None:
            sched.prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_norm_w, dram_addr=norm2_dram, size=d * 2))
            sched.prog.append(wait_dma(1 << 2))
            sched.prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_norm, src0=s_x, src1=s_norm_w, dim0=1, dim1=d, dim2=self.eps_pow))
            sched.prefetch_first_tile(gate_dram, inter, d, gate_fmt, self.n_tile)
            sched.prog.append(wait_comp())

        sched.emit_linear_decode(
            dst_sram=s_gate, src_sram=s_norm, w_dram=gate_dram, m=1, n=inter, k=d,
            fmt=gate_fmt, n_tile=self.n_tile,
            next_prefetch=(up_dram, inter, d, up_fmt, self.n_tile),
        )
        sched.emit_linear_decode(
            dst_sram=s_up, src_sram=s_norm, w_dram=up_dram, m=1, n=inter, k=d,
            fmt=up_fmt, n_tile=self.n_tile,
            next_prefetch=(down_chunks_dram[0], d, down_chunk_k, down_fmt, self.n_tile),
        )
        sched.prog.append(wait_comp())
        if inter <= 4095:
            sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_gate, src0=s_gate, dim0=1, dim1=inter))
            sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_gate, src0=s_gate, src1=s_up, dim0=1, dim1=inter))
        elif inter % 2048 == 0 and inter // 2048 <= 4095:
            vr = inter // 2048
            sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_gate, src0=s_gate, dim0=vr, dim1=2048))
            sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_gate, src0=s_gate, src1=s_up, dim0=vr, dim1=2048))
        else:
            for off in range(0, inter, 2048):
                n = min(2048, inter - off)
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_gate + off * 2, src0=s_gate + off * 2, dim0=1, dim1=n))
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_gate + off * 2, src0=s_gate + off * 2, src1=s_up + off * 2, dim0=1, dim1=n))
        sched.prog.append(wait_comp())

        for kc, d_dram in enumerate(down_chunks_dram):
            nxt = (down_chunks_dram[kc + 1], d, down_chunk_k, down_fmt, self.n_tile) if kc + 1 < len(down_chunks_dram) else next_prefetch
            dst = s_o if kc == 0 else s_tmp
            sched.emit_linear_decode(
                dst_sram=dst, src_sram=s_gate + kc * down_chunk_k * 2, w_dram=d_dram, m=1, n=d, k=down_chunk_k,
                fmt=down_fmt, n_tile=self.n_tile, next_prefetch=nxt,
            )
            sched.prog.append(wait_comp())
            if kc > 0:
                sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_o, src0=s_o, src1=s_tmp, dim0=1, dim1=d))
                sched.prog.append(wait_comp())

        sched.prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_x, src0=s_x, src1=s_o, dim0=1, dim1=d))
        sched.prog.append(wait_comp())


class CompiledTransformer(_ModelCompilerMixin):
    """Full multi-layer Transformer compiled to Velta's 16-opcode ISA on TileSim."""

    def __init__(
        self,
        store: SafetensorsStore | GGUFStore,
        *,
        cfg: TileConfig = EDGE_LPDDR5X_CFG,
        backend: VeltaBackend | None = None,
        linear_fmt: str = "mx4",
        head_fmt: str = "mx8",
        max_ctx: int = 128,
        n_layers: int | None = None,
        n_tile: int = 256,
    ):
        is_gguf = isinstance(store, GGUFStore)

        if is_gguf:
            md = store.metadata
            arch = str(md.get("general.architecture", "llama"))
            self.mc = {
                "hidden_size": int(md[f"{arch}.embedding_length"]),
                "num_hidden_layers": int(md[f"{arch}.block_count"]),
                "num_attention_heads": int(md[f"{arch}.attention.head_count"]),
                "num_key_value_heads": int(md.get(f"{arch}.attention.head_count_kv", md[f"{arch}.attention.head_count"])),
                "intermediate_size": int(md[f"{arch}.feed_forward_length"]),
                "rms_norm_eps": float(md.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)),
                "rope_theta": float(md.get(f"{arch}.rope.freq_base", 10000.0)),
            }
            emb = store.load("token_embd.weight")
            self.mc["vocab_size"] = int(emb.shape[0])
            lm_w = store.load("output.weight") if "output.weight" in store.keys() else emb
            final_norm = store.load("output_norm.weight")
        else:
            self.mc = store.config
            emb = store.load("model.embed_tokens.weight")
            lm_w = store.load("lm_head.weight") if "lm_head.weight" in store else emb
            final_norm = store.load("model.norm.weight")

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
        self._dram_ptr = 0

        if backend is None:
            safe_small_fmt = "bf16" if linear_fmt == "bf16" else ("mx8" if linear_fmt in ("mx4", "int4", "mx8") else linear_fmt)
            est_layer_w = (
                self.d * _row_bytes(self.d, safe_small_fmt)
                + 2 * self.kv_dim * _row_bytes(self.d, safe_small_fmt)
                + self.d * _row_bytes(self.d, linear_fmt)
                + 2 * self.inter * _row_bytes(self.d, linear_fmt)
                + self.d * _row_bytes(self.inter, linear_fmt)
                + 2 * self.d * 2
            )
            est_head = self.vocab * _row_bytes(self.d, head_fmt)
            est_kv = self.n_layers * 2 * self.n_kv * max_ctx * self.hd * 2
            est_rope = max_ctx * _align(self.hd * 2, 64)
            est_total = self.n_layers * est_layer_w + est_head + est_kv + est_rope + self.vocab * 2 + (64 << 20)
            dram_mb = max(256, (est_total + (1 << 20) - 1) >> 20)
            self.backend: VeltaBackend = SimBackend(dram_mb=dram_mb, cfg=cfg)
        else:
            self.backend = backend
        self.cfg = self.backend.cfg
        self.sim = self.backend.sim if isinstance(self.backend, SimBackend) else None

        self.embed_table = bf16_round(emb)
        self.head_fmt = head_fmt
        self.lm_head_q = quantize(lm_w, head_fmt)
        self.lm_head_dram = self._write_quant(self.lm_head_q)
        self.final_norm_dram = self._write_bf16(final_norm)

        # Precompute RoPE [max_ctx, 2, hd//2] in DRAM
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))
        self.rope_dram: list[int] = []
        for pos in range(max_ctx):
            ang = pos * inv_freq
            cs = np.stack([np.cos(ang), np.sin(ang)], axis=0)
            self.rope_dram.append(self._write_bf16(cs))

        self.scale_dram = self._write_bf16(np.array([1.0 / math.sqrt(self.hd)], dtype=np.float32))
        self.fa_b_kv = flash_attn_tile_size(self.cfg, self.hd)
        fa_consts_arr, fa_consts_meta = build_flash_attn_consts(self.fa_b_kv, self.hd)
        self.fa_consts_dram = self._write_bf16(fa_consts_arr)
        self.fa_consts_bytes = int(fa_consts_meta["nbytes"])
        self.x_dram = self._alloc_dram(self.d * 2)
        self.logits_dram = self._alloc_dram(self.vocab * 2)

        # Pack all layers into DRAM
        self.layers: list[CompiledLayerAddr] = []
        self.quant_weights: list[dict[str, QuantTensor | np.ndarray]] = []
        for li in range(self.n_layers):
            wdict: dict[str, QuantTensor | np.ndarray] = {}
            if is_gguf:
                pfx = f"blk.{li}"
                n1 = store.load(f"{pfx}.attn_norm.weight")
                n2 = store.load(f"{pfx}.ffn_norm.weight")
                proj_names = [
                    ("q_proj", "attn_q.weight"), ("k_proj", "attn_k.weight"),
                    ("v_proj", "attn_v.weight"), ("o_proj", "attn_output.weight"),
                    ("gate_proj", "ffn_gate.weight"), ("up_proj", "ffn_up.weight"),
                    ("down_proj", "ffn_down.weight"),
                ]
            else:
                pfx = f"model.layers.{li}"
                n1 = store.load(f"{pfx}.input_layernorm.weight")
                n2 = store.load(f"{pfx}.post_attention_layernorm.weight")
                proj_names = [
                    ("q_proj", "self_attn.q_proj.weight"), ("k_proj", "self_attn.k_proj.weight"),
                    ("v_proj", "self_attn.v_proj.weight"), ("o_proj", "self_attn.o_proj.weight"),
                    ("gate_proj", "mlp.gate_proj.weight"), ("up_proj", "mlp.up_proj.weight"),
                    ("down_proj", "mlp.down_proj.weight"),
                ]
            wdict["norm1"] = n1
            wdict["norm2"] = n2

            fmts: dict[str, str] = {}
            addrs: dict[str, int] = {}
            for short, sub in proj_names:
                w = store.load(f"{pfx}.{sub}")
                fmt = default_weight_fmt(short, w.shape, linear_fmt=linear_fmt)
                q = quantize(w, fmt)
                fmts[short] = fmt
                wdict[short] = q
                addrs[short] = self._write_quant(q)

            # DRAM KV cache: K[n_kv, max_ctx, hd], V[n_kv, max_ctx, hd] (BF16)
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

    def compile_decode_step(self, pos: int, *, verify_banks: bool = True) -> bytes:
        """Compile a complete deterministic multi-layer decode step at sequence index `pos`."""
        if not (0 <= pos < self.max_ctx):
            raise ValueError(f"pos={pos} out of range [0, {self.max_ctx})")
        sram = SRAMPlan.for_cfg(self.cfg)
        bank = self.cfg.sram_bank_bytes
        d, kv_dim, hd, n_h, n_kv, inter = self.d, self.kv_dim, self.hd, self.n_h, self.n_kv, self.inter
        group = n_h // n_kv

        # Bank 0: activations + FlashAttention scratch/consts (strictly <= bank)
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
        fa = alloc_flash_attn_sram(sram, self.cfg, hd=hd, group=group, b_kv=self.fa_b_kv)
        # Banks 1..3 reused for final lm_head logits AFTER all transformer layers complete
        s_logits = bank
        max_logits_n = (sram.act_limit - bank) // 2
        if self.vocab <= max_logits_n:
            logits_chunk_n = self.vocab
        else:
            logits_chunk_n = (max_logits_n // self.n_tile) * self.n_tile if max_logits_n >= self.n_tile else max_logits_n
            if logits_chunk_n < 1:
                raise MemoryError(f"SRAM Banks 1..3 ({sram.act_limit - bank}B) too small for logits")

        sched = DoubleBufferScheduler(sram)
        prog = sched.prog

        # Load input embedding, RoPE[pos], attention scale, and FlashAttention constants once per step
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_x, dram_addr=self.x_dram, size=d * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_rope, dram_addr=self.rope_dram[pos], size=hd * 2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_scale, dram_addr=self.scale_dram, size=2))
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=fa.consts, dram_addr=self.fa_consts_dram, size=self.fa_consts_bytes))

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

            # Bank-separated ping-pong tiled FlashAttention (Banks 1 & 2, slots 2 & 3)
            emit_tiled_flash_attention(
                prog,
                fa=fa,
                s_q=s_q,
                s_k=s_k,
                s_v=s_v,
                s_o=s_attn,
                s_scale=s_scale,
                k_cache_dram=ly.k_cache_dram,
                v_cache_dram=ly.v_cache_dram,
                n_h=n_h,
                n_kv=n_kv,
                hd=hd,
                pos=pos,
                max_ctx=self.max_ctx,
            )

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
            if li + 1 < self.n_layers:
                nxt = self.layers[li + 1]
                nxt_pre = (nxt.q_dram, d, d, nxt.fmts["q_proj"], self.n_tile)
            else:
                nxt_pre = (self.lm_head_dram, min(logits_chunk_n, self.vocab), d, self.head_fmt, self.n_tile)

            self._emit_swiglu_mlp(
                sched,
                s_x=s_x, s_norm=s_h, s_gate=s_gate, s_up=s_up, s_o=s_o,
                gate_dram=ly.gate_dram, up_dram=ly.up_dram,
                down_chunks_dram=[ly.down_dram], down_chunk_k=inter,
                gate_fmt=ly.fmts["gate_proj"], up_fmt=ly.fmts["up_proj"], down_fmt=ly.fmts["down_proj"],
                next_prefetch=nxt_pre,
            )

        # Final RMSNorm + MX8 lm_head -> DMA_STORE logits -> HALT
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_n1, dram_addr=self.final_norm_dram, size=d * 2))
        prog.append(wait_dma(1 << 2))
        prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=s_h, src0=s_x, src1=s_n1, dim0=1, dim1=d, dim2=self.eps_pow))
        prog.append(wait_comp())
        head_row_b = _row_bytes(d, self.head_fmt)
        for v0 in range(0, self.vocab, logits_chunk_n):
            vn = min(logits_chunk_n, self.vocab - v0)
            nxt_l = (
                (self.lm_head_dram + (v0 + logits_chunk_n) * head_row_b, min(logits_chunk_n, self.vocab - v0 - logits_chunk_n), d, self.head_fmt, self.n_tile)
                if v0 + logits_chunk_n < self.vocab
                else None
            )
            sched.emit_linear_decode(
                dst_sram=s_logits, src_sram=s_h, w_dram=self.lm_head_dram + v0 * head_row_b,
                m=1, n=vn, k=d, fmt=self.head_fmt, n_tile=self.n_tile, next_prefetch=nxt_l,
            )
            prog.append(wait_comp())
            prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_logits, dram_addr=self.logits_dram + v0 * 2, size=vn * 2))
            prog.append(wait_dma(1 << 2))
        prog.append(Inst(op=Op.HALT))
        prog_bytes = encode_program(prog)
        if verify_banks:
            from velta.compiler import verify_program_zero_bank_conflicts
            verify_program_zero_bank_conflicts(prog_bytes, self.cfg).raise_if_failed()
        return prog_bytes

    def run_token_exec(self, token_id: int, pos: int) -> tuple[np.ndarray, ExecResult]:
        """Run one full decode step through the active VeltaBackend (sim / verilator-axi4 / fpga)."""
        self.backend.write_bf16(self.x_dram, self.embed_table[token_id : token_id + 1])
        prog = self.compile_decode_step(pos)
        res = self.backend.execute(prog, self.dram_used_bytes)
        logits = self.backend.read_bf16(self.logits_dram, (self.vocab,))
        return logits, res

    def run_token(self, token_id: int, pos: int) -> tuple[np.ndarray, SimStats]:
        """Run one full autoregressive decode step on SimBackend and return (logits, SimStats)."""
        logits, _ = self.run_token_exec(token_id, pos)
        assert isinstance(self.backend, SimBackend) and self.backend.last_sim_stats is not None
        return logits, self.backend.last_sim_stats


# ---------------------------------------------------------------------------
# High-Level Multi-Modal Block Compilers (lowered via 3-pass IRGraph compiler)
# ---------------------------------------------------------------------------

def _stack_quant_rows(qs: list[QuantTensor]) -> QuantTensor:
    q0 = qs[0]
    shape = (sum(q.shape[0] for q in qs), *q0.shape[1:])
    data = np.concatenate([q.data for q in qs], axis=0)
    scales = None if q0.scales is None else np.concatenate([q.scales for q in qs], axis=0)
    return QuantTensor(fmt=q0.fmt, shape=shape, data=data, scales=scales, group_size=q0.group_size)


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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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
    pool_k: int = 2,
    fmt: str = "mx8",
) -> tuple[bytes, int, int, tuple[int, int, int]]:
    """Compile a YOLO/CNN Conv2D + ReLU + MaxPool block using DMA_LOAD_2D im2col + MATMUL_MX8.

    x_nhwc: [H, W, C_in] BF16, w_conv: [C_out, K_h, K_w, C_in] (padded K_col % 32 == 0).
    Returns (encoded_program, out_dram_addr, dram_bytes_used, (oh, ow, c_out)).
    """
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

    del pool_k  # retained for signature compatibility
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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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
    from velta.compiler import compile_graph
    from velta.ir import IRGraph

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
