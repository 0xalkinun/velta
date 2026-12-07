"""Low-level SRAM partitioning, double-buffered DMA, and FlashAttention schedulers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import numpy as np

from velta.isa import (
    FMT_TO_CODE,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SUBFMT_ALT,
    MM_TRANSPOSE_B,
    Op,
    ReduceOp,
    VEC_DST_FP32,
    VEC_SRC0_FP32,
    VecOp,
    wait_comp,
    wait_dma,
)
from velta.quant import BLOCK_NBYTES, GROUP_SIZE
from velta.sim import TileConfig


def _align(x: int, a: int = 64) -> int:
    return (x + a - 1) & ~(a - 1)


def _row_bytes(k: int, fmt: str) -> int:
    if fmt == "bf16":
        if k < 0:
            raise ValueError(f"k must be non-negative (got K={k})")
        return k * 2
    if k < 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"Quantized format {fmt!r} requires non-negative K divisible by {GROUP_SIZE} (got K={k})")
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
        # Pending prefetched tile: (slot, sram_addr, dram_addr, tn, k, fmt) or None
        self._prefetched: tuple[int, int, int, int, int, str] | None = None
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
        slot, buf = self._issue_load(dram_addr, nb, fmt)
        self._prefetched = (slot, buf, dram_addr, nt, k, fmt)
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
        if not (1 <= m <= 65535):
            raise ValueError(f"emit_linear_decode requires 1 <= m <= 65535 (got m={m})")
        if not (1 <= k <= 4095):
            raise ValueError(f"emit_linear_decode requires 1 <= k <= 4095 (got k={k})")
        op, base_flags = _matmul_op_and_flags(fmt)
        rbytes = _row_bytes(k, fmt)
        nt = self._clamp_n_tile(n, k, fmt, n_tile)
        tiles = [(n0, min(nt, n - n0)) for n0 in range(0, n, nt)]

        n0_first, tn_first = tiles[0]
        if self._prefetched is not None:
            cur_slot, cur_buf, pf_dram, pf_tn, pf_k, pf_fmt = self._prefetched
            self._prefetched = None
            exp_pf = (w_dram + n0_first * rbytes, tn_first, k, fmt)
            if (pf_dram, pf_tn, pf_k, pf_fmt) != exp_pf:
                raise ValueError(
                    f"Prefetched tile mismatch: got (dram=0x{pf_dram:x}, tn={pf_tn}, k={pf_k}, fmt={pf_fmt!r}), "
                    f"expected (dram=0x{exp_pf[0]:x}, tn={exp_pf[1]}, k={exp_pf[2]}, fmt={exp_pf[3]!r})"
                )
        else:
            cur_slot, cur_buf = self._issue_load(w_dram + n0_first * rbytes, tn_first * rbytes, fmt)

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
                pslot, pbuf = self._issue_load(nd, t0 * _row_bytes(nk, nf), nf)
                self._prefetched = (pslot, pbuf, nd, t0, nk, nf)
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
    """Pick KV tile length B_kv so one (K_t, V_t) tile fits inside a single SRAM bank minus 64B guard tail."""
    if hd <= 0:
        raise ValueError(f"head_dim must be positive (got {hd})")
    eff_bank = cfg.sram_bank_bytes - 64
    b_kv = min(64, max(1, eff_bank // (4 * hd)))
    while b_kv > 1 and 2 * b_kv * hd * 2 > eff_bank:
        b_kv = max(1, b_kv // 2)
    if 2 * b_kv * hd * 2 > eff_bank:
        raise MemoryError(
            f"Single FlashAttention KV tile (B_kv={b_kv}, hd={hd}, {2 * b_kv * hd * 2}B) exceeds SRAM bank guard {eff_bank}B"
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
    if sram._cursor > bank - 64:
        raise MemoryError(f"FlashAttention Bank 0 overflow: {sram._cursor} > {bank - 64}")

    tile_bytes = b_kv_eff * hd * 2
    kc_ping = bank
    vc_ping_aligned = _align(kc_ping + tile_bytes, 64)
    vc_ping = vc_ping_aligned if vc_ping_aligned + tile_bytes <= 2 * bank - 64 else (kc_ping + tile_bytes)
    kc_pong = 2 * bank
    vc_pong_aligned = _align(kc_pong + tile_bytes, 64)
    vc_pong = vc_pong_aligned if vc_pong_aligned + tile_bytes <= 3 * bank - 64 else (kc_pong + tile_bytes)
    if vc_ping + tile_bytes > 2 * bank - 64 or vc_pong + tile_bytes > 3 * bank - 64:
        raise MemoryError(f"FlashAttention KV tile ({tile_bytes}B x 2) overflows single SRAM bank guard ({bank - 64}B)")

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


@dataclass(frozen=True)
class FlashAttnPrefillSRAM:
    """Bank-separated SRAM layout for batched B_q x B_kv tiled prefill FlashAttention."""

    b_q: int
    b_kv: int
    hd: int
    consts: int
    ones: int
    zeros: int
    neginf: int
    rms_x_tmpl: int
    rms_w: int
    q_tile: int
    o_acc: int
    o_bf16: int
    scores: int
    mmat: int
    m_cur: int
    m_tile: int
    m_new: int
    alpha: int
    tmp: int
    l_tile: int
    l_fp32: int
    l_bf16: int
    rms_x: int
    inv_l: int
    kc_ping: int
    vc_ping: int
    kc_pong: int
    vc_pong: int


def flash_attn_prefill_tile_sizes(
    cfg: TileConfig, hd: int, max_sq: int, *, cursor: int = 0, b_kv: int | None = None,
) -> tuple[int, int]:
    """Pick (B_q, B_kv) so KV ping/pong fit strictly inside Banks 1..2 and scratch fits in Bank 0."""
    if hd <= 0 or max_sq <= 0:
        raise ValueError(f"hd and max_sq must be positive (got hd={hd}, max_sq={max_sq})")
    bank = cfg.sram_bank_bytes
    if b_kv is not None:
        if b_kv <= 0:
            raise ValueError(f"b_kv must be positive (got b_kv={b_kv})")
        if 2 * (b_kv * hd * 2) > bank - 64:
            raise MemoryError(
                f"Prefill FlashAttention KV tile (B_kv={b_kv}, hd={hd}) exceeds SRAM bank guard {bank - 64}B"
            )
    else:
        b_kv = min(64, max(16, (bank - 64) // (4 * hd)))
        while b_kv > 1 and (_align(b_kv * hd * 2, 64) + b_kv * hd * 2) > bank - 64:
            b_kv = max(1, b_kv // 2)
        if (_align(b_kv * hd * 2, 64) + b_kv * hd * 2) > bank - 64:
            raise MemoryError(
                f"Single prefill FlashAttention KV tile (B_kv={b_kv}, hd={hd}) exceeds SRAM bank guard {bank - 64}B"
            )
    b_q = min(max_sq, 32 if hd <= 128 else 16)
    while b_q >= 1:
        _, meta = build_flash_attn_prefill_consts(b_q, b_kv, hd)
        need = _align(cursor, 64)
        for sz in (
            meta["nbytes"],
            b_q * hd * 2,
            b_q * hd * 4,
            b_q * hd * 2,
            b_q * b_kv * 2,
            b_q * b_kv * 2,
            b_q * 2,
            b_q * 2,
            b_q * 2,
            b_q * 2,
            b_q * 2,
            b_q * 2,
            b_q * 4,
            b_q * 2,
            b_q * 4 * 2,
            b_q * 4 * 2,
        ):
            need = _align(need, 64) + sz
        if _align(need, 64) <= bank - 64:
            return b_q, b_kv
        if b_q == 1:
            break
        b_q = max(1, b_q // 2)
    raise MemoryError(f"Prefill FlashAttention Bank 0 scratch overflows {bank - 64}B for hd={hd}")


def build_flash_attn_prefill_consts(b_q: int, b_kv: int, hd: int) -> tuple[np.ndarray, dict[str, int]]:
    """Build packed BF16 constant table for batched B_q x B_kv prefill FlashAttention."""
    if b_q <= 0 or b_kv <= 0 or hd <= 0:
        raise ValueError(f"b_q, b_kv, hd must be positive (got b_q={b_q}, b_kv={b_kv}, hd={hd})")
    n_ones = max(b_kv, hd, b_q)
    n_zeros = max(hd, b_q, 2)
    ones = np.ones((n_ones,), dtype=np.float32)
    zeros = np.zeros((n_zeros,), dtype=np.float32)
    neginf = np.full((b_kv,), -1e30, dtype=np.float32)
    rms_row = np.array([2.0**-16, 0.0, 0.0, 0.0], dtype=np.float32)
    rms_x_tmpl = np.tile(rms_row, b_q)
    rms_w = np.array([32768.0, 0.0, 0.0, 0.0], dtype=np.float32)
    packed = np.concatenate([ones, zeros, neginf, rms_x_tmpl, rms_w])
    off_z = n_ones * 2
    off_ni = off_z + n_zeros * 2
    off_rx = off_ni + b_kv * 2
    off_rw = off_rx + b_q * 4 * 2
    offsets = {
        "ones": 0,
        "zeros": off_z,
        "neginf": off_ni,
        "rms_x_tmpl": off_rx,
        "rms_w": off_rw,
        "nbytes": int(packed.size * 2),
    }
    return packed, offsets


def alloc_flash_attn_prefill_sram(
    sram: SRAMPlan,
    cfg: TileConfig,
    *,
    hd: int,
    max_sq: int,
    b_q: int | None = None,
    b_kv: int | None = None,
) -> FlashAttnPrefillSRAM:
    """Allocate Bank 0 prefill FlashAttention scratch/consts and Bank 1/2 KV ping-pong tiles."""
    bank = cfg.sram_bank_bytes
    if b_q is None or b_kv is None:
        auto_bq, auto_bkv = flash_attn_prefill_tile_sizes(cfg, hd, max_sq, cursor=sram._cursor, b_kv=b_kv)
        b_q_eff = auto_bq if b_q is None else b_q
        b_kv_eff = auto_bkv if b_kv is None else b_kv
    else:
        b_q_eff, b_kv_eff = b_q, b_kv
    _, meta = build_flash_attn_prefill_consts(b_q_eff, b_kv_eff, hd)

    s_consts = sram.alloc(meta["nbytes"])
    s_q_tile = sram.alloc(b_q_eff * hd * 2)
    s_o_acc = sram.alloc(b_q_eff * hd * 4)
    s_o_bf16 = sram.alloc(b_q_eff * hd * 2)
    s_scores = sram.alloc(b_q_eff * b_kv_eff * 2)
    s_mmat = sram.alloc(b_q_eff * b_kv_eff * 2)
    s_m_cur = sram.alloc(b_q_eff * 2)
    s_m_tile = sram.alloc(b_q_eff * 2)
    s_m_new = sram.alloc(b_q_eff * 2)
    s_alpha = sram.alloc(b_q_eff * 2)
    s_tmp = sram.alloc(b_q_eff * 2)
    s_l_tile = sram.alloc(b_q_eff * 2)
    s_l_fp32 = sram.alloc(b_q_eff * 4)
    s_l_bf16 = sram.alloc(b_q_eff * 2)
    s_rms_x = sram.alloc(b_q_eff * 4 * 2)
    s_inv_l = sram.alloc(b_q_eff * 4 * 2)
    if _align(sram._cursor, 64) > bank - 64:
        raise MemoryError(f"Prefill FlashAttention Bank 0 overflow: {sram._cursor} > {bank - 64}")

    tile_bytes = b_kv_eff * hd * 2
    kc_ping = bank
    vc_ping_al = _align(kc_ping + tile_bytes, 64)
    vc_ping = vc_ping_al if vc_ping_al + tile_bytes <= 2 * bank - 64 else (kc_ping + tile_bytes)
    kc_pong = 2 * bank
    vc_pong_al = _align(kc_pong + tile_bytes, 64)
    vc_pong = vc_pong_al if vc_pong_al + tile_bytes <= 3 * bank - 64 else (kc_pong + tile_bytes)
    if vc_ping + tile_bytes > 2 * bank - 64 or vc_pong + tile_bytes > 3 * bank - 64:
        raise MemoryError(f"Prefill FlashAttention KV tile ({tile_bytes}B x 2) overflows bank guard ({bank - 64}B)")

    return FlashAttnPrefillSRAM(
        b_q=b_q_eff,
        b_kv=b_kv_eff,
        hd=hd,
        consts=s_consts,
        ones=s_consts + meta["ones"],
        zeros=s_consts + meta["zeros"],
        neginf=s_consts + meta["neginf"],
        rms_x_tmpl=s_consts + meta["rms_x_tmpl"],
        rms_w=s_consts + meta["rms_w"],
        q_tile=s_q_tile,
        o_acc=s_o_acc,
        o_bf16=s_o_bf16,
        scores=s_scores,
        mmat=s_mmat,
        m_cur=s_m_cur,
        m_tile=s_m_tile,
        m_new=s_m_new,
        alpha=s_alpha,
        tmp=s_tmp,
        l_tile=s_l_tile,
        l_fp32=s_l_fp32,
        l_bf16=s_l_bf16,
        rms_x=s_rms_x,
        inv_l=s_inv_l,
        kc_ping=kc_ping,
        vc_ping=vc_ping,
        kc_pong=kc_pong,
        vc_pong=vc_pong,
    )


def emit_tiled_flash_attention_prefill(
    prog: list[Inst],
    *,
    fa: FlashAttnPrefillSRAM,
    q_dram: int,
    k_dram: int,
    v_dram: int,
    o_dram: int | None,
    s_o: int | None,
    s_scale: int,
    n_h: int,
    n_kv: int,
    sq: int,
    sk: int,
    hd: int,
    causal: bool = True,
) -> None:
    """Emit bank-separated B_q x B_kv online-softmax tiled prefill FlashAttention.

    Zero O(S^2) SRAM score/mask materialization; Q/K/V/O stream from/to DRAM while
    Bank 0 holds O(B_q * (hd + B_kv)) scratch and Banks 1..2 ping-pong K/V tiles.
    """
    if n_kv <= 0 or n_h <= 0 or n_h % n_kv != 0 or sq <= 0 or sk <= 0 or hd <= 0:
        raise ValueError(f"Invalid prefill FlashAttention dims: n_h={n_h}, n_kv={n_kv}, sq={sq}, sk={sk}, hd={hd}")
    if (o_dram is None) == (s_o is None):
        raise ValueError("Exactly one of o_dram or s_o must be provided")
    if hd > fa.hd:
        raise ValueError(f"Prefill FlashAttention hd={hd} exceeds allocated fa.hd={fa.hd}")

    group = n_h // n_kv
    b_q, b_kv = fa.b_q, fa.b_kv
    bf16_fmt = int(FMT_TO_CODE["bf16"])
    kv_banks = ((2, fa.kc_ping, fa.vc_ping), (3, fa.kc_pong, fa.vc_pong))

    for h in range(n_h):
        kvh = h // group
        q_head_dram = q_dram + h * sq * hd * 2
        k_head_dram = k_dram + kvh * sk * hd * 2
        v_head_dram = v_dram + kvh * sk * hd * 2
        o_head_dram = (o_dram + h * sq * hd * 2) if o_dram is not None else None
        o_head_sram = (s_o + h * sq * hd * 2) if s_o is not None else None

        for q0 in range(0, sq, b_q):
            q_t = min(b_q, sq - q0)
            kv_end = min(sk, q0 + q_t) if causal else sk
            n_tiles = (kv_end + b_kv - 1) // b_kv
            b0 = min(b_kv, kv_end)

            # Load Q_tile into Bank 0 and prefetch KV tile 0 into Bank 1 on slot 2
            prog.extend([
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.q_tile, dram_addr=q_head_dram + q0 * hd * 2, size=q_t * hd * 2),
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.kc_ping, dram_addr=k_head_dram, size=b0 * hd * 2),
                Inst(op=Op.DMA_LOAD, slot=2, fmt=bf16_fmt, sram_addr=fa.vc_ping, dram_addr=v_head_dram, size=b0 * hd * 2),
                wait_dma(1 << 2),
            ])
            o_dst = fa.o_bf16 if o_head_dram is not None else (o_head_sram + q0 * hd * 2)

            if n_tiles == 1:
                b_t = b0
                prog.extend([
                    Inst(op=Op.MATMUL_BF16, dst=fa.scores, src0=fa.q_tile, src1=fa.kc_ping, dim0=q_t, dim1=b_t, dim2=hd),
                    wait_comp(),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.scores, src0=fa.scores, src1=s_scale, dim0=q_t, dim1=b_t),
                ])
                if causal:
                    for r in range(q_t):
                        valid = max(0, min(b_t, q0 + r + 1))
                        if valid < b_t:
                            off = (r * b_t + valid) * 2
                            prog.append(
                                Inst(
                                    op=Op.VEC_ELEMWISE, subop=VecOp.COPY,
                                    dst=fa.scores + off, src0=fa.neginf,
                                    dim0=1, dim1=b_t - valid,
                                )
                            )
                prog.extend([
                    Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SOFTMAX, dst=fa.scores, src0=fa.scores, dim0=q_t, dim1=b_t),
                    wait_comp(),
                    Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B, dst=o_dst, src0=fa.scores, src1=fa.vc_ping, dim0=q_t, dim1=hd, dim2=b_t),
                    wait_comp(),
                ])
                if o_head_dram is not None:
                    prog.extend([
                        Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=fa.o_bf16, dram_addr=o_head_dram + q0 * hd * 2, size=q_t * hd * 2),
                        wait_dma(1 << 2),
                    ])
                continue

            for ti in range(n_tiles):
                cur_slot, cur_kc, cur_vc = kv_banks[ti & 1]
                t0 = ti * b_kv
                b_t = min(b_kv, kv_end - t0)
                if ti > 0:
                    prog.append(wait_dma(1 << cur_slot))
                if ti + 1 < n_tiles:
                    nxt_slot, nxt_kc, nxt_vc = kv_banks[(ti + 1) & 1]
                    t1 = (ti + 1) * b_kv
                    b_nxt = min(b_kv, kv_end - t1)
                    prog.append(
                        Inst(op=Op.DMA_LOAD, slot=nxt_slot, fmt=bf16_fmt, sram_addr=nxt_kc, dram_addr=k_head_dram + t1 * hd * 2, size=b_nxt * hd * 2)
                    )
                    prog.append(
                        Inst(op=Op.DMA_LOAD, slot=nxt_slot, fmt=bf16_fmt, sram_addr=nxt_vc, dram_addr=v_head_dram + t1 * hd * 2, size=b_nxt * hd * 2)
                    )

                prog.extend([
                    Inst(op=Op.MATMUL_BF16, dst=fa.scores, src0=fa.q_tile, src1=cur_kc, dim0=q_t, dim1=b_t, dim2=hd),
                    wait_comp(),
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, dst=fa.scores, src0=fa.scores, src1=s_scale, dim0=q_t, dim1=b_t),
                ])
                if causal and t0 + b_t > q0:
                    for r in range(q_t):
                        valid = max(0, min(b_t, (q0 + r + 1) - t0))
                        if valid < b_t:
                            off = (r * b_t + valid) * 2
                            prog.append(
                                Inst(
                                    op=Op.VEC_ELEMWISE, subop=VecOp.COPY,
                                    dst=fa.scores + off, src0=fa.neginf,
                                    dim0=1, dim1=b_t - valid,
                                )
                            )

                if ti == 0:
                    prog.extend([
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.MAX, dst=fa.m_cur, src0=fa.scores, dim0=q_t, dim1=b_t),
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, dst=fa.mmat, src0=fa.m_cur, src1=fa.ones, dim0=q_t, dim1=b_t, dim2=1),
                        wait_comp(),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.scores, src0=fa.scores, src1=fa.mmat, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.scores, src0=fa.scores, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SUM, dst=fa.l_tile, src0=fa.scores, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, flags=VEC_DST_FP32, dst=fa.l_fp32, src0=fa.l_tile, dim0=1, dim1=q_t),
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B | MM_OUT_FP32, dst=fa.o_acc, src0=fa.scores, src1=cur_vc, dim0=q_t, dim1=hd, dim2=b_t),
                        wait_comp(),
                    ])
                else:
                    prog.extend([
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.MAX, dst=fa.m_tile, src0=fa.scores, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.tmp, src0=fa.m_tile, src1=fa.m_cur, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=fa.tmp, src0=fa.tmp, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=fa.m_new, src0=fa.m_cur, src1=fa.tmp, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.alpha, src0=fa.m_cur, src1=fa.m_new, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.alpha, src0=fa.alpha, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.m_cur, src0=fa.m_new, dim0=1, dim1=q_t),
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, dst=fa.mmat, src0=fa.m_cur, src1=fa.ones, dim0=q_t, dim1=b_t, dim2=1),
                        wait_comp(),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SUB, dst=fa.scores, src0=fa.scores, src1=fa.mmat, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.EXP, dst=fa.scores, src0=fa.scores, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.SUM, dst=fa.l_tile, src0=fa.scores, dim0=q_t, dim1=b_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, flags=VEC_SRC0_FP32 | VEC_DST_FP32, dst=fa.l_fp32, src0=fa.l_fp32, src1=fa.alpha, dim0=1, dim1=q_t),
                        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, flags=VEC_SRC0_FP32 | VEC_DST_FP32, dst=fa.l_fp32, src0=fa.l_fp32, src1=fa.l_tile, dim0=1, dim1=q_t),
                    ])
                    for r in range(q_t):
                        prog.append(
                            Inst(
                                op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, flags=VEC_SRC0_FP32 | VEC_DST_FP32,
                                dst=fa.o_acc + r * hd * 4, src0=fa.o_acc + r * hd * 4, src1=fa.alpha + r * 2,
                                dim0=1, dim1=hd,
                            )
                        )
                    prog.extend([
                        wait_comp(),
                        Inst(op=Op.MATMUL_BF16, flags=MM_TRANSPOSE_B | MM_ACCUMULATE | MM_OUT_FP32, dst=fa.o_acc, src0=fa.scores, src1=cur_vc, dim0=q_t, dim1=hd, dim2=b_t),
                        wait_comp(),
                    ])

            # Finalize: inv_l = 1.0 / l_cur via batched RMSNORM trick, then O_bf16 = bf16(inv_l * o_acc)
            prog.extend([
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, flags=VEC_SRC0_FP32, dst=fa.l_bf16, src0=fa.l_fp32, dim0=1, dim1=q_t),
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.rms_x, src0=fa.rms_x_tmpl, dim0=q_t, dim1=4),
            ])
            for r in range(q_t):
                prog.append(
                    Inst(op=Op.VEC_ELEMWISE, subop=VecOp.COPY, dst=fa.rms_x + r * 8 + 2, src0=fa.l_bf16 + r * 2, dim0=1, dim1=1)
                )
            prog.append(Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=fa.inv_l, src0=fa.rms_x, src1=fa.rms_w, dim0=q_t, dim1=4, dim2=8))
            for r in range(q_t):
                prog.append(
                    Inst(
                        op=Op.VEC_ELEMWISE, subop=VecOp.SCALE, flags=VEC_SRC0_FP32,
                        dst=o_dst + r * hd * 2, src0=fa.o_acc + r * hd * 4, src1=fa.inv_l + r * 8,
                        dim0=1, dim1=hd,
                    )
                )
            prog.append(wait_comp())
            if o_head_dram is not None:
                prog.extend([
                    Inst(op=Op.DMA_STORE, slot=2, fmt=bf16_fmt, sram_addr=fa.o_bf16, dram_addr=o_head_dram + q0 * hd * 2, size=q_t * hd * 2),
                    wait_dma(1 << 2),
                ])
