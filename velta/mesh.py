"""Multi-tile scale-out compiler & Ring-NoC simulator for Velta (1 -> 2/4/8 tiles).

Implements Megatron-style tensor-parallel sharding across T independent Velta tiles
(each with its own commodity DRAM channel + 16-opcode TileSim), synchronized via a
minimal bidirectional Ring AllReduce(SUM) NoC:
  - SwiGLU MLP: gate/up column-sharded (inter/T), down row-sharded -> 1 Ring AllReduce([1, d])
  - Zero new tile compute opcodes required; near-linear scaling across DRAM channels [sim].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from velta.schedule import DoubleBufferScheduler, SRAMPlan, _align
from velta.isa import FMT_TO_CODE, Inst, Op, VecOp, encode_program, wait_comp, wait_dma
from velta.quant import GROUP_SIZE, bf16_round, pack_blocks, quantize
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig, TileSim


@dataclass(frozen=True)
class MeshConfig:
    """Multi-tile mesh + on-die Ring NoC parameters [sim]."""

    n_tiles: int = 4
    tile_cfg: TileConfig = EDGE_LPDDR5X_CFG
    noc_bw_gbs: float = 64.0      # Per-link bidirectional on-die Ring NoC bandwidth (GB/s)
    noc_hop_cyc: int = 4          # Per-hop router latency (cycles)
    noc_pj_per_byte: float = 2.0  # On-die NoC wire energy (pJ/byte)

    @property
    def agg_dram_bw_gbs(self) -> float:
        return self.n_tiles * self.tile_cfg.dram_bw_gbs


@dataclass(frozen=True)
class MeshStats:
    """Cycle-accurate multi-tile telemetry [sim]."""

    n_tiles: int
    total_cycles: int
    compute_cycles: int
    noc_cycles: int
    total_dram_bytes: int
    agg_dram_bw_gbs: float
    dram_bw_util_pct: float
    noc_overhead_pct: float
    bank_conflicts: int
    energy_mj: float


def ring_allreduce_cycles(n_bytes: int, cfg: MeshConfig) -> tuple[int, float]:
    """Exact ring AllReduce (ReduceScatter + AllGather) latency & energy [sim].

    For T tiles on a ring: 2*(T-1)/T * n_bytes transferred per link + 2*(T-1) hops.
    """
    t = cfg.n_tiles
    if t <= 1:
        return 0, 0.0
    bytes_per_link = 2.0 * (t - 1) / t * n_bytes
    bytes_per_cyc = cfg.noc_bw_gbs / cfg.tile_cfg.clock_ghz
    cyc = 2 * (t - 1) * cfg.noc_hop_cyc + math.ceil(bytes_per_link / bytes_per_cyc)
    energy_pj = t * bytes_per_link * cfg.noc_pj_per_byte
    return cyc, energy_pj


def run_sharded_swiglu_mlp(
    *,
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    mesh_cfg: MeshConfig,
    fmt: str = "mx4",
    n_tile: int = 256,
) -> tuple[np.ndarray, MeshStats]:
    """Compile and execute a tensor-parallel SwiGLU MLP across `mesh_cfg.n_tiles` TileSims.

    Sharding:
      - gate_proj[inter, d] & up_proj[inter, d] -> column-sharded [inter/T, d] per tile
      - SiLU(gate) * up runs 100% locally in each tile's SRAM (zero communication)
      - down_proj[d, inter] -> row-sharded [d, inter/T] per tile -> partial_t[1, d]
      - 1 Ring AllReduce(SUM) combines partial_t[1, d] across tiles into final y[1, d]
    """
    t = mesh_cfg.n_tiles
    m, d = x.shape
    inter = w_gate.shape[0]
    assert m == 1 and inter % (t * GROUP_SIZE) == 0, f"inter={inter} must be divisible by T*32={t*GROUP_SIZE}"
    shard = inter // t

    partials: list[np.ndarray] = []
    max_tile_cyc = 0
    total_dram_bytes = 0
    total_bc = 0
    total_energy_pj = 0.0

    for tid in range(t):
        s0, s1 = tid * shard, (tid + 1) * shard
        q_g = quantize(w_gate[s0:s1, :], fmt)
        q_u = quantize(w_up[s0:s1, :], fmt)
        # Split down_proj along K into chunks <= 2048 so dim2 always fits 12-bit ISA field!
        k_chunk = 2048
        d_slices = [(k0, min(k_chunk, shard - k0)) for k0 in range(0, shard, k_chunk)]

        sim = TileSim(dram_mb=32, cfg=mesh_cfg.tile_cfg)
        dp = 0
        def dalloc(n: int) -> int:
            nonlocal dp
            a = dp
            dp = _align(dp + n, 64)
            return a

        x_dram = dalloc(d * 2); sim.dram_write_bf16(x_dram, x)
        g_raw = pack_blocks(q_g); g_dram = dalloc(len(g_raw)); sim.dram_write(g_dram, g_raw)
        u_raw = pack_blocks(q_u); u_dram = dalloc(len(u_raw)); sim.dram_write(u_dram, u_raw)
        d_drams: list[tuple[int, int, int]] = []
        for k0, tk in d_slices:
            raw_dc = pack_blocks(quantize(w_down[:, s0 + k0 : s0 + k0 + tk], fmt))
            da = dalloc(len(raw_dc))
            sim.dram_write(da, raw_dc)
            d_drams.append((k0, tk, da))
        y_dram = dalloc(d * 2)

        sram = SRAMPlan.for_cfg(mesh_cfg.tile_cfg)
        s_x = sram.alloc(d * 2)
        s_g = sram.alloc(shard * 2)
        s_u = sram.alloc(shard * 2)
        s_o = sram.alloc(d * 2)
        s_tmp = sram.alloc(d * 2)

        sched = DoubleBufferScheduler(sram)
        prog = sched.prog
        prog.append(Inst(op=Op.DMA_LOAD, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_x, dram_addr=x_dram, size=d * 2))
        sched.prefetch_first_tile(g_dram, shard, d, fmt, n_tile)
        prog.append(wait_dma(1 << 2))

        sched.emit_linear_decode(
            dst_sram=s_g, src_sram=s_x, w_dram=g_dram, m=1, n=shard, k=d, fmt=fmt, n_tile=n_tile,
            next_prefetch=(u_dram, shard, d, fmt, n_tile),
        )
        sched.emit_linear_decode(
            dst_sram=s_u, src_sram=s_x, w_dram=u_dram, m=1, n=shard, k=d, fmt=fmt, n_tile=n_tile,
            next_prefetch=(d_drams[0][2], d, d_drams[0][1], fmt, n_tile),
        )
        prog.append(wait_comp())
        # Chunk SiLU & MUL if shard > 2048 so dim1 always stays <= 4095
        for k0, tk in d_slices:
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=s_g + k0 * 2, src0=s_g + k0 * 2, dim0=1, dim1=tk))
            prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.MUL, dst=s_g + k0 * 2, src0=s_g + k0 * 2, src1=s_u + k0 * 2, dim0=1, dim1=tk))
        prog.append(wait_comp())
        for ci, (k0, tk, da) in enumerate(d_drams):
            nxt = (d_drams[ci + 1][2], d, d_drams[ci + 1][1], fmt, n_tile) if ci + 1 < len(d_drams) else None
            dst_buf = s_o if ci == 0 else s_tmp
            sched.emit_linear_decode(dst_sram=dst_buf, src_sram=s_g + k0 * 2, w_dram=da, m=1, n=d, k=tk, fmt=fmt, n_tile=n_tile, next_prefetch=nxt)
            prog.append(wait_comp())
            if ci > 0:
                prog.append(Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=s_o, src0=s_o, src1=s_tmp, dim0=1, dim1=d))
                prog.append(wait_comp())
        prog.append(Inst(op=Op.DMA_STORE, slot=2, fmt=int(FMT_TO_CODE["bf16"]), sram_addr=s_o, dram_addr=y_dram, size=d * 2))
        prog.append(wait_dma(1 << 2))
        prog.append(Inst(op=Op.HALT))

        st = sim.run(encode_program(prog))
        partials.append(sim.dram_read_bf16(y_dram, (1, d)))
        max_tile_cyc = max(max_tile_cyc, st.total_cycles)
        total_dram_bytes += st.total_dram_bytes
        total_bc += st.bank_conflicts
        total_energy_pj += st.energy_pj

    # Exact Ring AllReduce(SUM) in FP32 -> BF16 (matching rtl/velta_noc_ring.sv)
    acc = np.zeros((1, d), dtype=np.float32)
    for p in partials:
        acc = acc + p
    y_out = bf16_round(acc)

    noc_cyc, noc_epj = ring_allreduce_cycles(d * 2, mesh_cfg)
    total_cyc = max_tile_cyc + noc_cyc
    agg_bw = (total_dram_bytes / total_cyc) * mesh_cfg.tile_cfg.clock_ghz
    bw_util = 100.0 * agg_bw / mesh_cfg.agg_dram_bw_gbs

    return y_out, MeshStats(
        n_tiles=t,
        total_cycles=total_cyc,
        compute_cycles=max_tile_cyc,
        noc_cycles=noc_cyc,
        total_dram_bytes=total_dram_bytes,
        agg_dram_bw_gbs=agg_bw,
        dram_bw_util_pct=bw_util,
        noc_overhead_pct=100.0 * noc_cyc / total_cyc if total_cyc else 0.0,
        bank_conflicts=total_bc,
        energy_mj=(total_energy_pj + noc_epj) / 1e9,
    )
