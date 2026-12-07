"""Multi-tile scale-out compiler & Ring-NoC simulator for Velta (1 -> 2/4/8 tiles).

Implements Megatron-style tensor-parallel sharding across T independent Velta tiles
(each with its own commodity DRAM channel + 16-opcode TileSim), synchronized via a
minimal bidirectional Ring AllReduce(SUM) NoC:
  - SwiGLU MLP: gate/up column-sharded (inter/T), down row-sharded -> 1 Ring AllReduce([1, d])
  - Zero new tile compute opcodes required, near-linear scaling across DRAM channels [sim].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.quant import GROUP_SIZE, bf16_round, quantize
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
    if t < 1:
        raise ValueError(f"mesh_cfg.n_tiles must be >= 1 (got {t})")
    if x.ndim != 2 or x.shape[0] != 1:
        raise ValueError(f"Expected x shape [1, d], got {x.shape}")
    m, d = x.shape
    inter = w_gate.shape[0]
    if w_gate.shape != (inter, d) or w_up.shape != (inter, d) or w_down.shape != (d, inter):
        raise ValueError(
            f"SwiGLU weight shapes mismatch: x={x.shape}, gate={w_gate.shape}, up={w_up.shape}, down={w_down.shape}"
        )
    div = t if fmt == "bf16" else t * GROUP_SIZE
    if inter % div != 0:
        raise ValueError(f"inter={inter} must be divisible by {div} for T={t}, fmt={fmt!r}")
    if fmt != "bf16" and d % GROUP_SIZE != 0:
        raise ValueError(f"d={d} must be divisible by {GROUP_SIZE} for quantized fmt={fmt!r}")
    shard = inter // t

    partials: list[np.ndarray] = []
    max_tile_cyc = 0
    total_dram_bytes = 0
    total_bc = 0
    total_energy_pj = 0.0

    for tid in range(t):
        s0, s1 = tid * shard, (tid + 1) * shard
        g = IRGraph(f"mesh_swiglu_t{tid}")
        x_t = g.input("x", (m, d), dtype="bf16")
        g.data[x_t] = x
        wg_t = g.weight("w_gate", quantize(w_gate[s0:s1, :], fmt))
        wu_t = g.weight("w_up", quantize(w_up[s0:s1, :], fmt))
        wd_t = g.weight("w_down", quantize(w_down[:, s0:s1], fmt))
        mid = g.mul(g.silu(g.linear(x_t, wg_t, fmt=fmt)), g.linear(x_t, wu_t, fmt=fmt))
        y_t = g.linear(mid, wd_t, fmt=fmt, out_name="y")
        g.mark_output(y_t)

        cg = compile_graph(g, cfg=mesh_cfg.tile_cfg, linear_fmt=fmt, n_tile=n_tile, verify_banks=True)
        dram_mb = max(4, math.ceil((cg.dram_used + len(cg.program) + 65536) / (1024 * 1024)) + 2)
        sim = TileSim(dram_mb=dram_mb, cfg=mesh_cfg.tile_cfg)
        cg.load_into(sim)
        st = sim.run(cg.program)
        y_addr, y_shp, _ = cg.output_addrs.get("y", cg.io_addrs["y"])
        partials.append(sim.dram_read_bf16(y_addr, y_shp))
        max_tile_cyc = max(max_tile_cyc, st.total_cycles)
        total_dram_bytes += st.total_dram_bytes
        total_bc += st.bank_conflicts
        total_energy_pj += st.energy_pj

    # Exact Ring AllReduce(SUM) in FP32 -> BF16 (matching hardware Ring NoC reduction)
    acc = np.zeros((1, d), dtype=np.float32)
    for p in partials:
        acc = acc + p
    y_out = bf16_round(acc)

    noc_cyc, noc_epj = ring_allreduce_cycles(d * 2, mesh_cfg)
    total_cyc = max_tile_cyc + noc_cyc
    agg_bw = (total_dram_bytes / total_cyc) * mesh_cfg.tile_cfg.clock_ghz if total_cyc > 0 else 0.0
    bw_util = (100.0 * agg_bw / mesh_cfg.agg_dram_bw_gbs) if mesh_cfg.agg_dram_bw_gbs > 0 else 0.0

    return y_out, MeshStats(
        n_tiles=t,
        total_cycles=total_cyc,
        compute_cycles=max_tile_cyc,
        noc_cycles=noc_cyc,
        total_dram_bytes=total_dram_bytes,
        agg_dram_bw_gbs=agg_bw,
        dram_bw_util_pct=bw_util,
        noc_overhead_pct=100.0 * noc_cyc / total_cyc if total_cyc > 0 else 0.0,
        bank_conflicts=total_bc,
        energy_mj=(total_energy_pj + noc_epj) / 1e9,
    )
