"""Timeline & roofline profiler for Velta ISA programs, IR graphs, kernels, and modules.

Pure Python + NumPy (never imports torch). Produces terminal tables, structured JSON,
and Chrome/Perfetto Trace Event JSON (`chrome://tracing` / ui.perfetto.dev).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, fields, replace
import json
from typing import Any, Sequence
import numpy as np

from velta.compiler import CompiledGraph
from velta.isa import Inst
from velta.kernel import CompiledKernel, _pack_io_value
from velta.quant import QuantTensor
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig, TileSim, TraceEvent

_ENGINE_TIDS: dict[str, int] = {
    "DMA0": 0, "DMA1": 1, "DMA2": 2, "DMA3": 3, "MAC": 4, "VEC": 5, "WAIT": 6,
}
_ROUND_FIELDS: dict[str, int] = {
    "time_ms": 6,
    "dma_pct": 3,
    "mac_pct": 3,
    "vec_pct": 3,
    "overlap_pct": 3,
    "dram_bw_gbs": 4,
    "dram_bw_pct_roofline": 3,
    "energy_mj": 6,
}


@dataclass(frozen=True)
class ProfileOpSummary:
    """Aggregated cycle/traffic/FLOP hotspot entry for a labeled IR op or ISA opcode."""

    label: str
    op: str
    count: int
    cycles: int
    dma_bytes: int
    flops: int
    conflicts: int


@dataclass(frozen=True)
class ProfileReport:
    """Complete execution profile with provenance tag, utilization, roofline, and trace."""

    tag: str
    cfg_name: str
    cycles: int
    insts: int
    time_ms: float
    dma_cycles: int
    mac_cycles: int
    vec_cycles: int
    overlap_cycles: int
    dma_pct: float
    mac_pct: float
    vec_pct: float
    overlap_pct: float
    dram_bytes: int
    dram_bw_gbs: float
    dram_bw_pct_roofline: float
    bank_conflicts: int
    icache_hits: int
    icache_misses: int
    energy_mj: float
    hotspots: tuple[ProfileOpSummary, ...]
    events: tuple[TraceEvent, ...]
    clock_ghz: float = 1.0

    def format_table(self, top: int = 10) -> str:
        """Render a crisp terminal profiling summary with engine bars and top-K hotspots."""
        def _bar(pct: float, width: int = 24) -> str:
            filled = max(0, min(width, round(pct / 100.0 * width)))
            return "[" + "#" * filled + "-" * (width - filled) + "]"

        ic_total = self.icache_hits + self.icache_misses
        ic_hit_pct = (100.0 * self.icache_hits / ic_total) if ic_total > 0 else 100.0
        lines = [
            f"Velta Profile {self.tag} | {self.cfg_name}",
            f"  Cycles: {self.cycles:,} ({self.time_ms:.4f} ms @ {self.clock_ghz:g} GHz) | Insts: {self.insts:,}",
        ]
        for name, pct, cyc in (
            ("DMA    ", self.dma_pct, self.dma_cycles),
            ("MAC    ", self.mac_pct, self.mac_cycles),
            ("VEC    ", self.vec_pct, self.vec_cycles),
            ("Overlap", self.overlap_pct, self.overlap_cycles),
        ):
            lines.append(f"  {name} {_bar(pct)} {pct:5.1f}% ({cyc:,} cyc)")
        lines.extend((
            (
                f"  DRAM: {self.dram_bytes / 1e6:.3f} MB | BW: {self.dram_bw_gbs:.2f} GB/s "
                f"({self.dram_bw_pct_roofline:.1f}% roofline) | Bank conflicts: {self.bank_conflicts}"
            ),
            (
                f"  I-Cache: {self.icache_hits:,} hits / {self.icache_misses:,} misses "
                f"({ic_hit_pct:.1f}% hit) | Energy: {self.energy_mj:.4f} mJ"
            ),
        ))
        shown = self.hotspots[: max(top, 0)]
        if shown:
            lines.append(f"  Top-{len(shown)} Hotspots:")
            lines.append(
                f"    {'Label':<28} {'Op':<14} {'Cnt':>5} {'Cycles':>10} {'%Cyc':>6} {'DMA KB':>9} {'MFLOPs':>9} {'Conf':>4}"
            )
            lines.append("    " + "-" * 91)
            denom = max(self.cycles, 1)
            for h in shown:
                lbl = h.label if len(h.label) <= 28 else (h.label[:25] + "...")
                lines.append(
                    f"    {lbl:<28} {h.op:<14} {h.count:>5d} {h.cycles:>10,d} "
                    f"{100.0 * h.cycles / denom:>5.1f}% {h.dma_bytes / 1024.0:>9.1f} "
                    f"{h.flops / 1e6:>9.3f} {h.conflicts:>4d}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name in ("hotspots", "events"):
                continue
            val = getattr(self, f.name)
            ndigits = _ROUND_FIELDS.get(f.name)
            out[f.name] = round(val, ndigits) if ndigits is not None else val
        out["hotspots"] = [asdict(h) for h in self.hotspots]
        out["event_count"] = len(self.events)
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_chrome_trace(self) -> dict[str, Any]:
        """Export Chrome Trace Event Format JSON compatible with Perfetto & chrome://tracing."""
        us_per_cyc = 1.0 / (self.clock_ghz * 1000.0) if self.clock_ghz > 0 else 0.001
        trace_events: list[dict[str, Any]] = [
            {"name": "process_name", "ph": "M", "pid": 0, "tid": 0, "args": {"name": f"Velta {self.cfg_name}"}},
            *(
                {"name": "thread_name", "ph": "M", "pid": 0, "tid": tid, "args": {"name": eng}}
                for eng, tid in _ENGINE_TIDS.items()
            ),
        ]
        for ev in self.events:
            trace_events.append({
                "name": ev.label or ev.op,
                "cat": ev.engine,
                "ph": "X",
                "pid": 0,
                "tid": _ENGINE_TIDS.get(ev.engine, 7),
                "ts": round(ev.start_cyc * us_per_cyc, 6),
                "dur": round(max(ev.end_cyc - ev.start_cyc, 0) * us_per_cyc, 6),
                "args": {
                    "pc": ev.pc,
                    "op": ev.op,
                    "bytes": ev.bytes_moved,
                    "flops": ev.flops,
                    "bank_mask": f"0x{ev.bank_mask:x}",
                    "conflicts": ev.conflicts,
                    "start_cyc": ev.start_cyc,
                    "end_cyc": ev.end_cyc,
                },
            })
        return {"traceEvents": trace_events, "displayTimeUnit": "ns"}


def _resolve_label(
    pc: int,
    op: str,
    span_starts: list[int],
    spans: Sequence[tuple[int, int, str]],
    label_map: dict[int, str] | None,
) -> str:
    if label_map is not None and pc in label_map:
        return label_map[pc]
    if spans:
        idx = bisect_right(span_starts, pc) - 1
        if idx >= 0 and spans[idx][0] <= pc < spans[idx][1]:
            return spans[idx][2]
    return op


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return []
    out = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = out[-1]
        if s <= pe:
            if e > pe:
                out[-1] = (ps, e)
        else:
            out.append((s, e))
    return out


def _intersect_len(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    i = j = tot = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def profile_program(
    program: bytes | list[Inst],
    dram: bytearray | bytes,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    *,
    pc_spans: Sequence[tuple[int, int, str]] = (),
    label_map: dict[int, str] | None = None,
) -> ProfileReport:
    """Execute a raw Velta ISA program on TileSim with full timeline & roofline tracing [sim]."""
    sim = TileSim(dram_mb=0, cfg=cfg)
    sim.dram = bytearray(dram)
    raw_trace: list[TraceEvent] = []
    st = sim.run(program, trace=raw_trace)

    sorted_spans = sorted(pc_spans, key=lambda t: t[0])
    span_starts = [t[0] for t in sorted_spans]
    labeled: list[TraceEvent] = []
    agg: dict[tuple[str, str], list[int]] = {}
    for ev in raw_trace:
        lbl = ev.label or _resolve_label(ev.pc, ev.op, span_starts, sorted_spans, label_map)
        labeled.append(replace(ev, label=lbl))
        rec = agg.setdefault((lbl, ev.op), [0, 0, 0, 0, 0])
        rec[0] += 1
        rec[1] += max(ev.end_cyc - ev.start_cyc, 0)
        rec[2] += ev.bytes_moved if ev.engine.startswith("DMA") else 0
        rec[3] += ev.flops
        rec[4] += ev.conflicts

    hotspots = tuple(
        ProfileOpSummary(label=k[0], op=k[1], count=v[0], cycles=v[1], dma_bytes=v[2], flops=v[3], conflicts=v[4])
        for k, v in sorted(agg.items(), key=lambda kv: (-kv[1][1], -kv[1][3], kv[0]))
    )
    dma_evs = sorted((ev for ev in raw_trace if ev.engine.startswith("DMA")), key=lambda e: e.start_cyc)
    comp_evs = sorted((ev for ev in raw_trace if ev.engine in ("MAC", "VEC")), key=lambda e: e.start_cyc)
    dma_u = _merge_intervals([(ev.start_cyc, ev.end_cyc) for ev in dma_evs])
    mac_u = _merge_intervals([(ev.start_cyc, ev.end_cyc) for ev in raw_trace if ev.engine == "MAC"])
    vec_u = _merge_intervals([(ev.start_cyc, ev.end_cyc) for ev in raw_trace if ev.engine == "VEC"])
    dma_cyc = sum(e - s for s, e in dma_u)
    mac_cyc = sum(e - s for s, e in mac_u)
    vec_cyc = sum(e - s for s, e in vec_u)
    ov_spans: list[tuple[int, int]] = []
    j = 0
    for c_ev in comp_evs:
        while j < len(dma_evs) and dma_evs[j].end_cyc <= c_ev.start_cyc:
            j += 1
        k = j
        while k < len(dma_evs) and dma_evs[k].start_cyc < c_ev.end_cyc:
            d_ev = dma_evs[k]
            if (d_ev.bank_mask & c_ev.bank_mask) == 0:
                lo, hi = max(d_ev.start_cyc, c_ev.start_cyc), min(d_ev.end_cyc, c_ev.end_cyc)
                if hi > lo:
                    ov_spans.append((lo, hi))
            k += 1
    ov_cyc = sum(e - s for s, e in _merge_intervals(ov_spans))

    cyc = st.total_cycles
    pct = (lambda x: 100.0 * x / cyc) if cyc > 0 else (lambda _: 0.0)
    return ProfileReport(
        tag="[sim]",
        cfg_name=cfg.name,
        cycles=cyc,
        insts=st.insts_executed,
        time_ms=st.time_ms,
        dma_cycles=dma_cyc,
        mac_cycles=mac_cyc,
        vec_cycles=vec_cyc,
        overlap_cycles=ov_cyc,
        dma_pct=pct(dma_cyc),
        mac_pct=pct(mac_cyc),
        vec_pct=pct(vec_cyc),
        overlap_pct=pct(ov_cyc),
        dram_bytes=st.total_dram_bytes,
        dram_bw_gbs=st.eff_dram_bw_gbs,
        dram_bw_pct_roofline=st.dram_bw_util_pct,
        bank_conflicts=st.bank_conflicts,
        icache_hits=st.icache_hits,
        icache_misses=st.icache_misses,
        energy_mj=st.energy_mj,
        hotspots=hotspots,
        events=tuple(labeled),
        clock_ghz=cfg.clock_ghz,
    )


def _to_numpy(val: Any) -> Any:
    if isinstance(val, QuantTensor):
        return val
    if hasattr(val, "detach") and callable(val.detach):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def profile_compiled(
    compiled: Any,
    inputs: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,
    *,
    cfg: TileConfig | None = None,
) -> ProfileReport:
    """Profile a CompiledGraph, CompiledKernel, or VeltaModule cleanly [sim]."""
    if isinstance(compiled, CompiledGraph):
        if inputs is not None and not isinstance(inputs, dict):
            raise TypeError("CompiledGraph inputs must be a dict mapping tensor names to arrays")
        feed_cg = {k: _to_numpy(v) for k, v in inputs.items()} if isinstance(inputs, dict) else None
        return profile_program(
            compiled.program, compiled.initial_dram(feed_cg), cfg or compiled.cfg, pc_spans=compiled.pc_spans
        )

    if isinstance(compiled, CompiledKernel):
        dram = bytearray(max(compiled.dram_used, 64))
        for addr, blob in compiled.dram_images:
            dram[addr : addr + len(blob)] = blob
        if isinstance(inputs, dict):
            unknown = [k for k in inputs if k not in compiled._inputs]
            if unknown:
                raise KeyError(f"Unexpected input(s) {unknown}; expected {list(compiled._inputs)}")
            for name, val in inputs.items():
                buf = compiled.args[name]
                _, raw = _pack_io_value(_to_numpy(val), buf.dtype, buf.shape, f"Input {name!r}")
                dram[buf.addr : buf.addr + len(raw)] = raw
        elif inputs is not None:
            raise TypeError("CompiledKernel inputs must be a dict mapping arg names to values")
        return profile_program(compiled.program, dram, cfg or compiled.cfg)

    # Duck-typed VeltaModule (avoids importing torch_frontend / torch)
    if hasattr(compiled, "compiled") and isinstance(compiled.compiled, CompiledGraph):
        cg: CompiledGraph = compiled.compiled
        feed: dict[str, Any] | None = None
        if isinstance(inputs, dict):
            feed = {k: _to_numpy(v) for k, v in inputs.items()}
        elif inputs is not None:
            in_names = getattr(compiled, "_input_names", ())
            seq = inputs if isinstance(inputs, (tuple, list)) else (inputs,)
            if len(seq) != len(in_names):
                raise ValueError(f"Expected {len(in_names)} input(s), got {len(seq)}")
            feed = {nm: _to_numpy(t) for nm, t in zip(in_names, seq)}
        return profile_compiled(cg, feed, cfg=cfg)

    raise TypeError(f"Unsupported object for profile_compiled: {type(compiled).__name__}")
