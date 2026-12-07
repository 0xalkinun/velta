"""Bit-exact functional + cycle-accurate simulator for Velta's 16-opcode ISA.

Models explicit byte-addressable DRAM and banked on-chip SRAM scratchpad spaces,
executing decoded 128-bit instruction streams using exact `velta.quant` math while
tracking cycle-accurate DRAM bandwidth, async DMA-compute overlap, SRAM bank
conflicts, MAC utilization, and energy [sim].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from velta.isa import (
    DMA_OPS,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_SUBFMT_ALT,
    MM_TRANSPOSE_B,
    Op,
    PoolOp,
    ReduceOp,
    VEC_DST_FP32,
    VEC_SRC0_FP32,
    VEC_SRC1_FP32,
    WAIT_COMP,
    WAIT_DMA,
    VecOp,
    decode_program,
    encode_program,
)
from velta.quant import (
    BLOCK_NBYTES,
    GROUP_SIZE,
    QuantTensor,
    bf16_bits_to_fp32,
    fp32_to_bf16_bits,
    matmul_golden,
    pack_blocks,
    unpack_blocks,
)


@dataclass(frozen=True)
class TileConfig:
    """Hardware timing & energy parameters for a single Velta tile [sim]."""

    name: str = "Velta-Edge-LPDDR5X"
    clock_ghz: float = 1.0           # 1.0 GHz ASIC (0.25 GHz FPGA)
    dram_bw_gbs: float = 136.5       # Peak commodity DRAM bandwidth (GB/s)
    dram_startup_cyc: int = 24       # Row-activate / command turnaround cycles per DMA
    dram_gather_row_cyc: int = 12    # Per-row latency penalty for random gather / 2D stride
    macs_per_cycle: int = 1024       # 1024 MACs/cyc @ 1 GHz = 2.048 TOPS
    mac_pipe_lat: int = 8            # Pipeline fill/drain cycles
    vec_lanes: int = 128             # BF16/FP32 vector ALU lanes per cycle
    vec_pipe_lat: int = 6
    sram_kb: int = 4096              # On-chip SRAM scratchpad (KB)
    sram_banks: int = 8              # Independent contiguous bank partitions
    # First-principles energy model [sim] (pJ per unit)
    dram_pj_per_byte: float = 40.0   # ~5 pJ/bit LPDDR5X
    sram_pj_per_byte: float = 1.5
    mac_pj_per_op: float = 0.25
    vec_pj_per_op: float = 0.8
    # Optional asymmetric write BW & calibrated RTL microarchitecture timing
    dram_wr_bw_gbs: float | None = None
    rtl_exact: bool = False
    issue_cyc: int = 1

    @property
    def dram_bytes_per_cyc(self) -> float:
        return self.dram_bw_gbs / self.clock_ghz

    @property
    def dram_wr_bytes_per_cyc(self) -> float:
        bw = self.dram_wr_bw_gbs if self.dram_wr_bw_gbs is not None else self.dram_bw_gbs
        return bw / self.clock_ghz

    @property
    def sram_bank_bytes(self) -> int:
        return (self.sram_kb * 1024) // self.sram_banks


FPGA_DDR4_CFG = TileConfig(
    name="Velta-FPGA-DDR4",
    clock_ghz=0.25,
    dram_bw_gbs=25.6,
    dram_startup_cyc=16,
    dram_gather_row_cyc=8,
    macs_per_cycle=256,
    vec_lanes=64,
    sram_kb=1024,
    sram_banks=8,
    dram_pj_per_byte=120.0,
)

RTL_EXACT_CFG = TileConfig(
    name="Velta-RTL-AXI4-KV260",
    clock_ghz=0.25,
    dram_bw_gbs=3.375,       # 13.5 B/cyc sustained on 128-bit 2-os 1KB AXI4-MM @ 250 MHz
    dram_wr_bw_gbs=1.825,    # 7.3 B/cyc sustained on 1KB buffered AXI4-MM writes @ 250 MHz
    dram_startup_cyc=28,
    dram_gather_row_cyc=24,
    macs_per_cycle=32,
    mac_pipe_lat=24,
    vec_lanes=8,
    vec_pipe_lat=4,
    sram_kb=1024,
    sram_banks=8,
    dram_pj_per_byte=120.0,
    rtl_exact=True,
    issue_cyc=2,
)

EDGE_LPDDR5X_CFG = TileConfig()


@dataclass(frozen=True)
class TraceEvent:
    """Per-instruction execution span recorded by TileSim when tracing is enabled."""
    pc: int
    op: str
    engine: str
    start_cyc: int
    end_cyc: int
    bytes_moved: int = 0
    flops: int = 0
    bank_mask: int = 0
    conflicts: int = 0
    label: str = ""


@dataclass
class SimStats:
    insts_executed: int = 0
    dma_bytes_read: int = 0
    dma_bytes_written: int = 0
    mac_ops: int = 0
    vec_ops: int = 0
    # Cycle-accurate timing [sim]
    total_cycles: int = 0
    dma_busy_cycles: int = 0
    mac_busy_cycles: int = 0
    vec_busy_cycles: int = 0
    wait_dma_cycles: int = 0
    wait_comp_cycles: int = 0
    overlap_cycles: int = 0
    bank_conflicts: int = 0
    bank_conflict_stall_cycles: int = 0
    icache_misses: int = 0
    icache_hits: int = 0
    energy_pj: float = 0.0
    cfg: TileConfig = field(default_factory=TileConfig)

    @property
    def time_ms(self) -> float:
        return self.total_cycles / (self.cfg.clock_ghz * 1e6) if self.cfg.clock_ghz > 0 else 0.0

    @property
    def total_dram_bytes(self) -> int:
        return self.dma_bytes_read + self.dma_bytes_written

    @property
    def eff_dram_bw_gbs(self) -> float:
        if self.total_cycles <= 0:
            return 0.0
        return (self.total_dram_bytes / self.total_cycles) * self.cfg.clock_ghz

    @property
    def dram_bw_util_pct(self) -> float:
        return 100.0 * self.eff_dram_bw_gbs / self.cfg.dram_bw_gbs if self.cfg.dram_bw_gbs > 0 else 0.0

    @property
    def mac_util_pct(self) -> float:
        if self.total_cycles <= 0:
            return 0.0
        return 100.0 * self.mac_ops / (self.total_cycles * self.cfg.macs_per_cycle)

    @property
    def energy_mj(self) -> float:
        return self.energy_pj / 1e9


def _check_bounds(buf_len: int, addr: int, nbytes: int, name: str) -> None:
    if addr < 0 or nbytes < 0 or addr + nbytes > buf_len:
        raise IndexError(f"{name} OOB: addr={addr}+{nbytes}/{buf_len}")


class TileSim:
    """Single-tile Velta bit-exact functional + cycle-accurate simulator."""

    def __init__(self, dram_mb: int = 64, sram_kb: int | None = None, cfg: TileConfig | None = None):
        self.cfg = cfg or TileConfig(sram_kb=sram_kb or 4096)
        if sram_kb is not None and cfg is not None and cfg.sram_kb != sram_kb:
            self.cfg = TileConfig(**{**cfg.__dict__, "sram_kb": sram_kb})
        self._sram_banks = self.cfg.sram_banks
        self._sram_bank_bytes = self.cfg.sram_bank_bytes
        self.dram = bytearray(dram_mb * 1024 * 1024)
        self.sram = bytearray(self.cfg.sram_kb * 1024)
        self.stats = SimStats(cfg=self.cfg)
        self._trace: list[TraceEvent] | None = None
        self._sanitizer: Any = None
        self._cur_pc, self._cur_op = 0, ""
        self._reset_timing()

    def _reset_timing(self) -> None:
        self._issue_cyc = 0
        self._dma_bus_free = 0
        self._dma_slot_done = [0, 0, 0, 0]
        # Track active DMA SRAM ranges: list of (start_cyc, end_cyc, sram_lo, sram_hi, slot, bank_mask, trace_idx)
        self._dma_windows: list[tuple[int, int, int, int, int, int, int]] = []
        self._mac_free = 0
        self._vec_free = 0
        self._sram_bytes_moved = 0

    def _range_bank_mask(self, addr: int, nbytes: int) -> int:
        if nbytes <= 0 or self._sram_banks <= 0:
            return 0
        bsz = self._sram_bank_bytes
        b0 = addr // bsz
        b1 = (addr + nbytes - 1) // bsz
        max_bank = self._sram_banks - 1
        if b1 < 0 or b0 > max_bank:
            return 0
        if b0 < 0:
            b0 = 0
        if b1 > max_bank:
            b1 = max_bank
        return ((1 << (b1 - b0 + 1)) - 1) << b0

    def _bank_mask(self, ranges: list[tuple[int, int]]) -> int:
        mask = 0
        for a, sz in ranges:
            mask |= self._range_bank_mask(a, sz)
        return mask & 0xFFFFFFFFFFFFFFFF

    def _san_check(self, reads: list[tuple[int, int]], writes: list[tuple[int, int, str]] = ()) -> bool:
        san = self._sanitizer
        if san is None:
            return True
        ok = True
        for addr, nbytes in reads:
            if not san.on_compute_read(self._cur_pc, self._cur_op, addr, nbytes):
                ok = False
        for addr, nbytes, dt in writes:
            if addr < 0 or nbytes < 0 or addr + nbytes > len(self.sram):
                san.on_compute_write(self._cur_pc, self._cur_op, addr, nbytes, dt, memoryview(b""))
                ok = False
        return ok

    def _san_commit(self, writes: list[tuple[int, int, str]]) -> None:
        san = self._sanitizer
        if san is not None:
            for addr, nbytes, dt in writes:
                san.on_compute_write(self._cur_pc, self._cur_op, addr, nbytes, dt, memoryview(self.sram)[addr : addr + nbytes])

    def _check_dma_overlap_and_conflicts(self, c_start: int, c_end: int, read_ranges: list[tuple[int, int]]) -> int:
        """Account DMA-compute overlap cycles and stall DMA on SRAM bank conflicts."""
        if not self._dma_windows:
            return 0
        read_mask = 0
        for a, sz in read_ranges:
            read_mask |= self._range_bank_mask(a, sz)
        ov_total, bus_cursor, conflicts = 0, 0, 0
        alive: list[tuple[int, int, int, int, int, int, int]] = []
        for d_s, d_e, s_lo, s_hi, slot, dma_mask, trace_idx in self._dma_windows:
            orig_s, orig_e = d_s, d_e
            if bus_cursor > d_s:
                shift = bus_cursor - d_s
                d_s += shift
                d_e += shift
                self._dma_bus_free = max(self._dma_bus_free, d_e)
                self._dma_slot_done[slot] = max(self._dma_slot_done[slot], d_e)
            if d_e > c_start:
                ov = min(c_end, d_e) - max(c_start, d_s)
                if ov > 0:
                    if read_mask & dma_mask:
                        self.stats.bank_conflicts += 1
                        conflicts += 1
                        if self._sanitizer is not None:
                            self._sanitizer.on_dma(self._cur_pc, self._cur_op, slot, 0, s_lo, s_hi - s_lo, False, len(self.dram), len(self.sram), 1)
                        stall = ov
                        d_e += stall
                        self._dma_bus_free = max(self._dma_bus_free, d_e)
                        self._dma_slot_done[slot] = max(self._dma_slot_done[slot], d_e)
                        self.stats.dma_busy_cycles += stall
                        self.stats.bank_conflict_stall_cycles += stall
                    else:
                        ov_total += ov
            if d_e > self._issue_cyc:
                alive.append((d_s, d_e, s_lo, s_hi, slot, dma_mask, trace_idx))
            if self._trace is not None and trace_idx >= 0 and (d_s != orig_s or d_e != orig_e):
                self._trace[trace_idx] = replace(self._trace[trace_idx], start_cyc=d_s, end_cyc=d_e)
            bus_cursor = max(bus_cursor, d_e)
        self._dma_windows = alive
        self.stats.overlap_cycles += min(ov_total, c_end - c_start)
        return conflicts

    # --- Memory helpers ---

    def dram_write(self, addr: int, data: bytes) -> None:
        _check_bounds(len(self.dram), addr, len(data), "dram_write")
        self.dram[addr : addr + len(data)] = data

    def dram_write_quant(self, addr: int, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        self.dram_write(addr, raw)
        return len(raw)

    def dram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
        self.dram_write(addr, raw)
        return len(raw)

    def dram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        count = int(math.prod(shape))
        _check_bounds(len(self.dram), addr, count * 2, "dram_read_bf16")
        bits = np.frombuffer(self.dram, dtype="<u2", count=count, offset=addr).reshape(shape).copy()
        return bf16_bits_to_fp32(bits)

    def sram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
        _check_bounds(len(self.sram), addr, len(raw), "sram_write_bf16")
        self.sram[addr : addr + len(raw)] = raw
        return len(raw)

    def sram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        count = int(math.prod(shape))
        _check_bounds(len(self.sram), addr, count * 2, "sram_read_bf16")
        bits = np.frombuffer(self.sram, dtype="<u2", count=count, offset=addr).reshape(shape).copy()
        return bf16_bits_to_fp32(bits)

    def sram_write_fp32(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        _check_bounds(len(self.sram), addr, len(raw), "sram_write_fp32")
        self.sram[addr : addr + len(raw)] = raw
        return len(raw)

    def sram_read_fp32(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        count = int(math.prod(shape))
        _check_bounds(len(self.sram), addr, count * 4, "sram_read_fp32")
        return np.frombuffer(self.sram, dtype="<f4", count=count, offset=addr).reshape(shape).copy()

    # --- Execution engine ---

    def run(
        self, program: list[Inst] | bytes, *, max_steps: int = 5_000_000,
        trace: list[TraceEvent] | None = None, sanitizer: Any = None,
    ) -> SimStats:
        insts = decode_program(program) if isinstance(program, (bytes, bytearray)) else program
        pc = 0
        loop_rem: dict[int, int] = {}
        self.stats = SimStats(cfg=self.cfg)
        self._reset_timing()
        self._trace, self._sanitizer = trace, sanitizer
        instrumented = trace is not None or sanitizer is not None
        ic_valid = [False] * 64 if trace is not None else None
        ic_tag = [0] * 64 if trace is not None else None

        try:
            while 0 <= pc < len(insts):
                if self.stats.insts_executed >= max_steps:
                    raise RuntimeError(f"Exceeded max_steps={max_steps} at pc={pc}")
                if ic_valid is not None and ic_tag is not None:
                    ic_slot, tag = (pc >> 6) & 63, pc >> 12
                    if ic_valid[ic_slot] and ic_tag[ic_slot] == tag:
                        self.stats.icache_hits += 1
                    else:
                        ic_valid[ic_slot], ic_tag[ic_slot] = True, tag
                        self.stats.icache_misses += 1
                inst = insts[pc]
                self.stats.insts_executed += 1
                if inst.op == Op.HALT:
                    break
                if inst.op == Op.LOOP:
                    rem = loop_rem.get(pc, inst.dim0 - 1)
                    if rem > 0:
                        loop_rem[pc] = rem - 1
                        pc = inst.dst
                    else:
                        loop_rem.pop(pc, None)
                        pc += 1
                    continue
                if instrumented:
                    self._cur_pc, self._cur_op = pc, inst.op.name
                self._exec_one(inst)
                self._issue_cyc += self.cfg.issue_cyc
                pc += 1
        finally:
            self._trace = self._sanitizer = None

        self.stats.total_cycles = max(self._issue_cyc, self._dma_bus_free, self._mac_free, self._vec_free)
        self.stats.energy_pj = (
            self.stats.total_dram_bytes * self.cfg.dram_pj_per_byte
            + self._sram_bytes_moved * self.cfg.sram_pj_per_byte
            + self.stats.mac_ops * self.cfg.mac_pj_per_op
            + self.stats.vec_ops * self.cfg.vec_pj_per_op
        )
        return self.stats

    def _exec_one(self, inst: Inst) -> None:
        op = inst.op
        if op in DMA_OPS:
            self._exec_dma(inst)
        elif op in (Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16):
            self._exec_matmul(inst)
        elif op == Op.VEC_ELEMWISE:
            self._exec_vec_elemwise(inst)
        elif op == Op.VEC_REDUCE:
            self._exec_vec_reduce(inst)
        elif op == Op.ROPE:
            self._exec_rope(inst)
        elif op == Op.CONV_STEP:
            self._exec_conv_step(inst)
        elif op == Op.SSM_STEP:
            self._exec_ssm_step(inst)
        elif op == Op.RESIZE_POOL:
            self._exec_resize_pool(inst)
        elif op == Op.WAIT:
            self._exec_wait(inst)
        else:
            raise ValueError(f"Unknown opcode: {op}")

    def _exec_wait(self, inst: Inst) -> None:
        w_start = self._issue_cyc
        if inst.flags & WAIT_DMA:
            mask = inst.subop if inst.subop else 0xF
            target = self._issue_cyc
            for s in range(4):
                if mask & (1 << s):
                    target = max(target, self._dma_slot_done[s])
            if target > self._issue_cyc:
                self.stats.wait_dma_cycles += target - self._issue_cyc
                self._issue_cyc = target
        if inst.flags & WAIT_COMP:
            target = max(self._issue_cyc, self._mac_free, self._vec_free)
            if target > self._issue_cyc:
                self.stats.wait_comp_cycles += target - self._issue_cyc
                self._issue_cyc = target
        if self._trace is not None and self._issue_cyc > w_start:
            self._trace.append(TraceEvent(self._cur_pc, self._cur_op, "WAIT", w_start, self._issue_cyc))

    def _schedule_dma(
        self, slot: int, nbytes: int, sram_addr: int, extra_cyc: int = 0, *, is_write: bool = False
    ) -> None:
        start = max(self._issue_cyc, self._dma_bus_free)
        if self.cfg.rtl_exact and is_write:
            startup = 13
            bw = self.cfg.dram_wr_bytes_per_cyc
        else:
            startup = self.cfg.dram_startup_cyc
            bw = self.cfg.dram_wr_bytes_per_cyc if is_write else self.cfg.dram_bytes_per_cyc
        dur = startup + extra_cyc + math.ceil(nbytes / bw)
        end = start + dur
        s = slot & 3
        self._dma_bus_free = end
        self._dma_slot_done[s] = end
        self.stats.dma_busy_cycles += dur
        self._sram_bytes_moved += nbytes
        dma_mask = self._range_bank_mask(sram_addr, nbytes)
        trace_idx = len(self._trace) if self._trace is not None else -1
        self._dma_windows.append((start, end, sram_addr, sram_addr + nbytes, s, dma_mask, trace_idx))
        if self._trace is not None:
            self._trace.append(TraceEvent(self._cur_pc, self._cur_op, f"DMA{s}", start, end, bytes_moved=nbytes, bank_mask=dma_mask & 0xFFFFFFFFFFFFFFFF))

    def _exec_dma(self, inst: Inst) -> None:
        san = self._sanitizer
        dram_len, sram_len = len(self.dram), len(self.sram)
        if inst.op == Op.DMA_LOAD:
            n = inst.size
            if san is None:
                _check_bounds(dram_len, inst.dram_addr, n, "DMA_LOAD DRAM")
                _check_bounds(sram_len, inst.sram_addr, n, "DMA_LOAD SRAM")
                self.sram[inst.sram_addr : inst.sram_addr + n] = self.dram[inst.dram_addr : inst.dram_addr + n]
            elif san.on_dma(self._cur_pc, self._cur_op, inst.slot & 3, inst.dram_addr, inst.sram_addr, n, False, dram_len, sram_len, 0):
                self.sram[inst.sram_addr : inst.sram_addr + n] = self.dram[inst.dram_addr : inst.dram_addr + n]
            self.stats.dma_bytes_read += n
            self._schedule_dma(inst.slot, n, inst.sram_addr)
        elif inst.op == Op.DMA_STORE:
            n = inst.size
            if san is None:
                _check_bounds(dram_len, inst.dram_addr, n, "DMA_STORE DRAM")
                _check_bounds(sram_len, inst.sram_addr, n, "DMA_STORE SRAM")
                self.dram[inst.dram_addr : inst.dram_addr + n] = self.sram[inst.sram_addr : inst.sram_addr + n]
            elif san.on_dma(self._cur_pc, self._cur_op, inst.slot & 3, inst.dram_addr, inst.sram_addr, n, True, dram_len, sram_len, 0):
                self.dram[inst.dram_addr : inst.dram_addr + n] = self.sram[inst.sram_addr : inst.sram_addr + n]
            self.stats.dma_bytes_written += n
            self._schedule_dma(inst.slot, n, inst.sram_addr, is_write=True)
        elif inst.op == Op.DMA_LOAD_2D:
            rows, cols = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
            if san is None:
                _check_bounds(sram_len, inst.sram_addr, rows * cols, "DMA_LOAD_2D SRAM")
                for r in range(rows):
                    d_off, s_off = inst.dram_addr + r * inst.stride, inst.sram_addr + r * cols
                    _check_bounds(dram_len, d_off, cols, "DMA_LOAD_2D DRAM")
                    self.sram[s_off : s_off + cols] = self.dram[d_off : d_off + cols]
            else:
                for r in range(rows):
                    d_off, s_off = inst.dram_addr + r * inst.stride, inst.sram_addr + r * cols
                    if san.on_dma(self._cur_pc, self._cur_op, inst.slot & 3, d_off, s_off, cols, False, dram_len, sram_len, 0):
                        self.sram[s_off : s_off + cols] = self.dram[d_off : d_off + cols]
            n = rows * cols
            self.stats.dma_bytes_read += n
            extra = max(rows - 1, 0) * (0 if inst.stride == cols else self.cfg.dram_gather_row_cyc // 2)
            self._schedule_dma(inst.slot, n, inst.sram_addr, extra_cyc=extra)
        elif inst.op == Op.DMA_GATHER:
            n_idx, row_bytes = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
            if san is None:
                _check_bounds(sram_len, inst.stride, n_idx * 4, "DMA_GATHER idx SRAM")
                _check_bounds(sram_len, inst.sram_addr, n_idx * row_bytes, "DMA_GATHER dst SRAM")
                indices = np.frombuffer(self.sram, dtype="<u4", count=n_idx, offset=inst.stride)
                for i, idx in enumerate(indices):
                    d_off, s_off = inst.dram_addr + int(idx) * row_bytes, inst.sram_addr + i * row_bytes
                    _check_bounds(dram_len, d_off, row_bytes, "DMA_GATHER DRAM")
                    self.sram[s_off : s_off + row_bytes] = self.dram[d_off : d_off + row_bytes]
            elif self._san_check([(inst.stride, n_idx * 4)]):
                indices = np.frombuffer(self.sram, dtype="<u4", count=n_idx, offset=inst.stride)
                for i, idx in enumerate(indices):
                    d_off, s_off = inst.dram_addr + int(idx) * row_bytes, inst.sram_addr + i * row_bytes
                    if san.on_dma(self._cur_pc, self._cur_op, inst.slot & 3, d_off, s_off, row_bytes, False, dram_len, sram_len, 0):
                        self.sram[s_off : s_off + row_bytes] = self.dram[d_off : d_off + row_bytes]
            n = n_idx * row_bytes
            self.stats.dma_bytes_read += n
            self._schedule_dma(inst.slot, n, inst.sram_addr, extra_cyc=n_idx * self.cfg.dram_gather_row_cyc)

    def _exec_matmul(self, inst: Inst) -> None:
        m, n, k = inst.dim0, inst.dim1, inst.dim2
        src1_fp32 = (inst.op == Op.MATMUL_BF16) and bool(inst.flags & MM_SRC1_FP32)
        if inst.op == Op.MATMUL_MX4:
            fmt = "int4" if (inst.flags & MM_SUBFMT_ALT) else "mx4"
        elif inst.op == Op.MATMUL_MX8:
            fmt = "int8" if (inst.flags & MM_SUBFMT_ALT) else "mx8"
        else:
            fmt = "bf16"

        w_nbytes = (n * k * 4) if src1_fp32 else ((n * k * 2) if fmt == "bf16" else (n * ((k + GROUP_SIZE - 1) // GROUP_SIZE) * BLOCK_NBYTES[fmt]))
        out_bytes = m * n * (4 if (inst.flags & MM_OUT_FP32) else 2)
        dst_acc_bytes = (m * n * 4) if (inst.flags & MM_ACCUMULATE) else 0
        writes = [(inst.dst, out_bytes, "fp32" if (inst.flags & MM_OUT_FP32) else "bf16")]
        reads = [(inst.src0, m * k * 2), (inst.src1, w_nbytes)] + ([(inst.dst, dst_acc_bytes)] if (inst.flags & MM_ACCUMULATE) else [])
        if self._san_check(reads, writes):
            a = self.sram_read_bf16(inst.src0, (m, k))
            if src1_fp32:
                b = self.sram_read_fp32(inst.src1, (k, n) if (inst.flags & MM_TRANSPOSE_B) else (n, k))
                out = (a @ (b if (inst.flags & MM_TRANSPOSE_B) else b.T)).astype(np.float32)
            elif fmt == "bf16" and (inst.flags & MM_TRANSPOSE_B):
                out = (a @ self.sram_read_bf16(inst.src1, (k, n))).astype(np.float32)
            else:
                out = matmul_golden(a, unpack_blocks(memoryview(self.sram)[inst.src1 : inst.src1 + w_nbytes], fmt, (n, k)), out_bf16=False)
            if inst.flags & MM_ACCUMULATE:
                out = (out + self.sram_read_fp32(inst.dst, (m, n))).astype(np.float32)
            (self.sram_write_fp32 if (inst.flags & MM_OUT_FP32) else self.sram_write_bf16)(inst.dst, out)
            self._san_commit(writes)

        macs = m * n * k
        self.stats.mac_ops += macs
        if self.cfg.rtl_exact:
            start = max(self._issue_cyc, self._mac_free, self._vec_free)
            direct_mode = ((inst.op == Op.MATMUL_BF16) and bool(inst.flags & MM_TRANSPOSE_B)) or src1_fp32 or (k == 1) or (n == 1)
            dur = (24 + macs + (6 * m if k == 1 else 0)) if direct_mode else (24 + math.ceil(macs / 32) + m * (math.ceil(k / 16) + 28))
        else:
            start = max(self._issue_cyc, self._mac_free)
            dur = self.cfg.mac_pipe_lat + math.ceil(macs / self.cfg.macs_per_cycle)
        end = start + dur
        self._mac_free = end
        self.stats.mac_busy_cycles += dur
        sram_bytes = m * k * 2 + w_nbytes + out_bytes + dst_acc_bytes
        self._sram_bytes_moved += sram_bytes
        sram_ranges = [(inst.src0, m * k * 2), (inst.src1, w_nbytes), (inst.dst, max(out_bytes, dst_acc_bytes))]
        c_conf = self._check_dma_overlap_and_conflicts(start, end, sram_ranges)
        if self._trace is not None:
            self._trace.append(TraceEvent(self._cur_pc, self._cur_op, "MAC", start, end, bytes_moved=sram_bytes, flops=2 * macs, bank_mask=self._bank_mask(sram_ranges), conflicts=c_conf))

    def _schedule_vec(
        self, ops: int, sram_ranges: list[tuple[int, int]], *, dur_override: int | None = None
    ) -> None:
        self.stats.vec_ops += ops
        start = max(self._issue_cyc, self._vec_free, self._mac_free)
        dur = dur_override if dur_override is not None else (self.cfg.vec_pipe_lat + math.ceil(ops / self.cfg.vec_lanes))
        end = start + dur
        self._vec_free = end
        self.stats.vec_busy_cycles += dur
        sram_bytes = sum(sz for _, sz in sram_ranges)
        self._sram_bytes_moved += sram_bytes
        c_conf = self._check_dma_overlap_and_conflicts(start, end, sram_ranges)
        if self._trace is not None:
            self._trace.append(TraceEvent(self._cur_pc, self._cur_op, "VEC", start, end, bytes_moved=sram_bytes, flops=ops, bank_mask=self._bank_mask(sram_ranges), conflicts=c_conf))

    def _exec_vec_elemwise(self, inst: Inst) -> None:
        n_elem = inst.dim0 * max(inst.dim1, 1)
        src0_fp32, src1_fp32, dst_fp32 = bool(inst.flags & VEC_SRC0_FP32), bool(inst.flags & VEC_SRC1_FP32), bool(inst.flags & VEC_DST_FP32)
        sub = VecOp(inst.subop)
        src0_b, src1_b, dst_b = (4 if src0_fp32 else 2), (4 if src1_fp32 else 2), (4 if dst_fp32 else 2)
        reads = [(inst.src0, n_elem * src0_b)]
        if sub in (VecOp.ADD, VecOp.SUB, VecOp.MUL):
            reads.append((inst.src1, n_elem * src1_b))
        elif sub == VecOp.SCALE:
            reads.append((inst.src1, src1_b))
        writes = [(inst.dst, n_elem * dst_b, "fp32" if dst_fp32 else "bf16")]
        if self._san_check(reads, writes):
            x = (self.sram_read_fp32 if src0_fp32 else self.sram_read_bf16)(inst.src0, (n_elem,))
            if sub in (VecOp.ADD, VecOp.SUB, VecOp.MUL):
                b = (self.sram_read_fp32 if src1_fp32 else self.sram_read_bf16)(inst.src1, (n_elem,))
                y = (x + b) if sub == VecOp.ADD else ((x - b) if sub == VecOp.SUB else (x * b))
            elif sub == VecOp.SCALE:
                y = x * np.float32((self.sram_read_fp32 if src1_fp32 else self.sram_read_bf16)(inst.src1, (1,))[0])
            elif sub == VecOp.SILU: y = x / (np.float32(1.0) + np.exp(-x))
            elif sub == VecOp.GELU: y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))
            elif sub == VecOp.RELU: y = np.maximum(x, np.float32(0.0))
            elif sub == VecOp.SIGMOID: y = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))
            elif sub == VecOp.EXP: y = np.exp(x)
            elif sub == VecOp.COPY: y = x
            else: raise ValueError(f"Unsupported VecOp: {sub}")
            (self.sram_write_fp32 if dst_fp32 else self.sram_write_bf16)(inst.dst, y)
            self._san_commit(writes)
        sram_ranges = reads + [(inst.dst, n_elem * dst_b)]
        dur_override: int | None = None
        if self.cfg.rtl_exact:
            lanes = 4 if (src0_fp32 or src1_fp32 or dst_fp32) else 8
            chunks = math.ceil(n_elem / lanes)
            if sub == VecOp.EXP:
                dur_override = 4 + 54 * chunks
            elif sub in (VecOp.SILU, VecOp.SIGMOID):
                dur_override = 4 + 86 * chunks
            elif sub == VecOp.GELU:
                dur_override = 4 + 116 * chunks
            else:
                dur_override = 4 + 2 * chunks
        self._schedule_vec(n_elem, sram_ranges, dur_override=dur_override)

    def _exec_vec_reduce(self, inst: Inst) -> None:
        rows, cols, sub = inst.dim0, inst.dim1, ReduceOp(inst.subop)
        out_sz = rows * cols * 2 if sub in (ReduceOp.RMSNORM, ReduceOp.SOFTMAX) else rows * 2
        reads = [(inst.src0, rows * cols * 2)] + ([(inst.src1, cols * 2)] if sub == ReduceOp.RMSNORM else [])
        writes = [(inst.dst, out_sz, "bf16")]
        if self._san_check(reads, writes):
            x = self.sram_read_bf16(inst.src0, (rows, cols))
            if sub == ReduceOp.RMSNORM:
                eps = 10.0 ** (-inst.dim2) if inst.dim2 > 0 else 1e-5
                w = self.sram_read_bf16(inst.src1, (cols,))
                self.sram_write_bf16(inst.dst, x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w)
            elif sub == ReduceOp.SOFTMAX:
                ex = np.exp(x - np.max(x, axis=-1, keepdims=True))
                self.sram_write_bf16(inst.dst, ex / np.sum(ex, axis=-1, keepdims=True))
            elif sub == ReduceOp.SUM: self.sram_write_bf16(inst.dst, np.sum(x, axis=-1))
            elif sub == ReduceOp.MAX: self.sram_write_bf16(inst.dst, np.max(x, axis=-1))
            elif sub == ReduceOp.MEAN: self.sram_write_bf16(inst.dst, np.mean(x, axis=-1))
            else: raise ValueError(f"Unsupported ReduceOp: {sub}")
            self._san_commit(writes)
        dur_override: int | None = None
        if self.cfg.rtl_exact:
            chunks = math.ceil(cols / 8)
            if sub == ReduceOp.RMSNORM:
                dur_override = rows * (118 + 5 * chunks)
            elif sub == ReduceOp.SOFTMAX:
                dur_override = rows * (145 + 132 * chunks)
            elif sub == ReduceOp.MAX:
                dur_override = rows * (5 + chunks)
            else:
                dur_override = rows * (29 + chunks)
        self._schedule_vec(rows * cols * 2, reads + [(inst.dst, out_sz)], dur_override=dur_override)

    def _exec_rope(self, inst: Inst) -> None:
        n_heads, head_dim = inst.dim0, inst.dim1
        half, nbytes = head_dim // 2, n_heads * head_dim * 2
        writes = [(inst.dst, nbytes, "bf16")]
        if self._san_check([(inst.src0, nbytes), (inst.src1, 2 * half * 2)], writes):
            x = self.sram_read_bf16(inst.src0, (n_heads, head_dim))
            cs = self.sram_read_bf16(inst.src1, (2, half))
            cos_t, sin_t, x0, x1 = cs[0][None, :], cs[1][None, :], x[:, :half], x[:, half:]
            self.sram_write_bf16(inst.dst, np.concatenate([x0 * cos_t - x1 * sin_t, x1 * cos_t + x0 * sin_t], axis=-1))
            self._san_commit(writes)
        dur_override = (4 + n_heads * math.ceil(half / 8) * 13) if self.cfg.rtl_exact else None
        self._schedule_vec(n_heads * head_dim, [(inst.src0, nbytes), (inst.src1, 2 * half * 2), (inst.dst, nbytes)], dur_override=dur_override)

    def _exec_conv_step(self, inst: Inst) -> None:
        c, k = inst.dim0, inst.dim1
        st_addr, st_bytes = inst.src1 + c * k * 2, c * (k - 1) * 2
        reads = [(inst.src0, c * 2), (inst.src1, c * k * 2)] + ([(st_addr, st_bytes)] if k > 1 else [])
        writes = ([(st_addr, st_bytes, "bf16")] if k > 1 else []) + [(inst.dst, c * 2, "bf16")]
        if self._san_check(reads, writes):
            x, w = self.sram_read_bf16(inst.src0, (c, 1)), self.sram_read_bf16(inst.src1, (c, k))
            state = self.sram_read_bf16(st_addr, (c, k - 1)) if k > 1 else np.zeros((c, 0), dtype=np.float32)
            window = np.concatenate([state, x], axis=1)
            if k > 1:
                self.sram_write_bf16(st_addr, window[:, 1:])
            self.sram_write_bf16(inst.dst, np.sum(window * w, axis=1))
            self._san_commit(writes)
        dur_override = (4 + c * k * 11) if self.cfg.rtl_exact else None
        self._schedule_vec(c * k, [(inst.src0, c * 2), (inst.src1, c * (2 * k - 1) * 2), (inst.dst, c * 2)], dur_override=dur_override)

    def _exec_ssm_step(self, inst: Inst) -> None:
        d = inst.dim0
        writes = [(inst.src1, 4 * d, "fp32"), (inst.dst, 2 * d, "bf16")]
        if self._san_check([(inst.src0, 8 * d), (inst.src1, 4 * d)], writes):
            params = self.sram_read_bf16(inst.src0, (4, d))
            h_new = params[1] * self.sram_read_fp32(inst.src1, (d,)) + params[2] * params[0]
            self.sram_write_fp32(inst.src1, h_new)
            self.sram_write_bf16(inst.dst, params[3] * h_new)
            self._san_commit(writes)
        dur_override = (d * 19) if self.cfg.rtl_exact else None
        self._schedule_vec(3 * d, [(inst.src0, 8 * d), (inst.src1, 4 * d), (inst.dst, 2 * d)], dur_override=dur_override)

    def _exec_resize_pool(self, inst: Inst) -> None:
        h, w, k, sub = inst.dim0, inst.dim1, max(inst.dim2, 1), PoolOp(inst.subop)
        oh, ow = (h * k, w * k) if sub == PoolOp.BILINEAR else (h // k, w // k)
        out_n = oh * ow
        writes = [(inst.dst, out_n * 2, "bf16")]
        if self._san_check([(inst.src0, h * w * 2)], writes):
            x = self.sram_read_bf16(inst.src0, (h, w))
            if sub in (PoolOp.MAXPOOL, PoolOp.AVGPOOL):
                view = x[: oh * k, : ow * k].reshape(oh, k, ow, k)
                y = np.max(view, axis=(1, 3)) if sub == PoolOp.MAXPOOL else np.mean(view, axis=(1, 3))
            elif sub == PoolOp.BILINEAR:
                ry, rx = np.linspace(0, h - 1, oh, dtype=np.float32), np.linspace(0, w - 1, ow, dtype=np.float32)
                y0, x0 = np.floor(ry).astype(np.int32), np.floor(rx).astype(np.int32)
                y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
                wy, wx = (ry - y0)[:, None], (rx - x0)[None, :]
                y = ((1 - wy) * (1 - wx) * x[y0[:, None], x0[None, :]] + (1 - wy) * wx * x[y0[:, None], x1[None, :]]
                     + wy * (1 - wx) * x[y1[:, None], x0[None, :]] + wy * wx * x[y1[:, None], x1[None, :]])
            else:
                raise ValueError(f"Unsupported PoolOp: {sub}")
            self.sram_write_bf16(inst.dst, y)
            self._san_commit(writes)
        dur_override = (out_n * 96 if sub == PoolOp.BILINEAR else out_n * (2 * k * k + 2)) if self.cfg.rtl_exact else None
        self._schedule_vec(out_n, [(inst.src0, h * w * 2), (inst.dst, out_n * 2)], dur_override=dur_override)


# ---------------------------------------------------------------------------
# Golden Co-Sim Bundle Exporter / Verifier (contract for RTL Verilator testbenches)
# ---------------------------------------------------------------------------

ISA_VERSION = "v0.1-frozen"


def export_cosim_bundle(
    out_dir: str | Path,
    *,
    sim: TileSim,
    program: bytes | list[Inst],
    dram_used: int,
    outputs: list[dict[str, Any]],
    name: str = "vector",
) -> SimStats:
    """Export deterministic binary co-sim bundle (program + DRAM init/golden + manifest).

    Bundle layout consumed by external RTL Verilator testbenches:
      - program.vbin     : N * 16 bytes little-endian 128-bit ISA stream
      - dram_init.bin    : initial DRAM image [0..dram_used)
      - dram_golden.bin  : golden post-HALT DRAM image [0..dram_used)
      - manifest.json    : ISA version, tile_cfg, output slices, and [sim] reference stats
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prog_bytes = encode_program(program) if isinstance(program, list) else bytes(program)
    dram_init = bytes(sim.dram[:dram_used])

    stats = sim.run(prog_bytes)
    dram_golden = bytes(sim.dram[:dram_used])

    (out / "program.vbin").write_bytes(prog_bytes)
    (out / "dram_init.bin").write_bytes(dram_init)
    (out / "dram_golden.bin").write_bytes(dram_golden)
    manifest = {
        "isa_version": ISA_VERSION,
        "name": name,
        "program_insts": len(prog_bytes) // 16,
        "dram_bytes": dram_used,
        "tile_cfg": asdict(sim.cfg),
        "outputs": outputs,
        "sim_stats": {
            "tag": "[sim]",
            "insts_executed": stats.insts_executed,
            "total_cycles": stats.total_cycles,
            "dma_bytes_read": stats.dma_bytes_read,
            "dma_bytes_written": stats.dma_bytes_written,
            "eff_dram_bw_gbs": round(stats.eff_dram_bw_gbs, 3),
            "dram_bw_util_pct": round(stats.dram_bw_util_pct, 3),
            "overlap_cycles": stats.overlap_cycles,
            "bank_conflicts": stats.bank_conflicts,
            "mac_ops": stats.mac_ops,
            "vec_ops": stats.vec_ops,
            "energy_mj": round(stats.energy_mj, 6),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return stats


def verify_cosim_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Re-execute a co-sim bundle on a fresh TileSim and assert byte-exact golden match."""
    bdir = Path(bundle_dir)
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["isa_version"] == ISA_VERSION
    prog_bytes = (bdir / "program.vbin").read_bytes()
    dram_init = (bdir / "dram_init.bin").read_bytes()
    dram_golden = (bdir / "dram_golden.bin").read_bytes()

    cfg = TileConfig(**manifest["tile_cfg"])
    dram_mb = max(4, (len(dram_init) + (1 << 20) - 1) >> 20)
    sim = TileSim(dram_mb=dram_mb, cfg=cfg)
    sim.dram_write(0, dram_init)
    stats = sim.run(prog_bytes)

    assert bytes(sim.dram[: len(dram_golden)]) == dram_golden, "DRAM mismatch vs dram_golden.bin"
    for o in manifest["outputs"]:
        a, sz = int(o["dram_addr"]), int(o["size"])
        assert bytes(sim.dram[a : a + sz]) == dram_golden[a : a + sz], f"Output slice mismatch: {o['name']}"
    assert stats.total_cycles == manifest["sim_stats"]["total_cycles"], "Cycle count non-deterministic!"
    return manifest
