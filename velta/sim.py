"""TileSim: a functional and cycle-level simulator for Velta's 8-opcode ISA.

Compute timing uses formulas fitted to the commercial RTL for `timing="rtl"` and an idealized model for
`timing="ideal"`. Numerics are bit-exact to the RTL for `numerics="rtl"` (velta/numerics.py) and plain
NumPy float32 for `numerics="fast"`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from velta import numerics
from velta.isa import (
    ALU_UNARY, ISA_VERSION, AluOp, Bcast, DmaOp, GemmFlag, GemmFmt, Inst, Op, ReduceOp, SfuOp, VecFlag, WaitFlag,
    decode_program, encode_program,
)
from velta.quant import (
    QuantTensor, bf16_u16_to_f32, dequantize, f32_to_bf16_bytes, pack_blocks, tensor_nbytes, unpack_blocks,
)


@dataclass(frozen=True)
class TileConfig:
    """Clock, memory, and timing parameters for one simulated Velta tile.

    The defaults are RTL_EXACT_CFG, the only config tied to real hardware (the
    commercial RTL), so TileConfig() == RTL_EXACT_CFG.

    `timing` picks how TileSim counts compute cycles. "rtl" uses per-instruction
    formulas fitted to the commercial RTL. "ideal" charges a GEMM
    mac_pipe_lat + ceil(M*N*K / macs_per_cycle) cycles and every vector instruction
    vec_pipe_lat + ceil(rows*cols / vec_lanes) cycles. DMA timing is the same for both.

    `numerics` picks how TileSim computes values. "rtl" reproduces the RTL's arithmetic bit
    for bit (velta/numerics.py). "fast" uses NumPy float32 and BLAS, whose summation order
    can change the last bits across machines. Neither changes cycle counts.
    """

    name: str = "Velta-RTL-AXI4"
    clock_ghz: float = 0.25
    dram_bw_gbs: float = 3.2
    dram_startup_cyc: int = 24
    dram_gather_row_cyc: int = 16
    macs_per_cycle: int = 128
    mac_pipe_lat: int = 8
    vec_lanes: int = 8
    vec_pipe_lat: int = 4
    sram_kb: int = 1024
    sram_banks: int = 8
    dram_pj_per_byte: float = 120.0
    sram_pj_per_byte: float = 1.5
    mac_pj_per_op: float = 0.25
    vec_pj_per_op: float = 0.8
    timing: Literal["rtl", "ideal"] = "rtl"
    numerics: Literal["rtl", "fast"] = "rtl"

    def __post_init__(self) -> None:
        if self.timing not in ("rtl", "ideal"):
            raise ValueError(f"TileConfig timing must be 'rtl' or 'ideal', got {self.timing!r}")
        if self.numerics not in ("rtl", "fast"):
            raise ValueError(f"TileConfig numerics must be 'rtl' or 'fast', got {self.numerics!r}")

    @property
    def dram_bytes_per_cyc(self) -> float:
        return self.dram_bw_gbs / self.clock_ghz

    @property
    def sram_bank_bytes(self) -> int:
        return (self.sram_kb * 1024) // self.sram_banks


# The commercial RTL: 128-bit AXI memory bus, 8 vector lanes, 1 MB SRAM.
RTL_EXACT_CFG = TileConfig()
# What-if: a Kintex-7 480T board with 32 vector lanes and idealized timing. The RTL has
# 8 lanes, so this does not predict the RTL on that board.
KINTEX7_480T_CFG = TileConfig(
    name="Velta-Kintex7-480T", clock_ghz=0.2, dram_bw_gbs=12.8, dram_startup_cyc=20,
    dram_gather_row_cyc=12, vec_lanes=32, timing="ideal", numerics="fast",
)
# Hypothetical: a 1 GHz chip with LPDDR5X memory. No RTL or silicon implements it.
EDGE_LPDDR5X_CFG = TileConfig(
    name="Velta-Edge-LPDDR5X", clock_ghz=1.0, dram_bw_gbs=68.0, dram_gather_row_cyc=12,
    vec_lanes=32, sram_kb=4096, dram_pj_per_byte=40.0, timing="ideal", numerics="fast",
)

# Constants for timing="rtl". All of them are fitted to cycle counts of the commercial
# RTL; they are not derived from a design document.
_RTL_GEMM_M_TILE = 4  # GEMM output rows per tile
_RTL_GEMM_N_TILE = 4  # GEMM output columns per tile
_RTL_GEMM_N_TILE_MX4_GEMV = 8  # output columns per tile when M == 1 and B is MX4
_RTL_GEMM_K_BLOCK = 32  # K values per block
_RTL_GEMM_K_ONE_READ = 16  # a K block wider than this takes two reads per row
_RTL_GEMM_FP32_B_CYC_PER_K = 6  # cycles per K value when B is FP32 (SRC1_FP32)
_RTL_GEMM_FP32_B_WB_CYC = 3  # write-back cycles per output when B is FP32, fitted
_RTL_GEMM_FP32_B_ACC_WB_CYC = 4  # same, with accumulate, fitted
_RTL_GEMM_BT_EXTRA_CYC = 2  # extra B read cycles per K block for BF16 with trans_b, fitted
# Vector cycles per chunk of vec_lanes values (vec_lanes // 2 when an operand is FP32).
_RTL_ALU_CYC = {
    AluOp.ADD: 7, AluOp.SUB: 7, AluOp.MUL: 7, AluOp.MAX: 4, AluOp.MIN: 4,
    AluOp.NEG: 4, AluOp.ABS: 4, AluOp.COPY: 4, AluOp.CAST: 4,
}
_RTL_SFU_CYC = {SfuOp.EXP2: 56, SfuOp.RECIP: 28, SfuOp.RSQRT: 36}
_RTL_REDUCE_CYC = {ReduceOp.SUM: 6, ReduceOp.MAX: 3}
# REDUCE also pays this many cycles once per output row.
_RTL_REDUCE_ROW_CYC = {ReduceOp.SUM: 14, ReduceOp.MAX: 4}

_ALU_BINARY = {
    AluOp.ADD: np.add, AluOp.SUB: np.subtract, AluOp.MUL: np.multiply, AluOp.MAX: np.maximum, AluOp.MIN: np.minimum
}


@dataclass(frozen=True)
class TraceEvent:
    pc: int
    op: str
    engine: str
    start_cyc: int
    end_cyc: int
    bytes_moved: int = 0
    flops: int = 0
    bank_mask: int = 0
    conflicts: int = 0


@dataclass
class SimStats:
    insts_executed: int = 0
    dma_bytes_read: int = 0
    dma_bytes_written: int = 0
    mac_ops: int = 0
    vec_ops: int = 0
    total_cycles: int = 0
    dma_busy_cycles: int = 0
    mac_busy_cycles: int = 0
    vec_busy_cycles: int = 0
    wait_dma_cycles: int = 0
    wait_comp_cycles: int = 0
    overlap_cycles: int = 0
    bank_conflicts: int = 0
    bank_conflict_stall_cycles: int = 0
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
        if self.cfg.dram_bw_gbs <= 0:
            return 0.0
        return 100.0 * self.eff_dram_bw_gbs / self.cfg.dram_bw_gbs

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


def _read_arr(buf: bytearray | memoryview, addr: int, shape: tuple[int, ...], fp32: bool, name: str) -> np.ndarray:
    """Read an fp32 or bf16 array from a byte buffer, as float32."""
    count = int(math.prod(shape))
    _check_bounds(len(buf), addr, count * (4 if fp32 else 2), name)
    if fp32:
        return np.frombuffer(buf, dtype="<f4", count=count, offset=addr).reshape(shape).copy()
    bits = np.frombuffer(buf, dtype="<u2", count=count, offset=addr).reshape(shape).copy()
    return bf16_u16_to_f32(bits)


def _write_arr(buf: bytearray | memoryview, addr: int, arr: np.ndarray, fp32: bool, name: str) -> int:
    """Write an array as fp32 or bf16. Returns the number of bytes written."""
    raw = np.ascontiguousarray(arr, dtype="<f4").tobytes() if fp32 else f32_to_bf16_bytes(arr)
    _check_bounds(len(buf), addr, len(raw), name)
    buf[addr : addr + len(raw)] = raw
    return len(raw)


class TileSim:
    """One simulated Velta tile.

    Each instruction's data effect happens when it issues. Cycles are counted per engine
    (DMA, MAC, vector) with the timing model in `cfg.timing`.
    """

    def __init__(self, dram_mb: int = 64, cfg: TileConfig | None = RTL_EXACT_CFG):
        if dram_mb < 0:
            raise ValueError(f"dram_mb must be non-negative (got {dram_mb})")
        self.cfg = cfg or RTL_EXACT_CFG
        self._sram_banks = self.cfg.sram_banks
        self._sram_bank_bytes = self.cfg.sram_bank_bytes
        self.dram: bytearray | memoryview = bytearray(dram_mb * 1024 * 1024)
        self.sram = bytearray(self.cfg.sram_kb * 1024)
        self.stats = SimStats(cfg=self.cfg)
        self._trace: list[TraceEvent] | None = None
        self._cur_pc, self._cur_op = 0, ""
        self._reset_timing()

    def _reset_timing(self) -> None:
        self._issue_cyc = 0  # cycle at which the next instruction issues
        self._dma_bus_free = 0  # cycle at which the DRAM bus is free
        self._mac_free = 0
        self._vec_free = 0
        self._sram_bytes_moved = 0
        self._dma_slot_done = [0, 0, 0, 0]
        # Transfers and compute that may still overlap later work:
        # DMA (start, end, slot, bank mask, trace index), compute (start, end, bank mask).
        self._dma_windows: list[tuple[int, int, int, int, int]] = []
        self._comp_windows: list[tuple[int, int, int]] = []

    def _bank_mask(self, ranges: list[tuple[int, int]]) -> int:
        mask, bsz, max_b = 0, self._sram_bank_bytes, self._sram_banks - 1
        if max_b < 0 or bsz <= 0:
            return 0
        for a, sz in ranges:
            if sz > 0:
                b0, b1 = max(0, a // bsz), min(max_b, (a + sz - 1) // bsz)
                if b0 <= b1:
                    mask |= ((1 << (b1 - b0 + 1)) - 1) << b0
        return mask

    def _account_comp_vs_dma(self, c_start: int, c_end: int, comp_mask: int) -> int:
        if not self._dma_windows:
            return 0
        ov_total = bus_cursor = conflicts = 0
        alive: list[tuple[int, int, int, int, int]] = []
        for d_s, d_e, slot, dma_mask, trace_idx in self._dma_windows:
            orig_s, orig_e = d_s, d_e
            if bus_cursor > d_s:
                d_s, d_e = bus_cursor, d_e + (bus_cursor - d_s)
            if d_e > c_start:
                ov = min(c_end, d_e) - max(c_start, d_s)
                if ov > 0:
                    if comp_mask & dma_mask:
                        self.stats.bank_conflicts += 1
                        conflicts += 1
                        d_e += ov
                        self.stats.dma_busy_cycles += ov
                        self.stats.bank_conflict_stall_cycles += ov
                    else:
                        ov_total += ov
            if d_e != orig_e:
                self._dma_bus_free = max(self._dma_bus_free, d_e)
                self._dma_slot_done[slot] = max(self._dma_slot_done[slot], d_e)
            if d_e > self._issue_cyc:
                alive.append((d_s, d_e, slot, dma_mask, trace_idx))
            if self._trace is not None and trace_idx >= 0 and (d_s != orig_s or d_e != orig_e):
                self._trace[trace_idx] = replace(self._trace[trace_idx], start_cyc=d_s, end_cyc=d_e)
            bus_cursor = max(bus_cursor, d_e)
        self._dma_windows = alive
        self.stats.overlap_cycles += min(ov_total, c_end - c_start)
        return conflicts

    def _account_dma_vs_comp(self, d_start: int, d_end: int, dma_mask: int) -> tuple[int, int]:
        if not self._comp_windows:
            return d_end, 0
        ov_total = conflicts = 0
        alive: list[tuple[int, int, int]] = []
        for c_s, c_e, comp_mask in self._comp_windows:
            if d_end > c_s:
                ov = min(d_end, c_e) - max(d_start, c_s)
                if ov > 0:
                    if dma_mask & comp_mask:
                        self.stats.bank_conflicts += 1
                        conflicts += 1
                        d_end += ov
                        self.stats.dma_busy_cycles += ov
                        self.stats.bank_conflict_stall_cycles += ov
                    else:
                        ov_total += ov
            if c_e > self._issue_cyc:
                alive.append((c_s, c_e, comp_mask))
        self._comp_windows = alive
        self.stats.overlap_cycles += min(ov_total, d_end - d_start)
        return d_end, conflicts

    # --- Memory helpers ---

    def dram_write(self, addr: int, data: bytes) -> None:
        _check_bounds(len(self.dram), addr, len(data), "dram_write")
        self.dram[addr : addr + len(data)] = data

    def dram_read(self, addr: int, size: int) -> bytes:
        _check_bounds(len(self.dram), addr, size, "dram_read")
        return bytes(self.dram[addr : addr + size])

    def dram_write_quant(self, addr: int, qt: QuantTensor) -> int:
        raw = pack_blocks(qt)
        self.dram_write(addr, raw)
        return len(raw)

    def dram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        return _write_arr(self.dram, addr, arr, False, "dram_write_bf16")

    def dram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        return _read_arr(self.dram, addr, shape, False, "dram_read_bf16")

    def dram_write_fp32(self, addr: int, arr: np.ndarray) -> int:
        return _write_arr(self.dram, addr, arr, True, "dram_write_fp32")

    def dram_read_fp32(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        return _read_arr(self.dram, addr, shape, True, "dram_read_fp32")

    def sram_write_bf16(self, addr: int, arr: np.ndarray) -> int:
        return _write_arr(self.sram, addr, arr, False, "sram_write_bf16")

    def sram_read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        return _read_arr(self.sram, addr, shape, False, "sram_read_bf16")

    def sram_write_fp32(self, addr: int, arr: np.ndarray) -> int:
        return _write_arr(self.sram, addr, arr, True, "sram_write_fp32")

    def sram_read_fp32(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        return _read_arr(self.sram, addr, shape, True, "sram_read_fp32")

    # --- Execution engine ---

    def run(
        self, program: list[Inst] | bytes | bytearray | memoryview, *,
        max_steps: int = 5_000_000, trace: list[TraceEvent] | None = None,
    ) -> SimStats:
        """Run a program from pc 0 to HALT and return its stats.

        If `trace` is a list, a TraceEvent is appended for each engine busy period.
        """
        insts = decode_program(program) if isinstance(program, (bytes, bytearray, memoryview)) else program
        pc, loop_rem = 0, {}
        self.stats = SimStats(cfg=self.cfg)
        self._reset_timing()
        self._trace = trace
        dispatch = {
            Op.DMA: self._exec_dma, Op.GEMM: self._exec_gemm, Op.ALU: self._exec_alu,
            Op.SFU: self._exec_sfu, Op.REDUCE: self._exec_reduce, Op.WAIT: self._exec_wait,
        }
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                while 0 <= pc < len(insts):
                    if self.stats.insts_executed >= max_steps:
                        raise RuntimeError(f"Exceeded max_steps={max_steps} at pc={pc}")
                    inst = insts[pc]
                    self.stats.insts_executed += 1
                    if inst.op == Op.HALT:
                        break
                    if inst.op == Op.LOOP:
                        if not (0 <= inst.dst < len(insts)):
                            raise IndexError(f"LOOP target_pc={inst.dst} out of range (len={len(insts)})")
                        if inst.dst > pc or inst.dim0 < 1:
                            raise ValueError(
                                f"LOOP target_pc={inst.dst} must be <= pc={pc} with count >= 1 (got {inst.dim0})"
                            )
                        rem = loop_rem.get(pc, inst.dim0) - 1
                        if rem > 0:
                            if pc not in loop_rem and len(loop_rem) >= 4:
                                raise RuntimeError("LOOP nesting depth exceeds hardware limit of 4")
                            loop_rem[pc], pc = rem, inst.dst
                        else:
                            loop_rem.pop(pc, None)
                            pc += 1
                        continue
                    if trace is not None:
                        self._cur_pc, self._cur_op = pc, inst.op.name
                    fn = dispatch.get(inst.op)
                    if fn is None:
                        raise ValueError(f"Unknown opcode: {inst.op}")
                    fn(inst)
                    self._issue_cyc += 1
                    pc += 1
        finally:
            self._trace = None
        engines_done = (self._dma_bus_free, self._mac_free, self._vec_free)
        self.stats.total_cycles = max(self._issue_cyc, *engines_done)
        self.stats.energy_pj = (
            self.stats.total_dram_bytes * self.cfg.dram_pj_per_byte
            + self._sram_bytes_moved * self.cfg.sram_pj_per_byte
            + self.stats.mac_ops * self.cfg.mac_pj_per_op
            + self.stats.vec_ops * self.cfg.vec_pj_per_op
        )
        return self.stats

    def _schedule_dma(self, slot: int, nbytes: int, sram_ranges: list[tuple[int, int]], extra_cyc: int = 0) -> None:
        if not (0 <= slot <= 3):
            raise ValueError(f"DMA slot must be in 0..3, got {slot}")
        if nbytes == 0:
            return
        start = max(self._issue_cyc, self._dma_bus_free)
        transfer = math.ceil(nbytes / self.cfg.dram_bytes_per_cyc)
        dur = self.cfg.dram_startup_cyc + extra_cyc + transfer
        self.stats.dma_busy_cycles += dur
        self._sram_bytes_moved += sum(sz for _, sz in sram_ranges)
        dma_mask = self._bank_mask(sram_ranges)
        end, conflicts = self._account_dma_vs_comp(start, start + dur, dma_mask)
        self._dma_bus_free = self._dma_slot_done[slot] = end
        trace_idx = len(self._trace) if self._trace is not None else -1
        self._dma_windows.append((start, end, slot, dma_mask, trace_idx))
        if self._trace is not None:
            self._trace.append(TraceEvent(
                self._cur_pc, self._cur_op, f"DMA{slot}", start, end, bytes_moved=nbytes,
                bank_mask=dma_mask, conflicts=conflicts,
            ))

    def _schedule_comp(self, engine: str, ops: int, dur: int, sram_ranges: list[tuple[int, int]]) -> None:
        start = max(self._issue_cyc, self._mac_free, self._vec_free)
        end = start + dur
        if engine == "MAC":
            self._mac_free = end
            self.stats.mac_busy_cycles += dur
            self.stats.mac_ops += ops
        else:
            self._vec_free = end
            self.stats.vec_busy_cycles += dur
            self.stats.vec_ops += ops
        sram_bytes = sum(sz for _, sz in sram_ranges)
        self._sram_bytes_moved += sram_bytes
        comp_mask = self._bank_mask(sram_ranges)
        conflicts = self._account_comp_vs_dma(start, end, comp_mask)
        self._comp_windows.append((start, end, comp_mask))
        if self._trace is not None:
            flops = 2 * ops if engine == "MAC" else ops
            self._trace.append(TraceEvent(
                self._cur_pc, self._cur_op, engine, start, end, bytes_moved=sram_bytes,
                flops=flops, bank_mask=comp_mask, conflicts=conflicts,
            ))

    def _exec_dma(self, inst: Inst) -> None:
        sub = DmaOp(inst.subop)
        dram_len, sram_len = len(self.dram), len(self.sram)
        _check_bounds(dram_len, inst.dram_addr, 0, "DMA DRAM")
        if sub in (DmaOp.LOAD_1D, DmaOp.STORE_1D):
            n = inst.size
            d0, s0 = inst.dram_addr, inst.sram_addr
            _check_bounds(dram_len, d0, n, "DMA_1D DRAM")
            _check_bounds(sram_len, s0, n, "DMA_1D SRAM")
            if sub == DmaOp.STORE_1D:
                self.dram[d0 : d0 + n] = self.sram[s0 : s0 + n]
                self.stats.dma_bytes_written += n
            else:
                self.sram[s0 : s0 + n] = self.dram[d0 : d0 + n]
                self.stats.dma_bytes_read += n
            self._schedule_dma(inst.slot, n, [(s0, n)])
        elif sub in (DmaOp.LOAD_2D, DmaOp.STORE_2D):
            rows = (inst.size >> 12) & 0xFFF
            cols = inst.size & 0xFFF
            is_store = sub == DmaOp.STORE_2D
            n = rows * cols
            _check_bounds(sram_len, inst.sram_addr, n, "DMA_2D SRAM")
            for r in range(rows):
                d_off = inst.dram_addr + r * inst.stride
                s_off = inst.sram_addr + r * cols
                _check_bounds(dram_len, d_off, cols, "DMA_2D DRAM")
                if is_store:
                    self.dram[d_off : d_off + cols] = self.sram[s_off : s_off + cols]
                else:
                    self.sram[s_off : s_off + cols] = self.dram[d_off : d_off + cols]
            if is_store:
                self.stats.dma_bytes_written += n
            else:
                self.stats.dma_bytes_read += n
            # Each row after the first costs extra unless the rows are contiguous in DRAM.
            row_cyc = 0 if inst.stride == cols else self.cfg.dram_gather_row_cyc // 2
            extra = max(rows - 1, 0) * row_cyc
            self._schedule_dma(inst.slot, n, [(inst.sram_addr, n)], extra_cyc=extra)
        elif sub == DmaOp.GATHER:
            # stride holds the SRAM address of n_idx u32 row indices.
            n_idx = (inst.size >> 12) & 0xFFF
            row_b = inst.size & 0xFFF
            n = n_idx * row_b
            _check_bounds(sram_len, inst.stride, n_idx * 4, "DMA_GATHER idx SRAM")
            _check_bounds(sram_len, inst.sram_addr, n, "DMA_GATHER dst SRAM")
            indices = np.frombuffer(self.sram, dtype="<u4", count=n_idx, offset=inst.stride).copy()
            for i, idx in enumerate(indices):
                d_off = inst.dram_addr + int(idx) * row_b
                s_off = inst.sram_addr + i * row_b
                _check_bounds(dram_len, d_off, row_b, "DMA_GATHER DRAM")
                self.sram[s_off : s_off + row_b] = self.dram[d_off : d_off + row_b]
            self.stats.dma_bytes_read += n
            ranges = [(inst.sram_addr, n), (inst.stride, n_idx * 4)]
            extra = n_idx * self.cfg.dram_gather_row_cyc
            self._schedule_dma(inst.slot, n, ranges, extra_cyc=extra)

    def _exec_gemm(self, inst: Inst) -> None:
        m, n, k, fmt_e = inst.dim0, inst.dim1, inst.dim2, GemmFmt(inst.subop)
        acc = bool(inst.flags & GemmFlag.ACCUMULATE)
        out_f32 = bool(inst.flags & GemmFlag.OUT_FP32)
        trans_b = bool(inst.flags & GemmFlag.TRANSPOSE_B)
        src1_f32 = bool(inst.flags & GemmFlag.SRC1_FP32)
        if (trans_b or src1_f32) and fmt_e != GemmFmt.BF16:
            raise ValueError("TRANSPOSE_B and SRC1_FP32 are only valid for GemmFmt.BF16")
        if acc and not out_f32:
            raise ValueError("GEMM ACCUMULATE requires OUT_FP32")
        a = self.sram_read_bf16(inst.src0, (m, k))
        if fmt_e == GemmFmt.BF16:
            b_shape = (k, n) if trans_b else (n, k)
            b = _read_arr(self.sram, inst.src1, b_shape, src1_f32, "GEMM src1 SRAM")
            w_nbytes = n * k * (4 if src1_f32 else 2)
            w = b.T if trans_b else b
        else:
            fmt = "mx4" if fmt_e == GemmFmt.MX4 else "mx8"
            w_nbytes = tensor_nbytes((n, k), fmt)
            _check_bounds(len(self.sram), inst.src1, w_nbytes, "GEMM src1 SRAM")
            w = unpack_blocks(memoryview(self.sram)[inst.src1 : inst.src1 + w_nbytes], fmt, (n, k))
        if self.cfg.numerics == "rtl":
            acc0 = self.sram_read_fp32(inst.dst, (m, n)) if acc else np.zeros((m, n), np.float32)
            out = numerics.gemm(a, w, src1_f32, acc0)
        else:
            w = w if fmt_e == GemmFmt.BF16 else dequantize(w)
            out = (a @ w.T).astype(np.float32)
            if acc:
                out = (out + self.sram_read_fp32(inst.dst, (m, n))).astype(np.float32)
        out_b = _write_arr(self.sram, inst.dst, out, out_f32, "GEMM dst SRAM")
        macs = m * n * k
        if self.cfg.timing == "rtl" and m > 0 and n > 0:
            dur = self._rtl_gemm_cycles(m, n, k, fmt_e, acc, out_f32, trans_b, src1_f32)
        else:
            dur = self.cfg.mac_pipe_lat + math.ceil(macs / self.cfg.macs_per_cycle)
        dst_bytes = max(out_b, m * n * 4 if acc else 0)  # accumulate also reads dst
        ranges = [(inst.src0, m * k * 2), (inst.src1, w_nbytes), (inst.dst, dst_bytes)]
        self._schedule_comp("MAC", macs, dur, ranges)

    def _rtl_gemm_cycles(
        self, m: int, n: int, k: int, fmt: GemmFmt, acc: bool, out_f32: bool, trans_b: bool, src1_f32: bool
    ) -> int:
        """GEMM cycles for timing="rtl". The small constants here are fitted to the RTL too."""
        if fmt == GemmFmt.BF16 and src1_f32:
            writeback = _RTL_GEMM_FP32_B_ACC_WB_CYC if acc else _RTL_GEMM_FP32_B_WB_CYC
            return m * n * (k * _RTL_GEMM_FP32_B_CYC_PER_K + writeback)
        mx4_gemv = m == 1 and fmt == GemmFmt.MX4
        n_tile = _RTL_GEMM_N_TILE_MX4_GEMV if mx4_gemv else _RTL_GEMM_N_TILE
        rows = min(m, _RTL_GEMM_M_TILE)
        cols = min(n, n_tile)
        reads_per_row = 2 if k > _RTL_GEMM_K_ONE_READ else 1
        # Cycles to read one K block of A, then of B.
        a_cyc = rows * reads_per_row
        if fmt == GemmFmt.BF16 and trans_b:
            # Transposed B is read two K values per cycle, fitted to the RTL.
            k_pairs = max(1, (min(k, _RTL_GEMM_K_BLOCK) + 1) // 2)
            b_cyc = cols * k_pairs + _RTL_GEMM_BT_EXTRA_CYC
        elif fmt == GemmFmt.BF16:
            b_cyc = cols * reads_per_row + 1
        elif mx4_gemv:
            b_cyc = math.ceil(cols / 2) + 1
        else:
            b_cyc = cols + 1
        # Fixed cost per output tile: pipeline drain, accumulate, and write back.
        acc_cyc = rows * cols + 2 if acc else 1
        store_cyc = 2 if (mx4_gemv and out_f32 and n > _RTL_GEMM_N_TILE) else rows
        tile_cyc = self.cfg.mac_pipe_lat + acc_cyc + store_cyc
        k_blocks = math.ceil(k / _RTL_GEMM_K_BLOCK)
        tiles = math.ceil(m / _RTL_GEMM_M_TILE) * math.ceil(n / n_tile)
        return tiles * (k_blocks * (a_cyc + b_cyc) + tile_cyc)

    def _vec_chunks(self, rows: int, cols: int, fp32_batch: bool) -> int:
        batch = (self.cfg.vec_lanes // 2) if fp32_batch else self.cfg.vec_lanes
        return rows * math.ceil(cols / max(batch, 1))

    def _ideal_vec_cycles(self, ops: int) -> int:
        return self.cfg.vec_pipe_lat + math.ceil(ops / self.cfg.vec_lanes)

    def _exec_alu(self, inst: Inst) -> None:
        sub, rows, cols = AluOp(inst.subop), inst.dim0, inst.dim1
        s0_f32 = bool(inst.flags & VecFlag.SRC0_FP32)
        s1_f32 = bool(inst.flags & VecFlag.SRC1_FP32)
        out_f32 = bool(inst.flags & VecFlag.OUT_FP32)
        x0 = _read_arr(self.sram, inst.src0, (rows, cols), s0_f32, "ALU src0 SRAM")
        ranges: list[tuple[int, int]] = [(inst.src0, rows * cols * (4 if s0_f32 else 2))]
        is_bin = sub not in ALU_UNARY
        if is_bin:
            bcast = Bcast(inst.dim2)
            s1_shapes = {Bcast.ELEM: (rows, cols), Bcast.SCALAR: (1, 1), Bcast.ROW: (rows, 1), Bcast.COL: (1, cols)}
            s1_shape = s1_shapes[bcast]
            x1 = _read_arr(self.sram, inst.src1, s1_shape, s1_f32, "ALU src1 SRAM")
            ranges.append((inst.src1, int(math.prod(s1_shape)) * (4 if s1_f32 else 2)))
            y = numerics.alu(sub, x0, x1) if self.cfg.numerics == "rtl" else _ALU_BINARY[sub](x0, x1)
        elif sub == AluOp.NEG:
            y = -x0
        elif sub == AluOp.ABS:
            y = np.abs(x0)
        else:
            y = x0  # COPY and CAST: the dtype changes on write
        if sub in (AluOp.COPY, AluOp.CAST) and not (s0_f32 or out_f32):  # BF16 bits, NaN payloads too
            out_b = rows * cols * 2
            _check_bounds(len(self.sram), inst.dst, out_b, "ALU dst SRAM")
            self.sram[inst.dst : inst.dst + out_b] = self.sram[inst.src0 : inst.src0 + out_b]
        else:
            out_b = _write_arr(self.sram, inst.dst, np.asarray(y, dtype=np.float32), out_f32, "ALU dst SRAM")
        ranges.append((inst.dst, out_b))
        ops = rows * cols
        if self.cfg.timing == "rtl":
            any_fp32 = s0_f32 or (is_bin and s1_f32) or out_f32
            dur = self._vec_chunks(rows, cols, any_fp32) * _RTL_ALU_CYC[sub]
        else:
            dur = self._ideal_vec_cycles(ops)
        self._schedule_comp("VEC", ops, dur, ranges)

    def _exec_sfu(self, inst: Inst) -> None:
        sub, rows, cols = SfuOp(inst.subop), inst.dim0, inst.dim1
        s0_f32 = bool(inst.flags & VecFlag.SRC0_FP32)
        out_f32 = bool(inst.flags & VecFlag.OUT_FP32)
        x = _read_arr(self.sram, inst.src0, (rows, cols), s0_f32, "SFU src0 SRAM")
        if self.cfg.numerics == "rtl":
            y = numerics.sfu(sub, x)
        elif sub == SfuOp.EXP2:
            y = np.exp2(x)
        elif sub == SfuOp.RECIP:
            y = np.float32(1.0) / x
        else:
            y = np.float32(1.0) / np.sqrt(x)
        y = np.asarray(y, dtype=np.float32)
        out_b = _write_arr(self.sram, inst.dst, y, out_f32, "SFU dst SRAM")
        ops = rows * cols
        if self.cfg.timing == "rtl":
            dur = self._vec_chunks(rows, cols, s0_f32 or out_f32) * _RTL_SFU_CYC[sub]
        else:
            dur = self._ideal_vec_cycles(ops)
        ranges = [(inst.src0, rows * cols * (4 if s0_f32 else 2)), (inst.dst, out_b)]
        self._schedule_comp("VEC", ops, dur, ranges)

    def _exec_reduce(self, inst: Inst) -> None:
        sub, rows, cols = ReduceOp(inst.subop), inst.dim0, inst.dim1
        if cols < 1:
            raise ValueError(f"REDUCE requires cols >= 1 (got {cols})")
        s0_f32 = bool(inst.flags & VecFlag.SRC0_FP32)
        out_f32 = bool(inst.flags & VecFlag.OUT_FP32)
        x = _read_arr(self.sram, inst.src0, (rows, cols), s0_f32, "REDUCE src0 SRAM")
        if self.cfg.numerics == "rtl":
            y = numerics.reduce(sub, x, 4 if s0_f32 else 8)
        elif sub == ReduceOp.SUM:
            y = np.sum(x, axis=1, dtype=np.float32)
        else:
            y = np.max(x, axis=1).astype(np.float32)
        out_b = _write_arr(self.sram, inst.dst, y, out_f32, "REDUCE dst SRAM")
        ops = rows * cols
        if self.cfg.timing == "rtl":
            chunk_cyc = self._vec_chunks(rows, cols, s0_f32) * _RTL_REDUCE_CYC[sub]
            dur = chunk_cyc + rows * _RTL_REDUCE_ROW_CYC[sub]
        else:
            dur = self._ideal_vec_cycles(ops)
        ranges = [(inst.src0, rows * cols * (4 if s0_f32 else 2)), (inst.dst, out_b)]
        self._schedule_comp("VEC", ops, dur, ranges)

    def _exec_wait(self, inst: Inst) -> None:
        if not (1 <= inst.flags <= 3) or not (0 <= inst.slot <= 0xF):
            raise ValueError(f"Invalid WAIT flags={inst.flags} slot={inst.slot}")
        w_start = self._issue_cyc
        if inst.flags & WaitFlag.WAIT_DMA:
            mask = inst.slot if inst.slot else 0xF
            done = [self._dma_slot_done[s] for s in range(4) if mask & (1 << s)]
            target = max([self._issue_cyc] + done)
            self.stats.wait_dma_cycles += target - self._issue_cyc
            self._issue_cyc = target
        if inst.flags & WaitFlag.WAIT_COMP:
            target = max(self._issue_cyc, self._mac_free, self._vec_free)
            self.stats.wait_comp_cycles += target - self._issue_cyc
            self._issue_cyc = target
        if self._trace is not None and self._issue_cyc > w_start:
            event = TraceEvent(self._cur_pc, self._cur_op, "WAIT", w_start, self._issue_cyc)
            self._trace.append(event)


def export_cosim_bundle(
    out_dir: str | Path, *, sim: TileSim, program: bytes | list[Inst],
    dram_used: int, outputs: list[dict[str, Any]], name: str = "vector",
) -> SimStats:
    """Export deterministic binary co-sim bundle (program + DRAM init/golden + manifest)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prog_bytes = encode_program(program) if isinstance(program, list) else bytes(program)
    _check_bounds(len(sim.dram), 0, dram_used, "export_cosim_bundle DRAM")
    for o in outputs:
        label = f"export_cosim_bundle output {o.get('name', '?')}"
        _check_bounds(dram_used, int(o["dram_addr"]), int(o["size"]), label)
    dram_init = bytes(sim.dram[:dram_used])
    stats = sim.run(prog_bytes)
    dram_golden = bytes(sim.dram[:dram_used])
    (out / "program.vbin").write_bytes(prog_bytes)
    (out / "dram_init.bin").write_bytes(dram_init)
    (out / "dram_golden.bin").write_bytes(dram_golden)
    manifest = {
        "isa_version": ISA_VERSION, "name": name, "program_insts": len(prog_bytes) // 16,
        "dram_bytes": dram_used, "tile_cfg": asdict(sim.cfg), "outputs": outputs,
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
    """Re-execute a co-sim bundle on a fresh TileSim and verify byte-exact golden match."""
    bdir = Path(bundle_dir)
    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("isa_version") != ISA_VERSION:
        version = manifest.get("isa_version")
        raise ValueError(f"ISA version mismatch: {version!r} != {ISA_VERSION!r}")
    prog_bytes = (bdir / "program.vbin").read_bytes()
    dram_init = (bdir / "dram_init.bin").read_bytes()
    dram_golden = (bdir / "dram_golden.bin").read_bytes()
    tile_cfg = dict(manifest["tile_cfg"])
    # Bundles written before `timing` existed chose RTL timing when vec_lanes <= 8.
    tile_cfg.setdefault("timing", "rtl" if tile_cfg["vec_lanes"] <= 8 else "ideal")
    tile_cfg.setdefault("numerics", "fast")  # bundles written before `numerics` existed
    dram_mb = max(4, (len(dram_init) + (1 << 20) - 1) >> 20)
    sim = TileSim(dram_mb=dram_mb, cfg=TileConfig(**tile_cfg))
    sim.dram_write(0, dram_init)
    stats = sim.run(prog_bytes)
    if bytes(sim.dram[: len(dram_golden)]) != dram_golden:
        raise ValueError("DRAM mismatch vs dram_golden.bin")
    for o in manifest["outputs"]:
        a, sz = int(o["dram_addr"]), int(o["size"])
        _check_bounds(len(dram_golden), a, sz, f"verify_cosim_bundle output {o.get('name', '?')}")
        if bytes(sim.dram[a : a + sz]) != dram_golden[a : a + sz]:
            raise ValueError(f"Output slice mismatch: {o['name']}")
    if stats.total_cycles != manifest["sim_stats"]["total_cycles"]:
        raise ValueError("Cycle count differs from manifest")
    return manifest
