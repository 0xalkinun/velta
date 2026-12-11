"""Unified host runtime for Velta with pluggable execution backends.

Supports three drop-in backends behind one minimal interface:
  - SimBackend          : cycle-level Python TileSim [sim]
  - VerilatorAXIBackend : Vvelta_axi_top RTL via C++17 libvelta [verilator-axi4*]
  - FPGAMmioBackend     : Linux mmap AXI4-Lite + DDR4/HBM driver via C++17 libvelta [fpga]
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from velta.helpers import align
from velta.quant import QuantTensor, bf16_bytes_to_f32, f32_to_bf16_bytes, pack_blocks
from velta.sim import RTL_EXACT_CFG, TileConfig, TileSim

# Program and address limits of the hardware interface (velta.h has the same).
PROG_LEN_MAX = 0xFFFFFF
DRAM_ADDR_LIMIT = 1 << 40


def _check_dram_range(addr: int, size: int, limit: int, name: str = "DRAM") -> None:
    if addr < 0 or size < 0:
        raise ValueError(f"{name} range must be non-negative (got addr={addr}, size={size})")
    if addr + size > limit:
        raise MemoryError(
            f"{name} access [0x{addr:x}, 0x{addr + size:x}) exceeds limit ({limit} bytes)"
        )


def _check_program(program: bytes, *, max_insts: int = PROG_LEN_MAX) -> int:
    if len(program) == 0 or len(program) % 16 != 0:
        raise ValueError(
            f"Program must be non-empty and a multiple of 16 bytes (got {len(program)} bytes)"
        )
    n_insts = len(program) // 16
    if n_insts > max_insts:
        raise ValueError(f"Program has {n_insts} instructions, exceeding limit of {max_insts}")
    return n_insts


def _align_prog_base(dram_used: int, prog_len: int, dram_limit: int | None = None) -> int:
    """Where the program goes in DRAM: just above the data, 64-byte aligned."""
    prog_base = align(dram_used)
    end = prog_base + prog_len
    if dram_limit is not None and end > dram_limit:
        raise MemoryError(
            f"Program ({prog_len} bytes at 0x{prog_base:x}) exceeds mapped DRAM size "
            f"({dram_limit} bytes)"
        )
    if end > DRAM_ADDR_LIMIT:
        raise ValueError(
            f"Program end 0x{end:x} exceeds 40-bit DRAM address limit (0x{DRAM_ADDR_LIMIT:x})"
        )
    return prog_base


def _check_timeout_ms(timeout_ms: float) -> float:
    val = float(timeout_ms)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"timeout_ms must be positive and finite (got {timeout_ms})")
    if val > 0xFFFFFFFF:
        raise ValueError(f"timeout_ms must be <= 2^32-1 (got {timeout_ms})")
    return val


def check_backend_cfg(compiled: TileConfig, backend: Any) -> None:
    """Raise ValueError if `backend` runs a TileConfig with other values than `compiled`."""
    params = [f.name for f in fields(TileConfig) if f.name != "name"]
    diff = [p for p in params if getattr(backend.cfg, p) != getattr(compiled, p)]
    if diff:
        raise ValueError(
            f"Backend config {backend.cfg.name!r} differs from compiled config "
            f"{compiled.name!r} in {', '.join(diff)}; pass the same cfg= to both"
        )


@dataclass(frozen=True)
class ExecResult:
    """Provenance-tagged execution telemetry returned by any VeltaBackend."""

    tag: str
    cycles: int
    insts: int
    dma_cycles: int = 0
    overlap_cycles: int = 0
    bank_conflicts: int = 0
    eff_dram_bw_gbs: float = 0.0
    dram_bw_util_pct: float = 0.0
    energy_mj: float = 0.0
    axi_bursts: int = 0
    axi_avg_beats: float = 0.0
    mac_cycles: int = 0
    vec_cycles: int = 0
    icache_misses: int = 0
    axi_wr_bursts: int = 0
    axi_wr_avg_beats: float = 0.0
    noc_cycles: int = 0


class VeltaBackend:
    """Minimal device abstraction shared across simulator, Verilator, and live FPGA."""

    cfg: TileConfig
    tag: str
    _dram_write_seq: int = 0

    def write_dram(self, addr: int, data: bytes) -> None:
        raise NotImplementedError

    def read_dram(self, addr: int, size: int) -> bytes:
        raise NotImplementedError

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        raise NotImplementedError

    def write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = f32_to_bf16_bytes(arr)
        self.write_dram(addr, raw)
        return len(raw)

    def read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        raw = self.read_dram(addr, int(np.prod(shape)) * 2)
        return bf16_bytes_to_f32(raw, shape)

    def write_quant(self, addr: int, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        self.write_dram(addr, raw)
        return len(raw)


class SimBackend(VeltaBackend):
    """Python TileSim backend with cycle-level timing [sim]."""

    def __init__(self, dram_mb: int = 256, cfg: TileConfig = RTL_EXACT_CFG):
        if dram_mb <= 0:
            raise ValueError(f"dram_mb must be positive (got {dram_mb})")
        self.cfg = cfg
        self.tag = "[sim]"
        self.sim = TileSim(dram_mb=dram_mb, cfg=cfg)
        self.dram_size = len(self.sim.dram)
        self.last_sim_stats = None
        self._dram_write_seq = 0

    def close(self) -> None:
        return None

    def __enter__(self) -> SimBackend:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def write_dram(self, addr: int, data: bytes) -> None:
        _check_dram_range(addr, len(data), len(self.sim.dram))
        self.sim.dram_write(addr, data)
        self._dram_write_seq += 1

    def read_dram(self, addr: int, size: int) -> bytes:
        _check_dram_range(addr, size, len(self.sim.dram))
        return bytes(self.sim.dram[addr : addr + size])

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        _check_program(program, max_insts=PROG_LEN_MAX)
        _check_dram_range(0, dram_used, len(self.sim.dram))
        st = self.sim.run(program)
        self.last_sim_stats = st
        return ExecResult(
            tag=self.tag,
            cycles=st.total_cycles,
            insts=st.insts_executed,
            dma_cycles=st.dma_busy_cycles,
            overlap_cycles=st.overlap_cycles,
            bank_conflicts=st.bank_conflicts,
            eff_dram_bw_gbs=st.eff_dram_bw_gbs,
            dram_bw_util_pct=st.dram_bw_util_pct,
            energy_mj=st.energy_mj,
            mac_cycles=st.mac_busy_cycles,
            vec_cycles=st.vec_busy_cycles,
        )


class _NativeWrapper(VeltaBackend):
    """Thin VeltaBackend wrapper delegating DRAM I/O and lifecycle to C++17 libvelta."""

    _native: Any
    dram_size: int

    @property
    def _dram_write_seq(self) -> int:
        return self._native._dram_write_seq

    def write_dram(self, addr: int, data: bytes) -> None:
        self._native.write_dram(addr, data)

    def read_dram(self, addr: int, size: int) -> bytes:
        return self._native.read_dram(addr, size)

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> Any:
        self._native.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._native.__exit__(*exc)


class VerilatorAXIBackend(_NativeWrapper):
    """Drives Vvelta_axi_top RTL via C++17 libvelta [verilator-axi4*]."""

    def __init__(
        self,
        axi_bin: str | Path | None = None,
        dram_mb: int = 128,
        cfg: TileConfig = RTL_EXACT_CFG,
        *,
        dram_mode: str = "fixed",
        clk_mhz: float = 0.0,
        timeout_ms: int = 0,
    ) -> None:
        if dram_mb <= 0:
            raise ValueError(f"dram_mb must be positive (got {dram_mb})")
        clk_val = float(clk_mhz)
        if not math.isfinite(clk_val) or clk_val < 0.0:
            raise ValueError(f"clk_mhz must be finite and non-negative (got {clk_mhz})")
        if clk_val == 0.0:
            clk_val = cfg.clock_ghz * 1000.0
        bin_path = axi_bin or os.environ.get("VELTA_VERILATOR_BIN")
        if not bin_path or not Path(bin_path).is_file():
            raise FileNotFoundError(
                f"Verilator AXI4 binary not found: {bin_path!r} "
                "(pass axi_bin=... or set VELTA_VERILATOR_BIN)"
            )
        if not os.access(bin_path, os.X_OK):
            raise PermissionError(f"Verilator AXI4 binary is not executable: {bin_path!r}")
        from velta.native import NativeBackend

        self.axi_bin = Path(bin_path)
        self._native = NativeBackend(
            kind="verilator",
            verilator_bin=self.axi_bin,
            dram_mb=dram_mb,
            cfg=cfg,
            dram_mode=dram_mode,
            clk_mhz=clk_val,
            timeout_ms=timeout_ms,
        )
        self.cfg = self._native.cfg
        self.tag = self._native.tag
        self.dram_size = self._native.dram_size

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        _check_program(program, max_insts=PROG_LEN_MAX)
        _check_dram_range(0, dram_used, self.dram_size)
        _align_prog_base(dram_used, len(program))
        return self._native.execute(program, dram_used)


class FPGAMmioBackend(_NativeWrapper):
    """Linux MMIO driver for Velta AXI4-Lite + DDR4/HBM bitstreams via C++17 libvelta [fpga].

    Maps the registers and DRAM of a Zynq/Kria UIO device (`/dev/uio0`) with a reserved
    DDR4 buffer, a PCIe XDMA BAR (`/dev/xdma0_user`), or plain files. Needs the
    commercial bitstream on a board.
    """

    def __init__(
        self,
        ctrl_path: str | Path,
        dram_path: str | Path,
        *,
        ctrl_size: int = 4096,
        dram_size: int = 64 * 1024 * 1024,
        dram_offset: int = 0,
        timeout_ms: float = 30_000.0,
        cfg: TileConfig = RTL_EXACT_CFG,
    ) -> None:
        if ctrl_size <= 0:
            raise ValueError(f"ctrl_size must be positive (got {ctrl_size})")
        if dram_size <= 0:
            raise ValueError(f"dram_size must be positive (got {dram_size})")
        if dram_offset < 0:
            raise ValueError(f"dram_offset must be non-negative (got {dram_offset})")
        eff_timeout = _check_timeout_ms(timeout_ms)
        from velta.native import NativeBackend

        self._ctrl_path = ctrl_path
        self._dram_path = dram_path
        self._ctrl_size = ctrl_size
        self._dram_offset = dram_offset
        self._timeout_ms = eff_timeout
        self._native = NativeBackend(
            kind="mmio",
            ctrl_path=ctrl_path,
            dram_path=dram_path,
            ctrl_size=ctrl_size,
            dram_size=dram_size,
            dram_offset=dram_offset,
            timeout_ms=max(1, int(math.ceil(eff_timeout))),
            cfg=cfg,
        )
        self.cfg = self._native.cfg
        self.tag = self._native.tag
        self.dram_size = self._native.dram_size

    def load_program(self, program: bytes) -> None:
        self._native.load_program(program)

    def execute(
        self, program: bytes, dram_used: int = 0, *, timeout_ms: float | None = None
    ) -> ExecResult:
        """Run a program. timeout_ms overrides the backend's timeout for this run only."""
        _check_program(program, max_insts=PROG_LEN_MAX)
        _check_dram_range(0, dram_used, self.dram_size)
        _align_prog_base(dram_used, len(program), dram_limit=self.dram_size)
        if timeout_ms is None:
            return self._native.execute(program, dram_used)
        eff_timeout = _check_timeout_ms(timeout_ms)
        new_ms = max(1, int(math.ceil(eff_timeout)))
        orig_ms = max(1, int(math.ceil(self._timeout_ms)))
        if new_ms == orig_ms:
            return self._native.execute(program, dram_used)
        self._native.set_timeout_ms(new_ms)
        try:
            return self._native.execute(program, dram_used)
        finally:
            self._native.set_timeout_ms(orig_ms)
