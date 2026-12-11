"""Unified host runtime for Velta with pluggable execution backends.

Supports three drop-in backends behind one minimal interface:
  - SimBackend          : cycle-level Python TileSim [sim]
  - VerilatorAXIBackend : Vvelta_axi_top RTL via C++17 libvelta [verilator-axi4*]
  - FPGAMmioBackend     : Linux mmap AXI4-Lite + DDR4/HBM driver via C++17 libvelta [fpga]
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from velta.sim import RTL_EXACT_CFG, TileConfig, TileSim

if TYPE_CHECKING:
    from velta.native import NativeBackend

# The longest program the hardware runs, in instructions (velta.h has the same).
PROG_LEN_MAX = 0xFFFFFF


def _check_dram_range(addr: int, size: int, limit: int, name: str = "DRAM") -> None:
    if addr < 0 or size < 0:
        raise ValueError(f"{name} range must be non-negative (got addr={addr}, size={size})")
    if addr + size > limit:
        raise MemoryError(f"{name} access [0x{addr:x}, 0x{addr + size:x}) exceeds limit ({limit} bytes)")


def _check_program(program: bytes) -> None:
    n_insts = len(program) // 16
    if len(program) == 0 or len(program) % 16 != 0:
        raise ValueError(f"Program must be non-empty and a multiple of 16 bytes (got {len(program)} bytes)")
    if n_insts > PROG_LEN_MAX:
        raise ValueError(f"Program has {n_insts} instructions, exceeding limit of {PROG_LEN_MAX}")


def check_verilator_bin(path: str | Path | None, hint: str) -> None:
    """Raise FileNotFoundError or PermissionError unless `path` is an executable file."""
    if not path:
        raise FileNotFoundError(f"No Verilator binary given ({hint})")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Verilator binary not found: {str(path)!r} ({hint})")
    if not os.access(path, os.X_OK):
        raise PermissionError(f"Verilator binary is not executable: {str(path)!r} ({hint})")


def check_backend_cfg(compiled: TileConfig, backend: Any) -> None:
    """Raise ValueError if `backend` runs a TileConfig with other values than `compiled`.

    `name` and `numerics` may differ: neither changes the program or its cycles.
    """
    params = [f.name for f in fields(TileConfig) if f.name not in ("name", "numerics")]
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
    overlap_cycles: int = 0
    bank_conflicts: int = 0
    eff_dram_bw_gbs: float = 0.0
    axi_bursts: int = 0
    axi_avg_beats: float = 0.0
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


class SimBackend(VeltaBackend):
    """Python TileSim backend with cycle-level timing [sim]."""

    def __init__(self, dram_mb: int = 256, cfg: TileConfig = RTL_EXACT_CFG):
        if dram_mb <= 0:
            raise ValueError(f"dram_mb must be positive (got {dram_mb})")
        self.cfg = cfg
        self.tag = "[sim]"
        self.sim = TileSim(dram_mb=dram_mb, cfg=cfg)
        self.dram_size = len(self.sim.dram)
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
        _check_program(program)
        _check_dram_range(0, dram_used, len(self.sim.dram))
        st = self.sim.run(program)
        return ExecResult(
            tag=self.tag, cycles=st.total_cycles, insts=st.insts_executed, overlap_cycles=st.overlap_cycles,
            bank_conflicts=st.bank_conflicts, eff_dram_bw_gbs=st.eff_dram_bw_gbs,
        )


def VerilatorAXIBackend(
    axi_bin: str | Path | None = None, dram_mb: int = 128, cfg: TileConfig = RTL_EXACT_CFG, *,
    dram_mode: str = "fixed", clk_mhz: float = 0.0, timeout_ms: int = 0,
) -> NativeBackend:
    """Drives Vvelta_axi_top RTL via C++17 libvelta [verilator-axi4*].

    axi_bin defaults to $VELTA_VERILATOR_BIN. clk_mhz=0 means cfg.clock_ghz * 1000.
    """
    from velta.native import NativeBackend

    return NativeBackend(
        "verilator", verilator_bin=axi_bin, dram_mb=dram_mb, cfg=cfg, dram_mode=dram_mode,
        clk_mhz=clk_mhz or cfg.clock_ghz * 1000, timeout_ms=timeout_ms,
    )


def FPGAMmioBackend(
    ctrl_path: str | Path, dram_path: str | Path, *, ctrl_size: int = 4096, dram_size: int = 64 * 1024 * 1024,
    dram_offset: int = 0, timeout_ms: float = 30_000, cfg: TileConfig = RTL_EXACT_CFG,
) -> NativeBackend:
    """Linux MMIO driver for Velta AXI4-Lite + DDR4/HBM bitstreams via C++17 libvelta [fpga].

    Maps the registers and DRAM of a Zynq/Kria UIO device (`/dev/uio0`) with a reserved DDR4 buffer, a PCIe XDMA BAR
    (`/dev/xdma0_user`), or plain files. Needs the commercial bitstream on a board.
    """
    from velta.native import NativeBackend

    return NativeBackend(
        "mmio", ctrl_path=ctrl_path, dram_path=dram_path, ctrl_size=ctrl_size, dram_size=dram_size,
        dram_offset=dram_offset, timeout_ms=timeout_ms, cfg=cfg,
    )
