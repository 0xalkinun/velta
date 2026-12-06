"""Unified host runtime for Velta with pluggable execution backends.

Supports three drop-in backends behind one minimal interface:
  - SimBackend          : cycle-accurate Python TileSim [sim]
  - VerilatorAXIBackend : live Vvelta_axi_top RTL over AXI4-Lite + 1KB AXI4-MM [verilator-axi4]
  - FPGAMmioBackend     : Linux mmap AXI4-Lite + DDR4/HBM driver for Zynq/Kria/Alveo [fpga]
"""

from __future__ import annotations

from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import numpy as np

from velta.quant import QuantTensor, bf16_bits_to_fp32, fp32_to_bf16_bits, pack_blocks
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, TileConfig, TileSim

# Frozen AXI4-Lite register map (matches velta_axi_top hardware interface)
REG_CTRL           = 0x00
REG_STATUS         = 0x04
REG_CYCLE_COUNT    = 0x08
REG_INST_COUNT     = 0x0C
REG_DMA_BUSY_CYC   = 0x10
REG_MAC_BUSY_CYC   = 0x14
REG_VEC_BUSY_CYC   = 0x18
REG_OVERLAP_CYC    = 0x1C
REG_BANK_CONFLICTS = 0x20
REG_AXI_RD_BEATS   = 0x24
REG_AXI_RD_BURSTS  = 0x28
REG_IMEM_WR_PC     = 0x30
REG_IMEM_W0        = 0x34
REG_IMEM_W1        = 0x38
REG_IMEM_W2        = 0x3C
REG_IMEM_W3        = 0x40
REG_PROG_BASE_LO   = 0x44
REG_PROG_BASE_HI   = 0x48
REG_PROG_LEN       = 0x4C
REG_ICACHE_MISSES  = 0x50
REG_AXI_WR_BEATS   = 0x54
REG_AXI_WR_BURSTS  = 0x58

# Hardware address & program capacity limits (match velta_axi_top hardware interface)
IMEM_MAX_INSTS = 4096
PROG_LEN_MAX = 0xFFFFFF
DRAM_ADDR_LIMIT = 1 << 40


def _check_dram_range(addr: int, size: int, limit: int, name: str = "DRAM") -> None:
    if addr < 0 or size < 0:
        raise ValueError(f"{name} range must be non-negative (got addr={addr}, size={size})")
    if addr + size > limit:
        raise MemoryError(f"{name} access [0x{addr:x}, 0x{addr + size:x}) exceeds limit ({limit} bytes)")


def _check_program(program: bytes, *, max_insts: int = PROG_LEN_MAX) -> int:
    if len(program) == 0 or len(program) % 16 != 0:
        raise ValueError(f"Program must be non-empty and a multiple of 16 bytes (got {len(program)} bytes)")
    n_insts = len(program) // 16
    if n_insts > max_insts:
        raise ValueError(f"Program has {n_insts} instructions, exceeding limit of {max_insts}")
    return n_insts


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


class VeltaBackend:
    """Minimal device abstraction shared across simulator, Verilator, and live FPGA."""

    cfg: TileConfig
    tag: str

    def write_dram(self, addr: int, data: bytes) -> None:
        raise NotImplementedError

    def read_dram(self, addr: int, size: int) -> bytes:
        raise NotImplementedError

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        raise NotImplementedError

    def write_bf16(self, addr: int, arr: np.ndarray) -> int:
        raw = np.ascontiguousarray(fp32_to_bf16_bits(arr), dtype="<u2").tobytes()
        self.write_dram(addr, raw)
        return len(raw)

    def read_bf16(self, addr: int, shape: tuple[int, ...]) -> np.ndarray:
        nbytes = int(np.prod(shape)) * 2
        raw = self.read_dram(addr, nbytes)
        bits = np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
        return bf16_bits_to_fp32(bits)

    def write_quant(self, addr: int, q: QuantTensor) -> int:
        raw = pack_blocks(q)
        self.write_dram(addr, raw)
        return len(raw)


class SimBackend(VeltaBackend):
    """Cycle-accurate Python TileSim backend [sim]."""

    def __init__(self, dram_mb: int = 256, cfg: TileConfig = EDGE_LPDDR5X_CFG):
        if dram_mb <= 0:
            raise ValueError(f"dram_mb must be positive (got {dram_mb})")
        self.cfg = cfg
        self.tag = "[sim]"
        self.sim = TileSim(dram_mb=dram_mb, cfg=cfg)
        self.last_sim_stats = None

    def write_dram(self, addr: int, data: bytes) -> None:
        _check_dram_range(addr, len(data), len(self.sim.dram))
        self.sim.dram_write(addr, data)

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


class VerilatorAXIBackend(VeltaBackend):
    """Drives a compiled AXI4-Lite + 1KB AXI4-MM Vvelta_axi_top Verilator binary [verilator-axi4]."""

    _TELEM_RE = re.compile(
        r"cycles=(\d+)\s+insts=(\d+)\s+dma_cyc=(\d+)\s+overlap=(\d+)\s+"
        r"bursts=(\d+)\s+avg_beats=([\d.]+)\s+bank_conflicts=(\d+)"
    )
    _ICACHE_RE = re.compile(r"\bicache_misses=(\d+)")
    _WR_RE = re.compile(r"\bwr_bursts=(\d+)\s+avg_wr_beats=([\d.]+)")

    def __init__(
        self,
        axi_bin: str | Path | None = None,
        *,
        dram_mb: int = 128,
        cfg: TileConfig = FPGA_DDR4_CFG,
    ):
        if dram_mb <= 0:
            raise ValueError(f"dram_mb must be positive (got {dram_mb})")
        self.cfg = cfg
        self.tag = "[verilator-axi4]"
        bin_path = axi_bin or os.environ.get("VELTA_VERILATOR_BIN")
        if not bin_path:
            raise FileNotFoundError(
                "Verilator AXI4 binary not specified: pass axi_bin=... or set VELTA_VERILATOR_BIN"
            )
        self.axi_bin = Path(bin_path)
        if not self.axi_bin.is_file():
            raise FileNotFoundError(
                f"Verilator AXI4 binary not found: {self.axi_bin} (pass axi_bin=... or set VELTA_VERILATOR_BIN)"
            )
        self.dram = bytearray(dram_mb * 1024 * 1024)

    def write_dram(self, addr: int, data: bytes) -> None:
        _check_dram_range(addr, len(data), len(self.dram))
        self.dram[addr : addr + len(data)] = data

    def read_dram(self, addr: int, size: int) -> bytes:
        _check_dram_range(addr, size, len(self.dram))
        return bytes(self.dram[addr : addr + size])

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        _check_program(program, max_insts=PROG_LEN_MAX)
        _check_dram_range(0, dram_used, len(self.dram))
        prog_base = (dram_used + 63) & ~63
        if prog_base + len(program) > DRAM_ADDR_LIMIT:
            raise ValueError(
                f"Program end 0x{prog_base + len(program):x} exceeds 40-bit DRAM address limit (0x{DRAM_ADDR_LIMIT:x})"
            )
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "program.vbin").write_bytes(program)
            (tdir / "dram_init.bin").write_bytes(self.dram[:dram_used])
            res = subprocess.run([str(self.axi_bin), td], capture_output=True, text=True, check=True)
            out_dram = (tdir / "dram_rtl.bin").read_bytes()
            self.dram[: len(out_dram)] = out_dram
            m = self._TELEM_RE.search(res.stdout)
            if not m:
                raise RuntimeError(f"Unexpected Verilator AXI4 output: {res.stdout!r}")
            cyc, insts, dma_c, ov, bursts, avg_b, bc = (
                int(m.group(1)), int(m.group(2)), int(m.group(3)),
                int(m.group(4)), int(m.group(5)), float(m.group(6)), int(m.group(7)),
            )
            m_ic = self._ICACHE_RE.search(res.stdout)
            m_wr = self._WR_RE.search(res.stdout)
            ic_misses = int(m_ic.group(1)) if m_ic else 0
            wr_bursts = int(m_wr.group(1)) if m_wr else 0
            wr_avg_b = float(m_wr.group(2)) if m_wr else 0.0
            return ExecResult(
                tag=self.tag,
                cycles=cyc,
                insts=insts,
                dma_cycles=dma_c,
                overlap_cycles=ov,
                bank_conflicts=bc,
                axi_bursts=bursts,
                axi_avg_beats=avg_b,
                icache_misses=ic_misses,
                axi_wr_bursts=wr_bursts,
                axi_wr_avg_beats=wr_avg_b,
            )


class FPGAMmioBackend(VeltaBackend):
    """Production Linux MMIO driver for Velta AXI4-Lite + DDR4/HBM FPGA bitstreams [fpga].

    Works out-of-the-box with Zynq/Kria UIO (`/dev/uio0`) + reserved DDR4 buffer or
    PCIe XDMA BAR (`/dev/xdma0_user`), plus mmap-backed files for host unit tests.
    """

    def __init__(
        self,
        ctrl_path: str | Path,
        dram_path: str | Path,
        *,
        ctrl_size: int = 4096,
        dram_size: int = 64 * 1024 * 1024,
        dram_offset: int = 0,
        cfg: TileConfig = FPGA_DDR4_CFG,
    ):
        if ctrl_size <= 0:
            raise ValueError(f"ctrl_size must be positive (got {ctrl_size})")
        if dram_size <= 0:
            raise ValueError(f"dram_size must be positive (got {dram_size})")
        if dram_offset < 0:
            raise ValueError(f"dram_offset must be non-negative (got {dram_offset})")
        self.cfg = cfg
        self.tag = "[fpga]"
        self._ctrl_size = ctrl_size
        self._dram_size = dram_size
        ctrl_fd = dram_fd = -1
        ctrl_mm = dram_mm = None
        try:
            ctrl_fd = os.open(str(ctrl_path), os.O_RDWR | os.O_SYNC)
            dram_fd = os.open(str(dram_path), os.O_RDWR | os.O_SYNC)
            ctrl_mm = mmap.mmap(ctrl_fd, ctrl_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            dram_mm = mmap.mmap(
                dram_fd, dram_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=dram_offset
            )
        except Exception:
            if dram_mm is not None:
                dram_mm.close()
            if ctrl_mm is not None:
                ctrl_mm.close()
            if dram_fd >= 0:
                os.close(dram_fd)
            if ctrl_fd >= 0:
                os.close(ctrl_fd)
            raise
        self._ctrl_fd = ctrl_fd
        self._dram_fd = dram_fd
        self._ctrl_mm = ctrl_mm
        self._dram_mm = dram_mm

    def close(self) -> None:
        self._ctrl_mm.close()
        self._dram_mm.close()
        os.close(self._ctrl_fd)
        os.close(self._dram_fd)

    def _check_reg_offset(self, off: int) -> None:
        if off < 0 or off % 4 != 0:
            raise ValueError(f"Register offset must be non-negative and 4-byte aligned (got {off})")
        if off + 4 > self._ctrl_size:
            raise IndexError(f"Register offset 0x{off:x} out of BAR range ({self._ctrl_size} bytes)")

    def _reg_w(self, off: int, val: int) -> None:
        self._check_reg_offset(off)
        self._ctrl_mm[off : off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

    def _reg_r(self, off: int) -> int:
        self._check_reg_offset(off)
        return struct.unpack("<I", self._ctrl_mm[off : off + 4])[0]

    def write_dram(self, addr: int, data: bytes) -> None:
        _check_dram_range(addr, len(data), self._dram_size)
        self._dram_mm[addr : addr + len(data)] = data

    def read_dram(self, addr: int, size: int) -> bytes:
        _check_dram_range(addr, size, self._dram_size)
        return bytes(self._dram_mm[addr : addr + size])

    def load_program(self, program: bytes) -> None:
        _check_program(program, max_insts=IMEM_MAX_INSTS)
        self._reg_w(REG_PROG_LEN, 0)
        self._reg_w(REG_IMEM_WR_PC, 0)
        for i in range(0, len(program), 16):
            w0, w1, w2, w3 = struct.unpack("<IIII", program[i : i + 16])
            self._reg_w(REG_IMEM_W0, w0)
            self._reg_w(REG_IMEM_W1, w1)
            self._reg_w(REG_IMEM_W2, w2)
            self._reg_w(REG_IMEM_W3, w3)

    def execute(self, program: bytes, dram_used: int) -> ExecResult:
        n_insts = _check_program(program, max_insts=PROG_LEN_MAX)
        _check_dram_range(0, dram_used, self._dram_size)
        prog_base = (dram_used + 63) & ~63
        if prog_base + len(program) > self._dram_size:
            raise MemoryError(
                f"Program ({len(program)} bytes at 0x{prog_base:x}) exceeds mapped DRAM size ({self._dram_size} bytes)"
            )
        if prog_base + len(program) > DRAM_ADDR_LIMIT:
            raise ValueError(
                f"Program end 0x{prog_base + len(program):x} exceeds 40-bit DRAM address limit (0x{DRAM_ADDR_LIMIT:x})"
            )
        self.write_dram(prog_base, program)
        self._reg_w(REG_CTRL, 0x2)  # soft reset tile
        self._reg_w(REG_PROG_BASE_LO, prog_base & 0xFFFFFFFF)
        self._reg_w(REG_PROG_BASE_HI, (prog_base >> 32) & 0xFF)
        self._reg_w(REG_PROG_LEN, n_insts)
        self._reg_w(REG_CTRL, 0x1)  # start pulse
        while (self._reg_r(REG_STATUS) & 0x1) == 0:
            pass
        cyc = self._reg_r(REG_CYCLE_COUNT)
        insts = self._reg_r(REG_INST_COUNT)
        dma_c = self._reg_r(REG_DMA_BUSY_CYC)
        mac_c = self._reg_r(REG_MAC_BUSY_CYC)
        vec_c = self._reg_r(REG_VEC_BUSY_CYC)
        ov = self._reg_r(REG_OVERLAP_CYC)
        bc = self._reg_r(REG_BANK_CONFLICTS)
        beats = self._reg_r(REG_AXI_RD_BEATS)
        bursts = self._reg_r(REG_AXI_RD_BURSTS)
        ic_misses = self._reg_r(REG_ICACHE_MISSES)
        wr_beats = self._reg_r(REG_AXI_WR_BEATS)
        wr_bursts = self._reg_r(REG_AXI_WR_BURSTS)
        return ExecResult(
            tag=self.tag,
            cycles=cyc,
            insts=insts,
            dma_cycles=dma_c,
            overlap_cycles=ov,
            bank_conflicts=bc,
            axi_bursts=bursts,
            axi_avg_beats=(beats / bursts) if bursts else 0.0,
            mac_cycles=mac_c,
            vec_cycles=vec_c,
            icache_misses=ic_misses,
            axi_wr_bursts=wr_bursts,
            axi_wr_avg_beats=(wr_beats / wr_bursts) if wr_bursts else 0.0,
        )
