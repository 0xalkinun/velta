"""Static + dynamic hardware sanitizer for Velta ISA programs.

Pure Python + NumPy (never imports torch). Catches bank conflicts, DRAM/SRAM OOB
(including dynamic DMA_GATHER indices), uninitialized SRAM reads, NaN/Inf writes,
misaligned addresses, invalid dimensions, and missing HALT terminators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from velta.compiler import _inst_sram_ranges, verify_program_zero_bank_conflicts
from velta.isa import DMA_OPS, Inst, Op, PoolOp, ReduceOp, VecOp, decode_program
from velta.runtime import DRAM_ADDR_LIMIT, PROG_LEN_MAX
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig, TileSim

_FATAL_STATIC_KINDS = frozenset({"program_format", "missing_halt", "invalid_loop", "invalid_dim"})


@dataclass(frozen=True)
class SanitizerFinding:
    """Single static or dynamic hardware violation or warning."""

    severity: str  # "ERROR" | "WARN"
    kind: str
    pc: int
    op: str
    message: str


@dataclass(frozen=True)
class SanitizerReport:
    """Unified static + dynamic hardware sanitizer report."""

    passed: bool
    findings: tuple[SanitizerFinding, ...]
    static_checked: bool
    dynamic_checked: bool
    bank_conflicts: int
    nan_count: int
    inf_count: int
    oob_count: int
    uninit_reads: int

    def format_report(self, max_findings: int = 25) -> str:
        n_err = sum(1 for f in self.findings if f.severity == "ERROR")
        n_warn = sum(1 for f in self.findings if f.severity == "WARN")
        status = "PASS" if self.passed else "FAIL"
        modes = "+".join(m for m, ok in (("static", self.static_checked), ("dynamic", self.dynamic_checked)) if ok)
        lines = [
            f"Velta Sanitizer [{modes or 'none'}]: {status} "
            f"(errors={n_err}, warns={n_warn}, bank_conflicts={self.bank_conflicts}, "
            f"oob={self.oob_count}, uninit_reads={self.uninit_reads}, nan={self.nan_count}, inf={self.inf_count})"
        ]
        for f in self.findings[:max_findings]:
            lines.append(f"  [{f.severity}] pc={f.pc} {f.op} ({f.kind}): {f.message}")
        if len(self.findings) > max_findings:
            lines.append(f"  ... ({len(self.findings) - max_findings} more findings)")
        return "\n".join(lines)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise RuntimeError(self.format_report())


def _has_reachable_halt(insts: Sequence[Inst]) -> bool:
    if not insts:
        return False
    visited: set[int] = set()
    stack = [0]
    while stack:
        pc = stack.pop()
        if pc in visited or not (0 <= pc < len(insts)):
            continue
        visited.add(pc)
        inst = insts[pc]
        if inst.op == Op.HALT:
            return True
        if inst.op == Op.LOOP and inst.dim0 > 1 and 0 <= inst.dst < pc:
            stack.append(inst.dst)
        stack.append(pc + 1)
    return False


def _count_bf16_nonfinite(buf: memoryview | bytes) -> tuple[int, int]:
    if len(buf) < 2:
        return 0, 0
    bits = np.frombuffer(buf, dtype="<u2", count=len(buf) // 2)
    exp1 = (bits & 0x7F80) == 0x7F80
    if not np.any(exp1):
        return 0, 0
    mant = bits & 0x007F
    return int(np.count_nonzero(exp1 & (mant != 0))), int(np.count_nonzero(exp1 & (mant == 0)))


def _count_fp32_nonfinite(buf: memoryview | bytes) -> tuple[int, int]:
    if len(buf) < 4:
        return 0, 0
    arr = np.frombuffer(buf, dtype="<f4", count=len(buf) // 4)
    return int(np.count_nonzero(np.isnan(arr))), int(np.count_nonzero(np.isinf(arr)))


def sanitize_static(
    program: bytes | list[Inst],
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    *,
    dram_bytes: int | None = None,
    strict: bool = False,
) -> SanitizerReport:
    """Statically verify program encoding, HALT reachability, bank conflicts, bounds, alignment, and dims."""
    findings: list[SanitizerFinding] = []
    if isinstance(program, (bytes, bytearray)):
        if len(program) == 0 or len(program) % 16 != 0:
            findings.append(SanitizerFinding("ERROR", "program_format", 0, "PROGRAM",
                                             f"Program size {len(program)}B must be non-empty and multiple of 16B"))
            return SanitizerReport(False, tuple(findings), True, False, 0, 0, 0, 0, 0)
        if len(program) // 16 > PROG_LEN_MAX:
            findings.append(SanitizerFinding("ERROR", "program_format", 0, "PROGRAM",
                                             f"Program has {len(program)//16} insts > PROG_LEN_MAX ({PROG_LEN_MAX})"))
            return SanitizerReport(False, tuple(findings), True, False, 0, 0, 0, 0, 0)
        try:
            insts = decode_program(program)
        except Exception as exc:
            findings.append(SanitizerFinding("ERROR", "program_format", 0, "DECODE", str(exc)))
            return SanitizerReport(False, tuple(findings), True, False, 0, 0, 0, 0, 0)
    else:
        insts = list(program)
        if not insts or len(insts) > PROG_LEN_MAX:
            findings.append(SanitizerFinding("ERROR", "program_format", 0, "PROGRAM",
                                             f"Instruction count {len(insts)} outside 1..{PROG_LEN_MAX}"))
            return SanitizerReport(False, tuple(findings), True, False, 0, 0, 0, 0, 0)

    if not _has_reachable_halt(insts):
        findings.append(SanitizerFinding("ERROR", "missing_halt", len(insts) - 1, "HALT", "No reachable HALT terminator"))

    bank_conflicts = 0
    oob_count = 0
    subop_bad = False
    for pc, inst in enumerate(insts):
        try:
            if inst.op == Op.VEC_ELEMWISE:
                VecOp(inst.subop)
            elif inst.op == Op.VEC_REDUCE:
                ReduceOp(inst.subop)
            elif inst.op == Op.RESIZE_POOL:
                PoolOp(inst.subop)
        except ValueError:
            subop_bad = True
            findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, inst.op.name, f"Unknown {inst.op.name} subop={inst.subop}"))

    if not subop_bad:
        proof = verify_program_zero_bank_conflicts(insts, cfg)
        for v in proof.conflicts:
            if v.kind in ("dma_vs_comp", "comp_vs_dma"):
                bank_conflicts += 1
                findings.append(SanitizerFinding("ERROR", "bank_conflict", v.pc, v.op, v.detail))
            elif v.kind == "sram_oob":
                oob_count += 1
                findings.append(SanitizerFinding("ERROR", "sram_oob", v.pc, v.op, v.detail))
            else:
                findings.append(SanitizerFinding("ERROR", v.kind, v.pc, v.op, v.detail))

    def _check_dram_span(pc: int, op_name: str, addr: int, span: int) -> None:
        nonlocal oob_count
        end = addr + span
        if addr < 0 or span < 0 or end > DRAM_ADDR_LIMIT:
            oob_count += 1
            findings.append(SanitizerFinding("ERROR", "dram_oob", pc, op_name,
                                             f"DRAM [0x{addr:x}, 0x{end:x}) exceeds 40-bit limit 0x{DRAM_ADDR_LIMIT:x}"))
        elif dram_bytes is not None and end > dram_bytes:
            oob_count += 1
            findings.append(SanitizerFinding("ERROR", "dram_oob", pc, op_name,
                                             f"DRAM [0x{addr:x}, 0x{end:x}) exceeds dram_bytes={dram_bytes}"))

    for pc, inst in enumerate(insts):
        op = inst.op
        op_name = op.name
        if op in (Op.DMA_LOAD, Op.DMA_STORE):
            _check_dram_span(pc, op_name, inst.dram_addr, inst.size)
            if inst.dram_addr % 16 != 0:
                findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"DRAM addr 0x{inst.dram_addr:x} not 16B-aligned"))
            if inst.sram_addr % 16 != 0:
                findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"SRAM addr 0x{inst.sram_addr:x} not 16B-aligned"))
        elif op == Op.DMA_LOAD_2D:
            rows, cols = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
            if rows == 0 or cols == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"DMA_LOAD_2D zero dim rows={rows} cols={cols}"))
            else:
                span = (rows - 1) * inst.stride + cols
                _check_dram_span(pc, op_name, inst.dram_addr, span)
            if inst.dram_addr % 16 != 0:
                findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"DRAM addr 0x{inst.dram_addr:x} not 16B-aligned"))
            if inst.sram_addr % 16 != 0:
                findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"SRAM addr 0x{inst.sram_addr:x} not 16B-aligned"))
        elif op == Op.DMA_GATHER:
            n_idx, row_b = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
            if n_idx == 0 or row_b == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"DMA_GATHER zero dim n_idx={n_idx} row_bytes={row_b}"))
            else:
                _check_dram_span(pc, op_name, inst.dram_addr, row_b)
            if inst.stride % 4 != 0:
                findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"DMA_GATHER index SRAM addr 0x{inst.stride:x} not 4B-aligned"))
        elif op not in (Op.WAIT, Op.LOOP, Op.HALT):
            try:
                is_dma, ranges = _inst_sram_ranges(inst)
            except ValueError:
                is_dma, ranges = False, []
            if not is_dma:
                for addr, nbytes, role in ranges:
                    if nbytes > 0 and (addr % 2 != 0):
                        findings.append(SanitizerFinding("ERROR", "alignment", pc, op_name,
                                                         f"Compute SRAM {role} addr 0x{addr:x} misaligned (<2B)"))
            if op in (Op.MATMUL_MX4, Op.MATMUL_MX8):
                if inst.dim0 == 0 or inst.dim1 == 0 or inst.dim2 == 0 or (inst.dim2 % 32 != 0):
                    findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name,
                                                     f"Quantized MATMUL dims M={inst.dim0} N={inst.dim1} K={inst.dim2} require K%32==0 and >0"))
            elif op == Op.MATMUL_BF16:
                if inst.dim0 == 0 or inst.dim1 == 0 or inst.dim2 == 0:
                    findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"MATMUL_BF16 zero dim ({inst.dim0},{inst.dim1},{inst.dim2})"))
            elif op == Op.ROPE:
                if inst.dim0 == 0 or inst.dim1 == 0 or (inst.dim1 % 2 != 0):
                    findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name,
                                                     f"ROPE dims n_heads={inst.dim0} head_dim={inst.dim1} require even head_dim>0"))
            elif op == Op.VEC_ELEMWISE and inst.dim0 == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, "VEC_ELEMWISE dim0==0"))
            elif op == Op.VEC_REDUCE and (inst.dim0 == 0 or inst.dim1 == 0):
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"VEC_REDUCE zero dim ({inst.dim0},{inst.dim1})"))
            elif op == Op.CONV_STEP and (inst.dim0 == 0 or inst.dim1 == 0):
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"CONV_STEP zero dim ({inst.dim0},{inst.dim1})"))
            elif op == Op.SSM_STEP and inst.dim0 == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, "SSM_STEP dim0==0"))
            elif op == Op.RESIZE_POOL and (inst.dim0 == 0 or inst.dim1 == 0):
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"RESIZE_POOL zero dim ({inst.dim0},{inst.dim1})"))

    passed = (len(findings) == 0) if strict else not any(f.severity == "ERROR" for f in findings)
    return SanitizerReport(passed, tuple(findings), True, False, bank_conflicts, 0, 0, oob_count, 0)


class DynamicSanitizer:
    """Runtime hardware sanitizer attached via `TileSim.run(..., sanitizer=dyn)`."""

    def __init__(self, cfg: TileConfig = EDGE_LPDDR5X_CFG) -> None:
        self.cfg = cfg
        self.sram_size = cfg.sram_kb * 1024
        self.sram_init = bytearray(self.sram_size)
        self.findings: list[SanitizerFinding] = []
        self._seen: set[tuple[str, str, int, str]] = set()
        self.bank_conflicts = 0
        self.nan_count = 0
        self.inf_count = 0
        self.oob_count = 0
        self.uninit_reads = 0

    def _add(self, severity: str, kind: str, pc: int, op: str, message: str) -> None:
        key = (severity, kind, pc, op)
        if key not in self._seen:
            self._seen.add(key)
            self.findings.append(SanitizerFinding(severity, kind, pc, op, message))

    def on_dma(
        self,
        pc: int,
        op_name: str,
        slot: int,
        dram_addr: int,
        sram_addr: int,
        nbytes: int,
        is_write: bool,
        dram_size: int,
        sram_size: int,
        conflicts: int = 0,
    ) -> bool:
        if conflicts > 0:
            self.bank_conflicts += conflicts
            self._add(
                "ERROR", "bank_conflict", pc, op_name,
                f"Runtime bank conflict with DMA slot {slot} on SRAM [0x{sram_addr:x}, 0x{sram_addr + nbytes:x})",
            )
            return True
        if dram_addr < 0 or nbytes < 0 or dram_addr + nbytes > dram_size or dram_addr + nbytes > DRAM_ADDR_LIMIT:
            self.oob_count += 1
            self._add(
                "ERROR", "dram_oob", pc, op_name,
                f"Runtime DRAM OOB [0x{dram_addr:x}, 0x{dram_addr + nbytes:x}) > {dram_size}B",
            )
            return False
        if sram_addr < 0 or nbytes < 0 or sram_addr + nbytes > sram_size:
            self.oob_count += 1
            self._add(
                "ERROR", "sram_oob", pc, op_name,
                f"Runtime SRAM OOB [0x{sram_addr:x}, 0x{sram_addr + nbytes:x}) > {sram_size}B",
            )
            return False
        if is_write:
            if nbytes > 0 and 0 in self.sram_init[sram_addr : sram_addr + nbytes]:
                self.uninit_reads += 1
                self._add(
                    "ERROR", "uninit_sram_read", pc, op_name,
                    f"DMA_STORE reads uninitialized SRAM [0x{sram_addr:x}, 0x{sram_addr + nbytes:x})",
                )
        elif nbytes > 0:
            self.sram_init[sram_addr : sram_addr + nbytes] = b"\x01" * nbytes
        return True

    def on_compute_read(self, pc: int, op_name: str, addr: int, nbytes: int) -> bool:
        if addr < 0 or nbytes < 0 or addr + nbytes > self.sram_size:
            self.oob_count += 1
            self._add(
                "ERROR", "sram_oob", pc, op_name,
                f"Runtime SRAM read OOB [0x{addr:x}, 0x{addr + nbytes:x}) > {self.sram_size}B",
            )
            return False
        if nbytes > 0 and 0 in self.sram_init[addr : addr + nbytes]:
            self.uninit_reads += 1
            self._add(
                "ERROR", "uninit_sram_read", pc, op_name,
                f"Compute op reads uninitialized SRAM [0x{addr:x}, 0x{addr + nbytes:x})",
            )
        return True

    def on_compute_write(
        self, pc: int, op_name: str, addr: int, nbytes: int, dtype: str, sram_view: memoryview
    ) -> bool:
        if addr < 0 or nbytes < 0 or addr + nbytes > self.sram_size:
            self.oob_count += 1
            self._add(
                "ERROR", "sram_oob", pc, op_name,
                f"Runtime SRAM write OOB [0x{addr:x}, 0x{addr + nbytes:x}) > {self.sram_size}B",
            )
            return False
        if nbytes > 0:
            self.sram_init[addr : addr + nbytes] = b"\x01" * nbytes
            if dtype == "bf16":
                n_nan, n_inf = _count_bf16_nonfinite(sram_view)
            elif dtype == "fp32":
                n_nan, n_inf = _count_fp32_nonfinite(sram_view)
            else:
                n_nan, n_inf = 0, 0
            if n_nan or n_inf:
                self.nan_count += n_nan
                self.inf_count += n_inf
                self._add(
                    "ERROR", "nan_inf", pc, op_name,
                    f"Non-finite {dtype.upper()} written to SRAM 0x{addr:x} (nan={n_nan}, inf={n_inf})",
                )
        return True

    def check_dram_outputs(self, dram: bytearray | bytes, output_slices: Sequence[Any]) -> None:
        dlen = len(dram)
        for item in output_slices:
            if isinstance(item, dict):
                addr, sz, dt = int(item["dram_addr"]), int(item["size"]), str(item.get("dtype", "bf16"))
                label = str(item.get("name", f"dram@0x{addr:x}"))
            elif len(item) == 3:
                addr, sz, dt = int(item[0]), int(item[1]), str(item[2])
                label = f"dram@0x{addr:x}"
            else:
                label, addr, sz, dt = str(item[0]), int(item[1]), int(item[2]), str(item[3])
            if addr < 0 or sz < 0 or addr + sz > dlen:
                self.oob_count += 1
                self._add("ERROR", "dram_oob", -1, "OUTPUT", f"Output {label} [0x{addr:x}, 0x{addr + sz:x}) > {dlen}B")
                continue
            view = memoryview(dram)[addr : addr + sz]
            n_nan, n_inf = _count_bf16_nonfinite(view) if dt == "bf16" else (_count_fp32_nonfinite(view) if dt == "fp32" else (0, 0))
            if n_nan or n_inf:
                self.nan_count += n_nan
                self.inf_count += n_inf
                self._add("ERROR", "nan_inf", -1, "OUTPUT", f"Output {label} ({dt}) has nan={n_nan}, inf={n_inf}")


def sanitize_program(
    program: bytes | list[Inst],
    dram: bytearray | bytes,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    *,
    output_slices: Sequence[Any] = (),
    run_dynamic: bool = True,
    strict: bool = False,
) -> SanitizerReport:
    """Run static + dynamic hardware sanitization and return unified SanitizerReport."""
    srep = sanitize_static(program, cfg, dram_bytes=len(dram), strict=strict)
    has_fatal = any(f.severity == "ERROR" and f.kind in _FATAL_STATIC_KINDS for f in srep.findings)
    if not run_dynamic or has_fatal:
        return srep

    sim = TileSim(dram_mb=0, cfg=cfg)
    sim.dram = bytearray(dram)
    dyn = DynamicSanitizer(cfg)
    sim.run(program, sanitizer=dyn)
    if output_slices:
        dyn.check_dram_outputs(sim.dram, output_slices)

    findings = list(srep.findings)
    seen = {(f.severity, f.kind, f.pc, f.op) for f in findings}
    for f in dyn.findings:
        key = (f.severity, f.kind, f.pc, f.op)
        if key not in seen:
            seen.add(key)
            findings.append(f)

    oob_total = sum(1 for f in findings if f.kind in ("dram_oob", "sram_oob"))
    passed = (len(findings) == 0) if strict else not any(f.severity == "ERROR" for f in findings)
    return SanitizerReport(
        passed=passed,
        findings=tuple(findings),
        static_checked=True,
        dynamic_checked=True,
        bank_conflicts=max(srep.bank_conflicts, dyn.bank_conflicts),
        nan_count=dyn.nan_count,
        inf_count=dyn.inf_count,
        oob_count=max(oob_total, dyn.oob_count),
        uninit_reads=dyn.uninit_reads,
    )
