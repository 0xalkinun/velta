"""Static + dynamic hardware sanitizer for Velta ISA programs.

Pure Python + NumPy (never imports torch). Catches bank conflicts, DRAM/SRAM OOB
(including dynamic DMA_GATHER indices), uninitialized SRAM reads, NaN/Inf writes,
misaligned addresses, invalid dimensions, and missing HALT terminators.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np

from velta.compiler import CompiledGraph, _inst_sram_ranges, verify_program_zero_bank_conflicts
from velta.isa import (
    Inst, MM_ACCUMULATE, MM_OUT_FP32, MM_SRC1_FP32, Op, PoolOp, ReduceOp,
    VEC_DST_FP32, VEC_SRC0_FP32, VEC_SRC1_FP32, VecOp, decode_program,
)
from velta.runtime import DRAM_ADDR_LIMIT, PROG_LEN_MAX
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig, TileSim

_FATAL_STATIC_KINDS = frozenset({"program_format", "missing_halt", "invalid_loop", "invalid_dim"})
_SUBOP_ENUMS: dict[Op, Any] = {
    Op.VEC_ELEMWISE: VecOp,
    Op.VEC_REDUCE: ReduceOp,
    Op.RESIZE_POOL: PoolOp,
}
_DIM_RULES: dict[Op, tuple[int, int, int]] = {
    # op -> (required_nonzero_dims, aligned_dim_idx, alignment_mod)
    Op.MATMUL_MX4: (3, 2, 32),
    Op.MATMUL_MX8: (3, 2, 32),
    Op.MATMUL_BF16: (3, -1, 1),
    Op.ROPE: (2, 1, 2),
    Op.VEC_ELEMWISE: (1, -1, 1),
    Op.SSM_STEP: (1, -1, 1),
    Op.VEC_REDUCE: (2, -1, 1),
    Op.CONV_STEP: (2, -1, 1),
    Op.RESIZE_POOL: (2, -1, 1),
}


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


def _fail_static(kind: str, pc: int, op: str, msg: str) -> SanitizerReport:
    return SanitizerReport(False, (SanitizerFinding("ERROR", kind, pc, op, msg),), True, False, 0, 0, 0, 0, 0)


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
        if inst.op == Op.LOOP:
            if inst.dim0 == 0:
                return False
            if inst.dim0 > 1:
                if inst.dst < 0 or inst.dst >= pc:
                    return False
                stack.append(inst.dst)
        stack.append(pc + 1)
    return False


def _count_nonfinite(buf: memoryview | bytes, dtype: str) -> tuple[int, int]:
    if dtype == "bf16" and len(buf) >= 2:
        bits = np.frombuffer(buf, dtype="<u2", count=len(buf) // 2)
        exp1 = (bits & 0x7F80) == 0x7F80
        if not np.any(exp1):
            return 0, 0
        mant = bits & 0x007F
        return int(np.count_nonzero(exp1 & (mant != 0))), int(np.count_nonzero(exp1 & (mant == 0)))
    if dtype == "fp32" and len(buf) >= 4:
        arr = np.frombuffer(buf, dtype="<f4", count=len(buf) // 4)
        return int(np.count_nonzero(np.isnan(arr))), int(np.count_nonzero(np.isinf(arr)))
    return 0, 0


def _check_compute_dims(inst: Inst) -> str | None:
    rule = _DIM_RULES.get(inst.op)
    if rule is None:
        return None
    n_req, align_idx, align_mod = rule
    dims = (inst.dim0, inst.dim1, inst.dim2)[:n_req]
    if any(d == 0 for d in dims) or (align_idx >= 0 and dims[align_idx] % align_mod != 0):
        req = f" and dim{align_idx}%{align_mod}==0" if align_idx >= 0 else ""
        return f"{inst.op.name} invalid dims {dims} (require >0{req})"
    return None


def _is_passed(findings: Sequence[SanitizerFinding], strict: bool) -> bool:
    return (len(findings) == 0) if strict else not any(f.severity == "ERROR" for f in findings)


def sanitize_static(
    program: bytes | list[Inst],
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    *,
    dram_bytes: int | None = None,
    strict: bool = False,
) -> SanitizerReport:
    """Statically verify program encoding, HALT reachability, bank conflicts, bounds, alignment, and dims."""
    if isinstance(program, (bytes, bytearray)):
        if len(program) == 0 or len(program) % 16 != 0:
            return _fail_static("program_format", 0, "PROGRAM", f"Program size {len(program)}B must be non-empty and multiple of 16B")
        if len(program) // 16 > PROG_LEN_MAX:
            return _fail_static("program_format", 0, "PROGRAM", f"Program has {len(program)//16} insts > PROG_LEN_MAX ({PROG_LEN_MAX})")
        try:
            insts = decode_program(program)
        except Exception as exc:
            return _fail_static("program_format", 0, "DECODE", str(exc))
    else:
        insts = list(program)
        if not insts or len(insts) > PROG_LEN_MAX:
            return _fail_static("program_format", 0, "PROGRAM", f"Instruction count {len(insts)} outside 1..{PROG_LEN_MAX}")

    findings: list[SanitizerFinding] = []
    if not _has_reachable_halt(insts):
        findings.append(SanitizerFinding("ERROR", "missing_halt", len(insts) - 1, "HALT", "No reachable HALT terminator"))

    bank_conflicts = oob_count = 0
    bad_subop_pcs: set[int] = set()
    for pc, inst in enumerate(insts):
        enum_cls = _SUBOP_ENUMS.get(inst.op)
        if enum_cls is not None:
            try:
                enum_cls(inst.subop)
            except ValueError:
                bad_subop_pcs.add(pc)
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, inst.op.name, f"Unknown {inst.op.name} subop={inst.subop}"))

    for v in verify_program_zero_bank_conflicts(insts, cfg).conflicts:
        if v.kind == "invalid_dim" and v.pc in bad_subop_pcs:
            continue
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
            findings.append(SanitizerFinding("ERROR", "dram_oob", pc, op_name, f"DRAM [0x{addr:x}, 0x{end:x}) exceeds 40-bit limit 0x{DRAM_ADDR_LIMIT:x}"))
        elif dram_bytes is not None and end > dram_bytes:
            oob_count += 1
            findings.append(SanitizerFinding("ERROR", "dram_oob", pc, op_name, f"DRAM [0x{addr:x}, 0x{end:x}) exceeds dram_bytes={dram_bytes}"))

    def _check_dma_align16(pc: int, op_name: str, dram_addr: int, sram_addr: int) -> None:
        if dram_addr % 16 != 0:
            findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"DRAM addr 0x{dram_addr:x} not 16B-aligned"))
        if sram_addr % 16 != 0:
            findings.append(SanitizerFinding("WARN", "alignment", pc, op_name, f"SRAM addr 0x{sram_addr:x} not 16B-aligned"))

    no_alias_all = (
        Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16,
        Op.RESIZE_POOL, Op.CONV_STEP, Op.SSM_STEP,
    )

    def _req_align(inst: Inst, role: str) -> int:
        op_i = inst.op
        if op_i in (Op.MATMUL_MX4, Op.MATMUL_MX8, Op.MATMUL_BF16):
            if role == "dst" and (inst.flags & (MM_OUT_FP32 | MM_ACCUMULATE)):
                return 4
            if op_i == Op.MATMUL_BF16 and role == "src1" and (inst.flags & MM_SRC1_FP32):
                return 4
        elif op_i == Op.VEC_ELEMWISE:
            if role == "dst" and (inst.flags & VEC_DST_FP32):
                return 4
            if role == "src0" and (inst.flags & VEC_SRC0_FP32):
                return 4
            if role == "src1" and (inst.flags & VEC_SRC1_FP32):
                return 4
        elif op_i == Op.SSM_STEP and role == "src1":
            return 4
        return 2

    for pc, inst in enumerate(insts):
        op, op_name = inst.op, inst.op.name
        if op in (Op.DMA_LOAD, Op.DMA_STORE):
            if inst.size == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"{op_name} zero transfer size"))
            else:
                _check_dram_span(pc, op_name, inst.dram_addr, inst.size)
            _check_dma_align16(pc, op_name, inst.dram_addr, inst.sram_addr)
        elif op == Op.DMA_LOAD_2D:
            rows, cols = (inst.size >> 12) & 0xFFF, inst.size & 0xFFF
            if rows == 0 or cols == 0:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, f"DMA_LOAD_2D zero dim rows={rows} cols={cols}"))
            else:
                _check_dram_span(pc, op_name, inst.dram_addr, (rows - 1) * inst.stride + cols)
            _check_dma_align16(pc, op_name, inst.dram_addr, inst.sram_addr)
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
                    req_a = _req_align(inst, role)
                    if nbytes > 0 and (addr % req_a != 0):
                        findings.append(
                            SanitizerFinding("ERROR", "alignment", pc, op_name, f"Compute SRAM {role} addr 0x{addr:x} misaligned (<{req_a}B)")
                        )
                alias_roles: tuple[str, ...] = ()
                if op in no_alias_all:
                    alias_roles = ("src0", "src1")
                elif op == Op.VEC_REDUCE and inst.subop == int(ReduceOp.RMSNORM):
                    alias_roles = ("src1",)
                if alias_roles:
                    dst_ranges = [(a, n) for a, n, r in ranges if r == "dst" and n > 0]
                    for s_a, s_n, role in ranges:
                        if role not in alias_roles or s_n <= 0:
                            continue
                        for d_a, d_n in dst_ranges:
                            if s_a < d_a + d_n and d_a < s_a + s_n:
                                findings.append(
                                    SanitizerFinding(
                                        "ERROR",
                                        "sram_alias",
                                        pc,
                                        op_name,
                                        f"SRAM {role} [0x{s_a:x}, 0x{s_a + s_n:x}) aliases dst [0x{d_a:x}, 0x{d_a + d_n:x})",
                                    )
                                )
            dim_err = _check_compute_dims(inst)
            if dim_err is not None:
                findings.append(SanitizerFinding("ERROR", "invalid_dim", pc, op_name, dim_err))

    return SanitizerReport(_is_passed(findings, strict), tuple(findings), True, False, bank_conflicts, 0, 0, oob_count, 0)


class DynamicSanitizer:
    """Runtime hardware sanitizer attached via `TileSim.run(..., sanitizer=dyn)`."""

    def __init__(self, cfg: TileConfig = EDGE_LPDDR5X_CFG) -> None:
        self.cfg = cfg
        self.sram_size = cfg.sram_kb * 1024
        self.sram_init = bytearray(self.sram_size)
        self.findings: list[SanitizerFinding] = []
        self._seen: set[tuple[str, str, int, str, str]] = set()
        self.bank_conflicts = self.nan_count = self.inf_count = self.oob_count = self.uninit_reads = 0

    def _add(self, severity: str, kind: str, pc: int, op: str, message: str, label: str = "") -> None:
        key = (severity, kind, pc, op, label)
        if key not in self._seen:
            self._seen.add(key)
            self.findings.append(SanitizerFinding(severity, kind, pc, op, message))

    def _check_sram(self, pc: int, op_name: str, addr: int, nbytes: int, limit: int, label: str) -> bool:
        if addr < 0 or nbytes < 0 or addr + nbytes > limit:
            self.oob_count += 1
            self._add("ERROR", "sram_oob", pc, op_name, f"{label} [0x{addr:x}, 0x{addr + nbytes:x}) > {limit}B")
            return False
        return True

    def _check_uninit(self, pc: int, op_name: str, addr: int, nbytes: int, prefix: str) -> None:
        if nbytes > 0 and 0 in self.sram_init[addr : addr + nbytes]:
            self.uninit_reads += 1
            self._add("ERROR", "uninit_sram_read", pc, op_name, f"{prefix} [0x{addr:x}, 0x{addr + nbytes:x})")

    def _check_nonfinite(self, pc: int, op_name: str, view: memoryview, dtype: str, prefix: str, label: str = "") -> None:
        n_nan, n_inf = _count_nonfinite(view, dtype)
        if n_nan or n_inf:
            self.nan_count += n_nan
            self.inf_count += n_inf
            self._add("ERROR", "nan_inf", pc, op_name, f"{prefix} (nan={n_nan}, inf={n_inf})", label=label)

    def on_dma(
        self, pc: int, op_name: str, slot: int, dram_addr: int, sram_addr: int, nbytes: int,
        is_write: bool, dram_size: int, sram_size: int, conflicts: int = 0,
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
            self._add("ERROR", "dram_oob", pc, op_name, f"Runtime DRAM OOB [0x{dram_addr:x}, 0x{dram_addr + nbytes:x}) > {dram_size}B")
            return False
        if not self._check_sram(pc, op_name, sram_addr, nbytes, sram_size, "Runtime SRAM OOB"):
            return False
        if is_write:
            self._check_uninit(pc, op_name, sram_addr, nbytes, "DMA_STORE reads uninitialized SRAM")
        elif nbytes > 0:
            self.sram_init[sram_addr : sram_addr + nbytes] = b"\x01" * nbytes
        return True

    def on_compute_read(self, pc: int, op_name: str, addr: int, nbytes: int) -> bool:
        if not self._check_sram(pc, op_name, addr, nbytes, self.sram_size, "Runtime SRAM read OOB"):
            return False
        self._check_uninit(pc, op_name, addr, nbytes, "Compute op reads uninitialized SRAM")
        return True

    def on_compute_write(
        self, pc: int, op_name: str, addr: int, nbytes: int, dtype: str, sram_view: memoryview
    ) -> bool:
        if not self._check_sram(pc, op_name, addr, nbytes, self.sram_size, "Runtime SRAM write OOB"):
            return False
        if nbytes > 0:
            self.sram_init[addr : addr + nbytes] = b"\x01" * nbytes
            self._check_nonfinite(pc, op_name, sram_view, dtype, f"Non-finite {dtype.upper()} written to SRAM 0x{addr:x}")
        return True

    def check_dram_outputs(self, dram: bytearray | bytes, output_slices: Sequence[Any]) -> None:
        dlen = len(dram)
        for item in output_slices:
            if isinstance(item, dict):
                addr, sz, dt = int(item["dram_addr"]), int(item["size"]), str(item.get("dtype", "bf16"))
                label = str(item.get("name", f"dram@0x{addr:x}"))
            elif len(item) == 3:
                addr, sz, dt, label = int(item[0]), int(item[1]), str(item[2]), f"dram@0x{int(item[0]):x}"
            else:
                label, addr, sz, dt = str(item[0]), int(item[1]), int(item[2]), str(item[3])
            if addr < 0 or sz < 0 or addr + sz > dlen:
                self.oob_count += 1
                self._add("ERROR", "dram_oob", -1, "OUTPUT", f"Output {label} [0x{addr:x}, 0x{addr + sz:x}) > {dlen}B", label=label)
                continue
            self._check_nonfinite(-1, "OUTPUT", memoryview(dram)[addr : addr + sz], dt, f"Output {label} ({dt}) has non-finite values", label=label)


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
    if not run_dynamic or any(f.severity == "ERROR" and f.kind in _FATAL_STATIC_KINDS for f in srep.findings):
        return srep

    sim = TileSim(dram_mb=0, cfg=cfg)
    sim.dram = bytearray(dram)
    dyn = DynamicSanitizer(cfg)
    sim.run(program, sanitizer=dyn)
    if output_slices:
        dyn.check_dram_outputs(sim.dram, output_slices)

    findings = list(srep.findings)
    static_seen = {(f.severity, f.kind, f.pc, f.op) for f in srep.findings}
    for f in dyn.findings:
        if (f.severity, f.kind, f.pc, f.op) not in static_seen:
            findings.append(f)

    oob_total = sum(1 for f in findings if f.kind in ("dram_oob", "sram_oob"))
    return SanitizerReport(
        passed=_is_passed(findings, strict),
        findings=tuple(findings),
        static_checked=True,
        dynamic_checked=True,
        bank_conflicts=max(srep.bank_conflicts, dyn.bank_conflicts),
        nan_count=dyn.nan_count,
        inf_count=dyn.inf_count,
        oob_count=max(oob_total, dyn.oob_count),
        uninit_reads=dyn.uninit_reads,
    )


def _to_numpy_if_tensor(val: Any) -> Any:
    if hasattr(val, "detach") and callable(val.detach):
        return val.detach().cpu().numpy()
    return val


def _graph_output_slices(cg: CompiledGraph) -> list[tuple[str, int, int, str]]:
    slices: list[tuple[str, int, int, str]] = []
    seen: set[tuple[int, int, str]] = set()
    for nm in cg.fused_graph.outputs:
        addr, shape, dt = cg.output_addrs.get(nm, cg.io_addrs[nm])
        sp = cg.fused_graph.tensors.get(nm)
        nbytes = sp.nbytes if sp is not None else int(math.prod(shape)) * (2 if dt == "bf16" else 4)
        span = (addr, nbytes, dt)
        if span not in seen:
            seen.add(span)
            slices.append((nm, addr, nbytes, dt))
    for st in cg.fused_graph.states:
        if st not in cg.io_addrs:
            continue
        addr, shape, dt = cg.io_addrs[st]
        sp = cg.fused_graph.tensors.get(st)
        nbytes = sp.nbytes if sp is not None else int(math.prod(shape)) * (2 if dt == "bf16" else 4)
        span = (addr, nbytes, dt)
        if span not in seen:
            seen.add(span)
            slices.append((st, addr, nbytes, dt))
    return slices


def sanitize_compiled(
    compiled: Any,
    inputs: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,
    *,
    cfg: TileConfig | None = None,
    run_dynamic: bool = True,
    strict: bool = False,
) -> SanitizerReport:
    """Run static + optional dynamic hardware sanitization on a CompiledGraph, CompiledKernel, or VeltaModule."""
    from velta.kernel import CompiledKernel, _pack_io_value

    if isinstance(compiled, CompiledGraph):
        if inputs is not None and not isinstance(inputs, dict):
            raise TypeError("CompiledGraph inputs must be a dict mapping tensor names to arrays")
        feed = {k: _to_numpy_if_tensor(v) for k, v in inputs.items()} if isinstance(inputs, dict) else None
        dram = compiled.initial_dram(feed)
        return sanitize_program(
            compiled.program,
            dram,
            cfg or compiled.cfg,
            output_slices=_graph_output_slices(compiled),
            run_dynamic=run_dynamic,
            strict=strict,
        )

    if isinstance(compiled, CompiledKernel):
        if inputs is not None and not isinstance(inputs, dict):
            raise TypeError("CompiledKernel inputs must be a dict mapping arg names to values")
        dram = bytearray(max(compiled.dram_used, 64))
        for addr, blob in compiled.dram_images:
            dram[addr : addr + len(blob)] = blob
        if isinstance(inputs, dict):
            unknown = [k for k in inputs if k not in compiled._inputs]
            if unknown:
                raise KeyError(f"Unexpected input(s) {unknown}; expected {list(compiled._inputs)}")
            for name, val in inputs.items():
                buf = compiled.args[name]
                _, raw = _pack_io_value(_to_numpy_if_tensor(val), buf.dtype, buf.shape, f"Input {name!r}")
                dram[buf.addr : buf.addr + len(raw)] = raw
        out_slices = [
            (nm, compiled.args[nm].addr, compiled.args[nm].nbytes, compiled.args[nm].dtype)
            for nm in compiled.outputs
        ]
        return sanitize_program(
            compiled.program,
            dram,
            cfg or compiled.cfg,
            output_slices=out_slices,
            run_dynamic=run_dynamic,
            strict=strict,
        )

    if hasattr(compiled, "compiled") and isinstance(compiled.compiled, CompiledGraph):
        cg: CompiledGraph = compiled.compiled
        feed_m: dict[str, Any] | None = None
        if isinstance(inputs, dict):
            feed_m = {k: _to_numpy_if_tensor(v) for k, v in inputs.items()}
        elif inputs is not None:
            in_names = getattr(compiled, "_input_names", ())
            seq = inputs if isinstance(inputs, (tuple, list)) else (inputs,)
            if len(seq) != len(in_names):
                raise ValueError(f"Expected {len(in_names)} input(s), got {len(seq)}")
            feed_m = {nm: _to_numpy_if_tensor(t) for nm, t in zip(in_names, seq)}
        return sanitize_compiled(cg, feed_m, cfg=cfg, run_dynamic=run_dynamic, strict=strict)

    raise TypeError(f"Unsupported object for sanitize_compiled: {type(compiled).__name__}")
