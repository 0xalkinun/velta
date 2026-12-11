"""Velta minimal @velta.kernel eDSL directly over the 8-opcode ISA."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from velta.compiler import (
    BankProof, _align, _check_backend_cfg, _pack_arr, _unpack_arr, verify_zero_bank_conflicts,
)
from velta.ir import DTYPES
from velta.isa import (
    AluOp, Bcast, GemmFlag, GemmFmt, Inst, ReduceOp, SfuOp, VecFlag, alu, dma_gather,
    dma_load, dma_load_2d, dma_store, dma_store_2d, encode_program, gemm, halt, loop,
    reduce, sfu, wait_all, wait_comp, wait_dma,
)
from velta.quant import FORMATS, QuantTensor, pack_blocks, tensor_nbytes
from velta.runtime import ExecResult, VeltaBackend
from velta.sim import RTL_EXACT_CFG, TileConfig

_ALU_OPS = {op.name.lower(): op for op in AluOp}
_SFU_OPS = {op.name.lower(): op for op in SfuOp}
_RED_OPS = {op.name.lower(): op for op in ReduceOp}
_BCASTS = {b.name.lower(): b for b in Bcast}
_FMTS = {"mx4": GemmFmt.MX4, "mx8": GemmFmt.MX8, "bf16": GemmFmt.BF16}


def _check_pos_shape(shape: tuple[int, ...], label: str) -> tuple[int, ...]:
    sh = tuple(int(d) for d in shape)
    if not sh or any(d <= 0 for d in sh):
        raise ValueError(f"{label} shape must be non-empty positive ints, got {shape}")
    return sh


@dataclass(frozen=True, slots=True)
class DramArg:
    name: str
    shape: tuple[int, ...]
    dtype: str
    fmt: str | None
    dram_addr: int
    nbytes: int
    is_output: bool = False


@dataclass(frozen=True, slots=True)
class SramBuf:
    addr: int
    size: int
    bank: int
    dtype: str
    shape: tuple[int, ...]

    def offset(self, nbytes: int) -> SramBuf:
        if nbytes < 0 or nbytes > self.size:
            raise ValueError(f"SramBuf offset {nbytes} out of range [0, {self.size}]")
        return SramBuf(self.addr + nbytes, self.size - nbytes, self.bank, self.dtype, self.shape)


class KernelBuilder:
    """Explicit-bank low-level builder emitting Velta 128-bit ISA instructions."""

    def __init__(self, cfg: TileConfig = RTL_EXACT_CFG, *, dram_base: int = 0) -> None:
        self.cfg, self._bsz, self._sram_total = cfg, cfg.sram_bank_bytes, cfg.sram_kb * 1024
        self._bank_cursor, self._dram_cursor = [0] * cfg.sram_banks, _align(dram_base)
        self.args: dict[str, DramArg] = {}
        self.insts: list[Inst] = []

    def arg(self, name: str, shape: tuple[int, ...], dtype: str = "bf16", *, fmt: str | None = None, is_output: bool = False) -> DramArg:
        if name in self.args:
            raise ValueError(f"Duplicate kernel arg {name!r}")
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported kernel arg dtype {dtype!r} (expected one of {DTYPES})")
        if fmt is not None and fmt not in FORMATS:
            raise ValueError(f"Unsupported kernel arg fmt {fmt!r} (expected None or one of {FORMATS})")
        sh = _check_pos_shape(shape, f"Kernel arg {name!r}")
        nb = tensor_nbytes(sh, fmt) if fmt is not None else int(math.prod(sh)) * (2 if dtype == "bf16" else 4)
        a = DramArg(name, sh, dtype, fmt, self._dram_cursor, nb, is_output)
        self._dram_cursor += _align(max(nb, 64))
        self.args[name] = a
        return a

    def sram(self, size_or_shape: int | tuple[int, ...], *, bank: int, dtype: str = "bf16", offset: int | None = None) -> SramBuf:
        if not (0 <= bank < self.cfg.sram_banks):
            raise ValueError(f"SRAM bank {bank} out of range 0..{self.cfg.sram_banks - 1}")
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported SRAM dtype {dtype!r} (expected one of {DTYPES})")
        if isinstance(size_or_shape, int) and not isinstance(size_or_shape, bool):
            nb, sh = int(size_or_shape), (int(size_or_shape),)
            if nb <= 0:
                raise ValueError(f"SRAM byte size must be positive, got {nb}")
        else:
            sh = _check_pos_shape(size_or_shape, "SRAM buffer")  # type: ignore[arg-type]
            nb = int(math.prod(sh)) * (2 if dtype == "bf16" else 4)
        off = self._bank_cursor[bank] if offset is None else int(offset)
        addr = bank * self._bsz + off
        if off < 0 or addr + nb > self._sram_total or off + nb > self._bsz:
            raise MemoryError(f"SRAM allocation ({nb}B at bank {bank} off {off}) exceeds bank ({self._bsz}B)")
        if offset is None:
            self._bank_cursor[bank] = _align(off + nb)
        return SramBuf(addr, nb, bank, dtype, sh)

    def _daddr(self, t: DramArg | int, off: int) -> int:
        return (t.dram_addr if isinstance(t, DramArg) else int(t)) + off

    def _saddr(self, b: SramBuf | int, off: int) -> int:
        return (b.addr if isinstance(b, SramBuf) else int(b)) + off

    def load(self, dst: SramBuf, src: DramArg | int, size: int | None = None, *, slot: int = 0, dram_offset: int = 0, sram_offset: int = 0) -> None:
        self.insts.append(dma_load(self._saddr(dst, sram_offset), self._daddr(src, dram_offset), dst.size if size is None else int(size), slot=slot))

    def store(self, src: SramBuf, dst: DramArg | int, size: int | None = None, *, slot: int = 0, dram_offset: int = 0, sram_offset: int = 0) -> None:
        self.insts.append(dma_store(self._saddr(src, sram_offset), self._daddr(dst, dram_offset), src.size if size is None else int(size), slot=slot))

    def load_2d(self, dst: SramBuf, src: DramArg | int, rows: int, row_bytes: int, stride: int, *, slot: int = 0, dram_offset: int = 0, sram_offset: int = 0) -> None:
        self.insts.append(dma_load_2d(self._saddr(dst, sram_offset), self._daddr(src, dram_offset), rows, row_bytes, stride, slot=slot))

    def store_2d(self, src: SramBuf, dst: DramArg | int, rows: int, row_bytes: int, stride: int, *, slot: int = 0, dram_offset: int = 0, sram_offset: int = 0) -> None:
        self.insts.append(dma_store_2d(self._saddr(src, sram_offset), self._daddr(dst, dram_offset), rows, row_bytes, stride, slot=slot))

    def gather(self, dst: SramBuf, table: DramArg | int, idx: SramBuf, n_idx: int, row_bytes: int, *, slot: int = 0, dram_offset: int = 0, sram_offset: int = 0) -> None:
        self.insts.append(dma_gather(self._saddr(dst, sram_offset), self._daddr(table, dram_offset), n_idx, row_bytes, idx.addr, slot=slot))

    def gemm(
        self, dst: SramBuf, a: SramBuf, b: SramBuf, m: int, n: int, k: int, *, fmt: str | GemmFmt = "mx4",
        accumulate: bool = False, out_fp32: bool = False, transpose_b: bool = False, src1_fp32: bool = False,
        dst_offset: int = 0, a_offset: int = 0, b_offset: int = 0,
    ) -> None:
        fe = fmt if isinstance(fmt, GemmFmt) else _FMTS[fmt]
        fl = (GemmFlag.ACCUMULATE if accumulate else 0) | (GemmFlag.OUT_FP32 if out_fp32 else 0) | (GemmFlag.TRANSPOSE_B if transpose_b else 0) | (GemmFlag.SRC1_FP32 if src1_fp32 else 0)
        self.insts.append(gemm(self._saddr(dst, dst_offset), self._saddr(a, a_offset), self._saddr(b, b_offset), m, n, k, fe, int(fl)))

    def alu(
        self, op: str | AluOp, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, *,
        rows: int = 1, cols: int = 1, bcast: str | Bcast = "elem",
        src0_fp32: bool | None = None, src1_fp32: bool | None = None, out_fp32: bool | None = None,
    ) -> None:
        sub = op if isinstance(op, AluOp) else _ALU_OPS[op]
        bc = bcast if isinstance(bcast, Bcast) else _BCASTS[bcast]
        s0f = (src0.dtype == "fp32") if src0_fp32 is None else src0_fp32
        s1f = (src1.dtype == "fp32" if src1 is not None else False) if src1_fp32 is None else src1_fp32
        of = (dst.dtype == "fp32") if out_fp32 is None else out_fp32
        fl = int((VecFlag.SRC0_FP32 if s0f else 0) | (VecFlag.SRC1_FP32 if s1f else 0) | (VecFlag.OUT_FP32 if of else 0))
        self.insts.append(alu(sub, dst.addr, src0.addr, 0 if src1 is None else src1.addr, rows, cols, bc, fl))

    def sfu(self, op: str | SfuOp, dst: SramBuf, src0: SramBuf, *, rows: int = 1, cols: int = 1, src0_fp32: bool | None = None, out_fp32: bool | None = None) -> None:
        sub = op if isinstance(op, SfuOp) else _SFU_OPS[op]
        fl = int((VecFlag.SRC0_FP32 if (src0.dtype == "fp32" if src0_fp32 is None else src0_fp32) else 0) | (VecFlag.OUT_FP32 if (dst.dtype == "fp32" if out_fp32 is None else out_fp32) else 0))
        self.insts.append(sfu(sub, dst.addr, src0.addr, rows, cols, fl))

    def reduce(self, op: str | ReduceOp, dst: SramBuf, src0: SramBuf, *, rows: int = 1, cols: int = 1, src0_fp32: bool | None = None, out_fp32: bool | None = None) -> None:
        sub = op if isinstance(op, ReduceOp) else _RED_OPS[op]
        fl = int((VecFlag.SRC0_FP32 if (src0.dtype == "fp32" if src0_fp32 is None else src0_fp32) else 0) | (VecFlag.OUT_FP32 if (dst.dtype == "fp32" if out_fp32 is None else out_fp32) else 0))
        self.insts.append(reduce(sub, dst.addr, src0.addr, rows, cols, fl))

    def wait_dma(self, slot_mask: int = 0) -> None:
        self.insts.append(wait_dma(slot_mask))

    def wait_comp(self) -> None:
        self.insts.append(wait_comp())

    def wait_all(self, slot_mask: int = 0) -> None:
        self.insts.append(wait_all(slot_mask))

    @contextmanager
    def loop(self, count: int) -> Iterator[None]:
        target_pc = len(self.insts)
        yield
        if len(self.insts) == target_pc:
            raise ValueError("Empty loop body")
        self.insts.append(loop(target_pc, int(count)))


for _nm, _aop in (("add", AluOp.ADD), ("sub", AluOp.SUB), ("mul", AluOp.MUL), ("max", AluOp.MAX), ("min", AluOp.MIN), ("neg", AluOp.NEG), ("abs", AluOp.ABS), ("copy", AluOp.COPY), ("cast", AluOp.CAST)):
    setattr(KernelBuilder, _nm, lambda self, dst, s0, s1=None, _o=_aop, **kw: self.alu(_o, dst, s0, s1, **kw))
for _nm, _sop in (("exp2", SfuOp.EXP2), ("recip", SfuOp.RECIP), ("rsqrt", SfuOp.RSQRT)):
    setattr(KernelBuilder, _nm, lambda self, dst, s0, _o=_sop, **kw: self.sfu(_o, dst, s0, **kw))


@dataclass
class CompiledKernel:
    """Compiled @velta.kernel with its static bank-conflict check result and a runner."""

    name: str
    cfg: TileConfig
    program: bytes
    insts: list[Inst]
    bank_proof: BankProof
    args: dict[str, DramArg]
    dram_used: int

    def run(self, backend: VeltaBackend, **kwargs: Any) -> tuple[dict[str, np.ndarray], ExecResult]:
        _check_backend_cfg(self.cfg, backend)
        for nm, arg in self.args.items():
            if arg.is_output:
                continue
            if nm not in kwargs:
                raise KeyError(f"Missing kernel argument {nm!r} for {self.name!r}")
            val = kwargs[nm]
            raw = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else (pack_blocks(val) if isinstance(val, QuantTensor) else _pack_arr(np.asarray(val), arg.dtype))
            if len(raw) != arg.nbytes:
                raise ValueError(f"Kernel arg {nm!r} byte length {len(raw)} != expected {arg.nbytes}")
            backend.write_dram(arg.dram_addr, raw)
        res = backend.execute(self.program, self.dram_used)
        return {nm: _unpack_arr(backend.read_dram(a.dram_addr, a.nbytes), a.shape, a.dtype) for nm, a in self.args.items() if a.is_output}, res


def kernel(fn: Callable[..., Any] | None = None, *, cfg: TileConfig = RTL_EXACT_CFG, verify: bool = True) -> Any:
    """Decorator compiling a Python kernel function into a verified Velta CompiledKernel."""
    def wrap(f: Callable[..., Any]) -> Callable[..., CompiledKernel]:
        def build(*args: Any, cfg: TileConfig = cfg, **kwargs: Any) -> CompiledKernel:
            kb = KernelBuilder(cfg=cfg)
            f(kb, *args, **kwargs)
            kb.insts.append(halt())
            proof = verify_zero_bank_conflicts(kb.insts, cfg)
            if verify and not proof.verified:
                raise RuntimeError(f"@velta.kernel {f.__name__!r} failed static bank verification: {proof.detail}")
            return CompiledKernel(f.__name__, cfg, encode_program(kb.insts), kb.insts, proof, kb.args, kb._dram_cursor)
        build.__name__ = f.__name__
        return build
    return wrap(fn) if fn is not None else wrap
