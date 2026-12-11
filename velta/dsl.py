"""The @velta.kernel DSL: write Velta programs by hand, one instruction per call.

The builder checks shapes, banks, and dtypes as you go, and the bank-conflict check runs
on the finished program.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from velta.compiler import BankProof, verify_zero_bank_conflicts
from velta.helpers import align, check_shape
from velta.ir import DTYPES
from velta.isa import (
    AluOp,
    Bcast,
    GemmFmt,
    Inst,
    ReduceOp,
    SfuOp,
    alu,
    dma_gather,
    dma_load,
    dma_load_2d,
    dma_store,
    dma_store_2d,
    encode_program,
    gemm,
    gemm_flags,
    halt,
    loop,
    reduce,
    sfu,
    vec_flags,
    wait_all,
    wait_comp,
    wait_dma,
)
from velta.quant import (
    FORMATS,
    QuantTensor,
    pack_array,
    pack_blocks,
    tensor_nbytes,
    unpack_array,
)
from velta.runtime import ExecResult, VeltaBackend, check_backend_cfg
from velta.sim import RTL_EXACT_CFG, TileConfig

_ALU_OPS = {op.name.lower(): op for op in AluOp}
_SFU_OPS = {op.name.lower(): op for op in SfuOp}
_RED_OPS = {op.name.lower(): op for op in ReduceOp}
_BCASTS = {b.name.lower(): b for b in Bcast}
_FMTS = {f.name.lower(): f for f in GemmFmt}


@dataclass(frozen=True, slots=True)
class DramArg:
    """A kernel argument in DRAM. Its bytes are written before each run."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    fmt: str | None
    dram_addr: int
    nbytes: int
    is_output: bool = False


@dataclass(frozen=True, slots=True)
class SramBuf:
    """A buffer in one SRAM bank."""

    addr: int
    size: int
    bank: int
    dtype: str
    shape: tuple[int, ...]

    def offset(self, nbytes: int) -> SramBuf:
        """The rest of this buffer, starting nbytes in."""
        if nbytes < 0 or nbytes > self.size:
            raise ValueError(f"SramBuf offset {nbytes} out of range [0, {self.size}]")
        return SramBuf(self.addr + nbytes, self.size - nbytes, self.bank, self.dtype, self.shape)


def _is_fp32(buf: SramBuf | None, override: bool | None) -> bool:
    """An operand's FP32 flag: `override` if given, else whether `buf` holds fp32."""
    if override is not None:
        return override
    return buf is not None and buf.dtype == "fp32"


class KernelBuilder:
    """Explicit-bank low-level builder emitting Velta 128-bit ISA instructions."""

    def __init__(self, cfg: TileConfig = RTL_EXACT_CFG, *, dram_base: int = 0) -> None:
        self.cfg = cfg
        self._bsz = cfg.sram_bank_bytes
        self._sram_total = cfg.sram_kb * 1024
        self._bank_cursor = [0] * cfg.sram_banks  # next free byte in each bank
        self._dram_cursor = align(dram_base)  # next free DRAM byte
        self.args: dict[str, DramArg] = {}
        self.insts: list[Inst] = []

    def arg(
        self, name: str, shape: tuple[int, ...], dtype: str = "bf16", *,
        fmt: str | None = None, is_output: bool = False,
    ) -> DramArg:
        """Declare a DRAM argument. With fmt, it holds a weight packed in that format."""
        if name in self.args:
            raise ValueError(f"Duplicate kernel arg {name!r}")
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported kernel arg dtype {dtype!r} (expected one of {DTYPES})")
        if fmt is not None and fmt not in FORMATS:
            raise ValueError(
                f"Unsupported kernel arg fmt {fmt!r} (expected None or one of {FORMATS})"
            )
        shape = check_shape(shape, f"Kernel arg {name!r}")
        if fmt is not None:
            nbytes = tensor_nbytes(shape, fmt)
        else:
            nbytes = int(math.prod(shape)) * (2 if dtype == "bf16" else 4)
        arg = DramArg(name, shape, dtype, fmt, self._dram_cursor, nbytes, is_output)
        self._dram_cursor += align(max(nbytes, 64))
        self.args[name] = arg
        return arg

    def sram(
        self, size_or_shape: int | tuple[int, ...], *, bank: int, dtype: str = "bf16",
        offset: int | None = None,
    ) -> SramBuf:
        """Reserve a buffer in `bank`: a byte size, or a shape of `dtype` elements."""
        if not (0 <= bank < self.cfg.sram_banks):
            raise ValueError(f"SRAM bank {bank} out of range 0..{self.cfg.sram_banks - 1}")
        if dtype not in DTYPES:
            raise ValueError(f"Unsupported SRAM dtype {dtype!r} (expected one of {DTYPES})")
        if isinstance(size_or_shape, int) and not isinstance(size_or_shape, bool):
            nbytes = int(size_or_shape)
            shape: tuple[int, ...] = (nbytes,)
            if nbytes <= 0:
                raise ValueError(f"SRAM byte size must be positive, got {nbytes}")
        else:
            shape = check_shape(size_or_shape, "SRAM buffer")  # type: ignore[arg-type]
            nbytes = int(math.prod(shape)) * (2 if dtype == "bf16" else 4)
        off = self._bank_cursor[bank] if offset is None else int(offset)
        addr = bank * self._bsz + off
        if off < 0 or addr + nbytes > self._sram_total or off + nbytes > self._bsz:
            raise MemoryError(
                f"SRAM allocation ({nbytes}B at bank {bank} off {off}) exceeds bank ({self._bsz}B)"
            )
        if offset is None:
            self._bank_cursor[bank] = align(off + nbytes)
        return SramBuf(addr, nbytes, bank, dtype, shape)

    def _daddr(self, t: DramArg | int, off: int) -> int:
        return (t.dram_addr if isinstance(t, DramArg) else int(t)) + off

    def _saddr(self, b: SramBuf | int, off: int) -> int:
        return (b.addr if isinstance(b, SramBuf) else int(b)) + off

    # --- DMA ---

    def load(
        self, dst: SramBuf, src: DramArg | int, size: int | None = None, *, slot: int = 0,
        dram_offset: int = 0, sram_offset: int = 0,
    ) -> None:
        nbytes = dst.size if size is None else int(size)
        sram_addr = self._saddr(dst, sram_offset)
        self.insts.append(dma_load(sram_addr, self._daddr(src, dram_offset), nbytes, slot=slot))

    def store(
        self, src: SramBuf, dst: DramArg | int, size: int | None = None, *, slot: int = 0,
        dram_offset: int = 0, sram_offset: int = 0,
    ) -> None:
        nbytes = src.size if size is None else int(size)
        sram_addr = self._saddr(src, sram_offset)
        self.insts.append(dma_store(sram_addr, self._daddr(dst, dram_offset), nbytes, slot=slot))

    def load_2d(
        self, dst: SramBuf, src: DramArg | int, rows: int, row_bytes: int, stride: int, *,
        slot: int = 0, dram_offset: int = 0, sram_offset: int = 0,
    ) -> None:
        sram_addr = self._saddr(dst, sram_offset)
        dram_addr = self._daddr(src, dram_offset)
        self.insts.append(dma_load_2d(sram_addr, dram_addr, rows, row_bytes, stride, slot=slot))

    def store_2d(
        self, src: SramBuf, dst: DramArg | int, rows: int, row_bytes: int, stride: int, *,
        slot: int = 0, dram_offset: int = 0, sram_offset: int = 0,
    ) -> None:
        sram_addr = self._saddr(src, sram_offset)
        dram_addr = self._daddr(dst, dram_offset)
        self.insts.append(dma_store_2d(sram_addr, dram_addr, rows, row_bytes, stride, slot=slot))

    def gather(
        self, dst: SramBuf, table: DramArg | int, idx: SramBuf, n_idx: int, row_bytes: int, *,
        slot: int = 0, dram_offset: int = 0, sram_offset: int = 0,
    ) -> None:
        sram_addr = self._saddr(dst, sram_offset)
        dram_addr = self._daddr(table, dram_offset)
        self.insts.append(dma_gather(sram_addr, dram_addr, n_idx, row_bytes, idx.addr, slot=slot))

    # --- compute ---

    def gemm(
        self, dst: SramBuf, a: SramBuf, b: SramBuf, m: int, n: int, k: int, *,
        fmt: str | GemmFmt, accumulate: bool = False, out_fp32: bool = False,
        transpose_b: bool = False, src1_fp32: bool = False,
        dst_offset: int = 0, a_offset: int = 0, b_offset: int = 0,
    ) -> None:
        gemm_fmt = fmt if isinstance(fmt, GemmFmt) else _FMTS[fmt]
        flags = gemm_flags(accumulate, out_fp32, transpose_b, src1_fp32)
        dst_addr = self._saddr(dst, dst_offset)
        a_addr = self._saddr(a, a_offset)
        b_addr = self._saddr(b, b_offset)
        self.insts.append(gemm(dst_addr, a_addr, b_addr, m, n, k, gemm_fmt, flags))

    def alu(
        self, op: str | AluOp, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, *,
        rows: int = 1, cols: int = 1, bcast: str | Bcast = "elem",
        src0_fp32: bool | None = None, src1_fp32: bool | None = None,
        out_fp32: bool | None = None,
    ) -> None:
        """An ALU op. The FP32 flags default to the buffers' dtypes."""
        sub = op if isinstance(op, AluOp) else _ALU_OPS[op]
        bc = bcast if isinstance(bcast, Bcast) else _BCASTS[bcast]
        flags = vec_flags(
            _is_fp32(src0, src0_fp32), _is_fp32(src1, src1_fp32), _is_fp32(dst, out_fp32)
        )
        src1_addr = 0 if src1 is None else src1.addr
        self.insts.append(alu(sub, dst.addr, src0.addr, src1_addr, rows, cols, bc, flags))

    def sfu(
        self, op: str | SfuOp, dst: SramBuf, src0: SramBuf, *, rows: int = 1, cols: int = 1,
        src0_fp32: bool | None = None, out_fp32: bool | None = None,
    ) -> None:
        sub = op if isinstance(op, SfuOp) else _SFU_OPS[op]
        flags = vec_flags(src0_fp32=_is_fp32(src0, src0_fp32), out_fp32=_is_fp32(dst, out_fp32))
        self.insts.append(sfu(sub, dst.addr, src0.addr, rows, cols, flags))

    def reduce(
        self, op: str | ReduceOp, dst: SramBuf, src0: SramBuf, *, rows: int = 1, cols: int = 1,
        src0_fp32: bool | None = None, out_fp32: bool | None = None,
    ) -> None:
        sub = op if isinstance(op, ReduceOp) else _RED_OPS[op]
        flags = vec_flags(src0_fp32=_is_fp32(src0, src0_fp32), out_fp32=_is_fp32(dst, out_fp32))
        self.insts.append(reduce(sub, dst.addr, src0.addr, rows, cols, flags))

    # One method per ALU and SFU op. Each takes the keywords of alu() or sfu().

    def add(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.ADD, dst, src0, src1, **kw)

    def sub(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.SUB, dst, src0, src1, **kw)

    def mul(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.MUL, dst, src0, src1, **kw)

    def max(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.MAX, dst, src0, src1, **kw)

    def min(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.MIN, dst, src0, src1, **kw)

    def neg(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.NEG, dst, src0, src1, **kw)

    def abs(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.ABS, dst, src0, src1, **kw)

    def copy(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        self.alu(AluOp.COPY, dst, src0, src1, **kw)

    def cast(self, dst: SramBuf, src0: SramBuf, src1: SramBuf | None = None, **kw: Any) -> None:
        """Convert between fp32 and bf16, as the dtypes of src0 and dst say."""
        self.alu(AluOp.CAST, dst, src0, src1, **kw)

    def exp2(self, dst: SramBuf, src0: SramBuf, **kw: Any) -> None:
        self.sfu(SfuOp.EXP2, dst, src0, **kw)

    def recip(self, dst: SramBuf, src0: SramBuf, **kw: Any) -> None:
        self.sfu(SfuOp.RECIP, dst, src0, **kw)

    def rsqrt(self, dst: SramBuf, src0: SramBuf, **kw: Any) -> None:
        self.sfu(SfuOp.RSQRT, dst, src0, **kw)

    # --- control ---

    def wait_dma(self, slot_mask: int = 0) -> None:
        self.insts.append(wait_dma(slot_mask))

    def wait_comp(self) -> None:
        self.insts.append(wait_comp())

    def wait_all(self, slot_mask: int = 0) -> None:
        self.insts.append(wait_all(slot_mask))

    @contextmanager
    def loop(self, count: int) -> Iterator[None]:
        """Repeat the instructions emitted inside the `with` block `count` times."""
        target_pc = len(self.insts)
        yield
        if len(self.insts) == target_pc:
            raise ValueError("Empty loop body")
        self.insts.append(loop(target_pc, int(count)))


def _arg_bytes(value: Any, arg: DramArg) -> bytes:
    """The DRAM bytes for a kernel input: raw bytes, a QuantTensor, or an array."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, QuantTensor):
        return pack_blocks(value)
    return pack_array(np.asarray(value), arg.dtype)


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

    def execute(
        self, backend: VeltaBackend, inputs: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        """Write the inputs, run, and return (outputs by name, ExecResult).

        Each input is an array, a QuantTensor for an arg with fmt, or raw bytes.
        """
        check_backend_cfg(self.cfg, backend)
        for nm, arg in self.args.items():
            if arg.is_output:
                continue
            if nm not in inputs:
                raise KeyError(f"Missing kernel argument {nm!r} for {self.name!r}")
            raw = _arg_bytes(inputs[nm], arg)
            if len(raw) != arg.nbytes:
                raise ValueError(
                    f"Kernel arg {nm!r} byte length {len(raw)} != expected {arg.nbytes}"
                )
            backend.write_dram(arg.dram_addr, raw)
        res = backend.execute(self.program, self.dram_used)
        outs = {}
        for nm, arg in self.args.items():
            if arg.is_output:
                raw = backend.read_dram(arg.dram_addr, arg.nbytes)
                outs[nm] = unpack_array(raw, arg.shape, arg.dtype)
        return outs, res

    def run(self, backend: VeltaBackend, **inputs: Any) -> tuple[dict[str, np.ndarray], ExecResult]:
        """execute() with keyword inputs. Kept only for the private RTL co-sim; use execute()."""
        return self.execute(backend, inputs)


def kernel(
    fn: Callable[..., Any] | None = None, *, cfg: TileConfig = RTL_EXACT_CFG, verify: bool = True
) -> Any:
    """Decorator compiling a Python kernel function into a verified Velta CompiledKernel.

    Use it as @velta.kernel or @velta.kernel(cfg=..., verify=...). The decorated
    fn(k, *args) becomes a function of *args (and an optional cfg=) that runs fn on a
    fresh KernelBuilder, appends HALT, and runs the bank-conflict check.
    """

    def wrap(f: Callable[..., Any]) -> Callable[..., CompiledKernel]:
        def build(*args: Any, cfg: TileConfig = cfg, **kwargs: Any) -> CompiledKernel:
            kb = KernelBuilder(cfg=cfg)
            f(kb, *args, **kwargs)
            kb.insts.append(halt())
            proof = verify_zero_bank_conflicts(kb.insts, cfg)
            if verify and not proof.verified:
                raise RuntimeError(
                    f"@velta.kernel {f.__name__!r} failed static bank verification: {proof.detail}"
                )
            return CompiledKernel(
                name=f.__name__, cfg=cfg, program=encode_program(kb.insts), insts=kb.insts,
                bank_proof=proof, args=kb.args, dram_used=kb._dram_cursor,
            )

        build.__name__ = f.__name__
        return build

    return wrap(fn) if fn is not None else wrap
