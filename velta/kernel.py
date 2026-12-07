"""Minimal Triton-inspired Python eDSL (`@velta.kernel`) for custom Velta ISA kernels.

Pure Python + NumPy (zero PyTorch dependency). Lowers typed SRAM/DRAM buffer ops
to Velta's frozen 16-opcode 128-bit ISA with compile-time bank-conflict, bounds,
alignment, and hardware dim-range verification.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any
import weakref
import numpy as np

from velta.compiler import (
    BankConflictProof,
    _decode_typed,
    _emit_ew,
    _encode_typed,
    _pack_dma_2d_size,
    verify_program_zero_bank_conflicts,
)
from velta.isa import (
    FMT_TO_CODE,
    FmtCode,
    Inst,
    MM_ACCUMULATE,
    MM_OUT_FP32,
    MM_SRC1_FP32,
    MM_TRANSPOSE_B,
    Op,
    PoolOp,
    ReduceOp,
    VEC_DST_FP32,
    VEC_SRC0_FP32,
    VEC_SRC1_FP32,
    WAIT_ALL,
    VecOp,
    encode_program,
    wait_comp,
    wait_dma,
)
from velta.quant import BLOCK_NBYTES, GROUP_SIZE, QuantTensor, pack_blocks, quantize, unpack_blocks
from velta.runtime import ExecResult, VeltaBackend
from velta.schedule import _align, _matmul_op_and_flags, _row_bytes
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig

_QUANT_DTYPES = frozenset(BLOCK_NBYTES)
_ALL_DTYPES = frozenset({"bf16", "fp32", "u32"}) | _QUANT_DTYPES
_FLOAT_DTYPES = frozenset({"bf16", "fp32"})
_GUARD_TAIL = 64
_DRAM_LIMIT = 1 << 40


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _fmt_code(dtype: str) -> int:
    return int(FMT_TO_CODE[dtype]) if dtype in FMT_TO_CODE else int(FmtCode.BF16)


def _check_align(align: int, ctx: str = "align") -> None:
    if not _is_int(align) or align < 1 or (align & (align - 1)) != 0:
        raise ValueError(f"{ctx} must be a positive power of two (got {align!r})")


def _check_dim(val: int, lo: int, hi: int, name: str) -> None:
    if not _is_int(val) or not (lo <= val <= hi):
        raise ValueError(f"{name}={val!r} out of hardware range [{lo}, {hi}]")


def _is_dim_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _norm_shape(shape: tuple[int, ...] | list[int] | int) -> tuple[int, ...]:
    raw = (shape,) if _is_dim_int(shape) else (tuple(shape) if isinstance(shape, (tuple, list)) else None)
    if not raw or not all(_is_dim_int(d) and int(d) > 0 for d in raw):
        raise ValueError(f"Shape must be non-empty with positive integer dims, got {shape!r}")
    return tuple(int(d) for d in raw)


def _dtype_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    if dtype not in _ALL_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {sorted(_ALL_DTYPES)}")
    if dtype in _QUANT_DTYPES:
        if shape[-1] % GROUP_SIZE != 0:
            raise ValueError(f"Quantized dtype {dtype!r} requires last dim % {GROUP_SIZE} == 0, got {shape}")
        return int(math.prod(shape[:-1])) * _row_bytes(shape[-1], dtype)
    return int(math.prod(shape)) * (2 if dtype == "bf16" else 4)


def _pack_io_value(
    val: Any,
    dtype: str,
    expected_shape: tuple[int, ...] | None,
    label: str,
) -> tuple[tuple[int, ...], bytes]:
    if isinstance(val, QuantTensor):
        if val.fmt != dtype or (expected_shape is not None and tuple(val.shape) != expected_shape):
            raise ValueError(f"{label}: expected QuantTensor({dtype}, {expected_shape}), got ({val.fmt}, {val.shape})")
        return _norm_shape(val.shape), pack_blocks(val)
    arr = np.asarray(val)
    if arr.ndim == 0 and (expected_shape is None or expected_shape == (1,)):
        arr = arr.reshape((1,))
    sh = _norm_shape(arr.shape)
    if expected_shape is not None and sh != expected_shape:
        raise ValueError(f"{label} shape {sh} != expected {expected_shape}")
    _dtype_nbytes(sh, dtype)
    return sh, (pack_blocks(quantize(arr, dtype)) if dtype in _QUANT_DTYPES else _encode_typed(arr, dtype))


@dataclass(frozen=True)
class _BufBase:
    addr: int
    shape: tuple[int, ...]
    dtype: str
    nbytes: int

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def row_bytes(self) -> int:
        return _dtype_nbytes(self.shape[1:], self.dtype) if self.ndim >= 2 else self.nbytes

    def _sub(self, byte_off: int, shape: tuple[int, ...] | int, dtype: str | None, align: int | None) -> Any:
        raise NotImplementedError

    def _validate_sub(
        self,
        byte_off: int,
        shape: tuple[int, ...] | int,
        dtype: str | None,
        align: int | None,
        default_align: int,
        kind: str,
    ) -> tuple[int, tuple[int, ...], str, int]:
        dt = self.dtype if dtype is None else dtype
        sh = _norm_shape(shape)
        nb = _dtype_nbytes(sh, dt)
        req_a = default_align if align is None else align
        _check_align(req_a, "align")
        if not _is_int(byte_off) or byte_off < 0 or byte_off + nb > self.nbytes:
            raise ValueError(f"{kind} [{byte_off}, {byte_off + nb}) out of bounds (nbytes={self.nbytes})")
        new_addr = self.addr + byte_off
        if new_addr % req_a != 0:
            raise ValueError(f"{kind} address 0x{new_addr:x} not {req_a}B-aligned")
        return new_addr, sh, dt, nb

    def slice_outer(self, idx: int, *, align: int | None = None) -> Any:
        if self.ndim < 2 or not _is_int(idx) or not (0 <= idx < self.shape[0]):
            raise ValueError(f"slice_outer({idx}) invalid for shape {self.shape}")
        return self._sub(idx * _dtype_nbytes(self.shape[1:], self.dtype), self.shape[1:], self.dtype, align=align)

    def row_slice(self, r0: int, rows: int, *, align: int | None = None) -> Any:
        if (
            self.ndim < 2
            or not _is_int(r0)
            or not _is_int(rows)
            or rows <= 0
            or r0 < 0
            or r0 + rows > self.shape[0]
        ):
            raise ValueError(f"row_slice({r0}, {rows}) invalid for shape {self.shape}")
        return self._sub(
            r0 * _dtype_nbytes(self.shape[1:], self.dtype),
            (rows, *self.shape[1:]),
            self.dtype,
            align=align,
        )


@dataclass(frozen=True)
class DramBuf(_BufBase):
    """Typed handle to a compile-time-allocated DRAM buffer."""

    name: str = ""
    _align: int = 16

    def slice(
        self,
        byte_off: int,
        shape: tuple[int, ...] | int,
        dtype: str | None = None,
        *,
        align: int | None = None,
    ) -> DramBuf:
        a, sh, dt, nb = self._validate_sub(byte_off, shape, dtype, align, self._align, "DramBuf.slice")
        return DramBuf(a, sh, dt, nb, self.name, self._align)

    _sub = slice


@dataclass(frozen=True)
class SramBuf(_BufBase):
    """Typed handle to a compile-time-allocated banked SRAM buffer."""

    banks: tuple[int, ...] = ()
    _bank_bytes: int = 0
    _align: int = 16

    def view(
        self,
        byte_off: int,
        shape: tuple[int, ...] | int,
        dtype: str | None = None,
        *,
        align: int | None = None,
    ) -> SramBuf:
        a, sh, dt, nb = self._validate_sub(byte_off, shape, dtype, align, self._align, "SramBuf.view")
        banks = (
            tuple(range(a // self._bank_bytes, (a + nb - 1) // self._bank_bytes + 1))
            if self._bank_bytes > 0
            else self.banks
        )
        return SramBuf(a, sh, dt, nb, banks, self._bank_bytes, self._align)

    _sub = view


class KernelCtx:
    """Tracing context passed to `@velta.kernel` functions during compilation."""

    def __init__(self, cfg: TileConfig = EDGE_LPDDR5X_CFG, *, align: int = 16) -> None:
        _check_align(align, "align")
        self.cfg = cfg
        self._align = align
        self._sram_bytes = cfg.sram_kb * 1024
        self._bank_bytes = cfg.sram_bank_bytes
        self._n_banks = cfg.sram_banks
        self._bank_cursors = [b * self._bank_bytes for b in range(self._n_banks)]
        self._dram_cursor = 0
        self._loop_depth = 0
        self._dram_images: list[tuple[int, bytes]] = []
        self._args: dict[str, DramBuf] = {}
        self._io_addrs: dict[str, int] = {}
        self._inputs: list[str] = []
        self._outputs: list[str] = []
        self._prog: list[Inst] = []

    def _alloc_dram(self, nbytes: int) -> int:
        addr = _align(self._dram_cursor, 64)
        nxt = _align(addr + nbytes, 64)
        if nxt > _DRAM_LIMIT:
            raise MemoryError(f"DRAM allocation 0x{nxt:x} exceeds 40-bit limit")
        self._dram_cursor = nxt
        return addr

    def arg(
        self,
        name: str,
        shape: tuple[int, ...] | int,
        dtype: str = "bf16",
        *,
        output: bool = False,
        in_out: bool = False,
    ) -> DramBuf:
        if not isinstance(name, str) or not name or name in self._args:
            raise ValueError(f"Invalid or duplicate kernel argument name: {name!r}")
        sh = _norm_shape(shape)
        nb = _dtype_nbytes(sh, dtype)
        buf = DramBuf(self._alloc_dram(nb), sh, dtype, nb, name, self._align)
        self._args[name] = buf
        self._io_addrs[name] = buf.addr
        if in_out or not output:
            self._inputs.append(name)
        if output or in_out:
            self._outputs.append(name)
        return buf

    def const(self, arr: Any, dtype: str | None = None) -> DramBuf:
        if dtype is None:
            if isinstance(arr, QuantTensor):
                dt = arr.fmt
            else:
                arr_np = np.asarray(arr)
                dt = "u32" if np.issubdtype(arr_np.dtype, np.integer) else "bf16"
        else:
            dt = dtype
        sh, raw = _pack_io_value(arr, dt, None, "const")
        addr = self._alloc_dram(len(raw))
        self._dram_images.append((addr, raw))
        return DramBuf(addr, sh, dt, len(raw), "<const>", self._align)

    def _alloc_in_banks(self, lo: int, hi: int, nbytes: int, req_align: int) -> tuple[int, tuple[int, ...]]:
        bb = self._bank_bytes
        best = (-1, -1, 0)
        for b in range(lo, hi + 1):
            start = _align(self._bank_cursors[b], req_align)
            limit = (b + 1) * bb - _GUARD_TAIL
            if start + nbytes <= limit and (limit - start) > best[0]:
                best = (limit - start, b, start)
        if best[1] >= 0:
            self._bank_cursors[best[1]] = best[2] + nbytes
            return best[2], (best[1],)
        for b0 in range(lo, hi + 1):
            start = _align(self._bank_cursors[b0], req_align)
            if start >= (b0 + 1) * bb:
                continue
            end = start + nbytes
            b_hi = (start + nbytes - 1) // bb
            if b_hi < hi and end > (b_hi + 1) * bb - _GUARD_TAIL:
                start = _align(start + _GUARD_TAIL, req_align)
                end = start + nbytes
                b_hi = (start + nbytes - 1) // bb
            b_lo = start // bb
            if (
                b_hi <= hi
                and end <= (b_hi + 1) * bb - _GUARD_TAIL
                and (b_lo == b0 or self._bank_cursors[b_lo] == b_lo * bb)
                and all(self._bank_cursors[b] == b * bb for b in range(b_lo + 1, b_hi + 1))
            ):
                for b in range(b_lo, b_hi):
                    self._bank_cursors[b] = (b + 1) * bb
                self._bank_cursors[b_hi] = end
                return start, tuple(range(b_lo, b_hi + 1))
        raise MemoryError(f"SRAM allocation of {nbytes}B failed in banks {lo}..{hi} (bank={bb}B, guard={_GUARD_TAIL}B)")

    def sram(
        self,
        shape: tuple[int, ...] | int,
        dtype: str = "bf16",
        *,
        bank: int | tuple[int, int] | None = None,
        align: int = 64,
        addr: int | None = None,
    ) -> SramBuf:
        _check_align(align, "align")
        sh = _norm_shape(shape)
        nb = _dtype_nbytes(sh, dtype)
        if addr is not None:
            if bank is not None:
                raise ValueError("Cannot specify both bank and addr in sram()")
            if not _is_int(addr) or addr < 0 or addr % align != 0 or addr % self._align != 0:
                raise ValueError(f"Explicit SRAM addr {addr!r} must be >= 0 and aligned to max({align}, {self._align})B")
            if addr + nb > self._sram_bytes:
                raise MemoryError(f"Explicit SRAM [0x{addr:x}, 0x{addr + nb:x}) exceeds {self._sram_bytes}B")
            banks = tuple(range(addr // self._bank_bytes, (addr + nb - 1) // self._bank_bytes + 1))
            return SramBuf(addr, sh, dtype, nb, banks, self._bank_bytes, self._align)
        if bank is None:
            lo, hi = 0, min(3, self._n_banks - 1)
        elif _is_int(bank) and 0 <= bank < self._n_banks:
            lo = hi = bank
        elif isinstance(bank, tuple) and len(bank) == 2 and all(_is_int(x) for x in bank) and 0 <= bank[0] <= bank[1] < self._n_banks:
            lo, hi = bank
        else:
            raise ValueError(f"Invalid SRAM bank specification: {bank!r}")
        alloc_addr, banks = self._alloc_in_banks(lo, hi, nb, max(align, self._align))
        return SramBuf(alloc_addr, sh, dtype, nb, banks, self._bank_bytes, self._align)

    # --- Validators & DMA ---
    def _check_slot(self, slot: int) -> None:
        if not _is_int(slot) or not (0 <= slot <= 3):
            raise ValueError(f"DMA slot must be in 0..3, got {slot!r}")

    def _check_buf(self, buf: Any, cls: type, role: str, limit: int) -> None:
        if not isinstance(buf, cls):
            raise TypeError(f"{role} must be {cls.__name__}, got {type(buf).__name__}")
        if buf.addr < 0 or buf.addr + buf.nbytes > limit or (cls is SramBuf and buf.addr > 0xFFFFFF):
            raise MemoryError(f"{role} [0x{buf.addr:x}, 0x{buf.addr + buf.nbytes:x}) exceeds {limit}B")
        if buf.addr % self._align != 0:
            raise ValueError(f"{role} addr 0x{buf.addr:x} not {self._align}B-aligned")

    def _check_sram(self, buf: SramBuf, role: str) -> None:
        self._check_buf(buf, SramBuf, role, self._sram_bytes)

    def _check_dram(self, buf: DramBuf, role: str) -> None:
        self._check_buf(buf, DramBuf, role, _DRAM_LIMIT)

    def _check_bf16(self, op: str, *pairs: tuple[str, SramBuf]) -> None:
        for role, buf in pairs:
            self._check_sram(buf, role)
            if buf.dtype != "bf16":
                raise ValueError(f"{op} requires bf16 {role}, got {buf.dtype!r}")

    def _dma_1d(self, op: Op, sram: SramBuf, dram: DramBuf, slot: int, nbytes: int | None) -> None:
        self._check_sram(sram, "sram")
        self._check_dram(dram, "dram")
        self._check_slot(slot)
        if nbytes is None:
            if sram.dtype != dram.dtype or sram.nbytes != dram.nbytes:
                raise ValueError(
                    f"{op.name} mismatch: sram=({sram.dtype}, {sram.nbytes}B) != dram=({dram.dtype}, {dram.nbytes}B)"
                )
            nb = sram.nbytes
        else:
            nb = nbytes
            if nb > sram.nbytes or nb > dram.nbytes:
                raise ValueError(f"{op.name} nbytes={nb} exceeds sram={sram.nbytes} or dram={dram.nbytes}")
        _check_dim(nb, 1, 0xFFFFFF, f"{op.name} nbytes")
        self._prog.append(Inst(op, slot=slot, fmt=_fmt_code(sram.dtype), sram_addr=sram.addr, dram_addr=dram.addr, size=nb))

    def load(self, dst_sram: SramBuf, src_dram: DramBuf, slot: int = 0, *, nbytes: int | None = None) -> None:
        self._dma_1d(Op.DMA_LOAD, dst_sram, src_dram, slot, nbytes)

    def store(self, dst_dram: DramBuf, src_sram: SramBuf, slot: int = 0, *, nbytes: int | None = None) -> None:
        self._dma_1d(Op.DMA_STORE, src_sram, dst_dram, slot, nbytes)

    def load_2d(
        self,
        dst_sram: SramBuf,
        src_dram: DramBuf,
        rows: int,
        cols_bytes: int,
        stride_bytes: int,
        slot: int = 0,
    ) -> None:
        self._check_sram(dst_sram, "dst_sram")
        self._check_dram(src_dram, "src_dram")
        self._check_slot(slot)
        packed = _pack_dma_2d_size(rows, cols_bytes, "DMA_LOAD_2D")
        _check_dim(stride_bytes, cols_bytes, 0xFFFFFF, "DMA_LOAD_2D stride_bytes")
        if rows * cols_bytes > dst_sram.nbytes or (rows - 1) * stride_bytes + cols_bytes > src_dram.nbytes:
            raise ValueError(f"DMA_LOAD_2D exceeds dst ({dst_sram.nbytes}B) or src ({src_dram.nbytes}B)")
        self._prog.append(
            Inst(
                Op.DMA_LOAD_2D,
                slot=slot,
                fmt=_fmt_code(dst_sram.dtype),
                sram_addr=dst_sram.addr,
                dram_addr=src_dram.addr,
                size=packed,
                stride=stride_bytes,
            )
        )

    def gather(
        self,
        dst_sram: SramBuf,
        table_dram: DramBuf,
        idx_sram: SramBuf,
        row_bytes: int,
        slot: int = 0,
    ) -> None:
        self._check_sram(dst_sram, "dst_sram")
        self._check_dram(table_dram, "table_dram")
        self._check_sram(idx_sram, "idx_sram")
        self._check_slot(slot)
        if idx_sram.dtype != "u32":
            raise ValueError(f"DMA_GATHER idx_sram must have dtype='u32', got {idx_sram.dtype!r}")
        packed = _pack_dma_2d_size(idx_sram.numel, row_bytes, "DMA_GATHER")
        if idx_sram.numel * row_bytes > dst_sram.nbytes or row_bytes > table_dram.nbytes:
            raise ValueError(f"DMA_GATHER exceeds dst ({dst_sram.nbytes}B) or table ({table_dram.nbytes}B)")
        self._prog.append(
            Inst(
                Op.DMA_GATHER,
                slot=slot,
                fmt=_fmt_code(dst_sram.dtype),
                sram_addr=dst_sram.addr,
                dram_addr=table_dram.addr,
                size=packed,
                stride=idx_sram.addr,
            )
        )

    # --- Sync & Control ---
    def _slot_mask(self, slot: int | None, mask: int | None) -> int:
        if slot is not None and mask is not None:
            raise ValueError("Specify either slot or mask, not both")
        if slot is not None:
            self._check_slot(slot)
            return 1 << slot
        if mask is not None:
            _check_dim(mask, 1, 0xF, "DMA slot mask")
            return mask
        return 0xF

    def wait_dma(self, slot: int | None = None, *, mask: int | None = None) -> None:
        self._prog.append(wait_dma(self._slot_mask(slot, mask)))

    def wait_comp(self) -> None:
        self._prog.append(wait_comp())

    def wait_all(self, slot: int | None = None, *, mask: int | None = None) -> None:
        self._prog.append(Inst(Op.WAIT, flags=WAIT_ALL, subop=self._slot_mask(slot, mask)))

    @contextmanager
    def loop(self, count: int) -> Iterator[None]:
        _check_dim(count, 1, 0xFFFF, "LOOP count")
        if self._loop_depth >= 4:
            raise ValueError(f"Hardware LOOP nesting depth {self._loop_depth + 1} exceeds limit of 4")
        start_pc = len(self._prog)
        if start_pc > 0xFFFFFF:
            raise ValueError(f"Loop target PC {start_pc} exceeds 24-bit ISA dst field")
        self._loop_depth += 1
        try:
            yield
        finally:
            self._loop_depth -= 1
        if len(self._prog) <= start_pc:
            raise ValueError("Hardware loop body cannot be empty")
        self._prog.append(Inst(Op.LOOP, dst=start_pc, dim0=count))

    # --- Compute Ops ---
    def matmul(
        self,
        a: SramBuf,
        b: SramBuf,
        out: SramBuf,
        *,
        transpose_b: bool = False,
        accumulate: bool = False,
    ) -> None:
        self._check_sram(a, "a")
        self._check_sram(b, "b")
        self._check_sram(out, "out")
        if a.dtype != "bf16" or out.dtype not in _FLOAT_DTYPES or (accumulate and out.dtype != "fp32"):
            raise ValueError(
                f"matmul invalid dtypes: a={a.dtype!r}, b={b.dtype!r}, out={out.dtype!r}, accumulate={accumulate}"
            )
        if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
            raise ValueError(f"matmul requires 2D operands, got a={a.shape}, b={b.shape}, out={out.shape}")
        m, k = a.shape
        if transpose_b:
            if b.dtype not in _FLOAT_DTYPES:
                raise ValueError(f"matmul transpose_b=True not supported for quantized dtype {b.dtype!r}")
            bk, n = b.shape
        else:
            n, bk = b.shape
        if bk != k or out.shape != (m, n):
            raise ValueError(
                f"matmul shape mismatch: a={a.shape}, b={b.shape} (transpose_b={transpose_b}), out={out.shape}"
            )
        _check_dim(m, 1, 0xFFFF, "matmul M")
        _check_dim(n, 1, 0xFFF, "matmul N")
        _check_dim(k, 1, 0xFFF, "matmul K")
        if b.dtype == "fp32":
            op, flags = Op.MATMUL_BF16, MM_SRC1_FP32
        elif b.dtype == "bf16" or b.dtype in _QUANT_DTYPES:
            if b.dtype in _QUANT_DTYPES and k % GROUP_SIZE != 0:
                raise ValueError(f"Quantized matmul ({b.dtype}) requires K % {GROUP_SIZE} == 0, got K={k}")
            op, flags = _matmul_op_and_flags(b.dtype)
        else:
            raise ValueError(f"Unsupported matmul b.dtype: {b.dtype!r}")
        flags |= (
            (MM_TRANSPOSE_B if transpose_b else 0)
            | (MM_ACCUMULATE if accumulate else 0)
            | (MM_OUT_FP32 if out.dtype == "fp32" else 0)
        )
        self._prog.append(Inst(op, flags=flags, dst=out.addr, src0=a.addr, src1=b.addr, dim0=m, dim1=n, dim2=k))

    def vec(
        self,
        vec_op: VecOp | str,
        src0: SramBuf,
        out: SramBuf,
        src1: SramBuf | None = None,
        *,
        auto_chunk: bool = True,
    ) -> None:
        sub = VecOp[vec_op.upper()] if isinstance(vec_op, str) else VecOp(vec_op)
        self._check_sram(src0, "src0")
        self._check_sram(out, "out")
        if src0.dtype not in _FLOAT_DTYPES or out.dtype not in _FLOAT_DTYPES or src0.numel != out.numel:
            raise ValueError(f"vec({sub.name}) invalid src0={src0.shape}/{src0.dtype} or out={out.shape}/{out.dtype}")
        flags = (VEC_SRC0_FP32 if src0.dtype == "fp32" else 0) | (VEC_DST_FP32 if out.dtype == "fp32" else 0)
        if sub in (VecOp.ADD, VecOp.SUB, VecOp.MUL, VecOp.SCALE):
            if src1 is None:
                raise ValueError(f"vec({sub.name}) requires src1")
            self._check_sram(src1, "src1")
            if (
                src1.dtype not in _FLOAT_DTYPES
                or (sub == VecOp.SCALE and src1.numel != 1)
                or (sub != VecOp.SCALE and src1.numel != src0.numel)
            ):
                raise ValueError(f"vec({sub.name}) incompatible src1={src1.shape}/{src1.dtype} for src0={src0.shape}")
            flags |= VEC_SRC1_FP32 if src1.dtype == "fp32" else 0
        elif src1 is not None:
            raise ValueError(f"Unary vec({sub.name}) does not accept src1")
        n_elem = src0.numel
        s1_addr = 0 if src1 is None else src1.addr
        if auto_chunk:
            _emit_ew(self._prog, sub, dst=out.addr, src0=src0.addr, src1=s1_addr, n_elem=n_elem, flags=flags)
            return
        _check_dim(n_elem, 1, 0xFFFF, f"vec({sub.name}) n_elem")
        if n_elem <= 0xFFF:
            d0, d1 = 1, n_elem
        elif src0.ndim >= 2 and src0.shape[-1] <= 0xFFF and (n_elem // src0.shape[-1]) <= 0xFFFF:
            d0, d1 = n_elem // src0.shape[-1], src0.shape[-1]
        else:
            d1 = next((c for c in range(min(0xFFF, n_elem), 0, -1) if n_elem % c == 0 and n_elem // c <= 0xFFFF), 0)
            if d1 == 0:
                raise ValueError(f"Cannot pack n_elem={n_elem} into single VEC_ELEMWISE (use auto_chunk=True)")
            d0 = n_elem // d1
        self._prog.append(
            Inst(Op.VEC_ELEMWISE, flags=flags, subop=int(sub), dst=out.addr, src0=src0.addr, src1=s1_addr, dim0=d0, dim1=d1)
        )

    def add(self, a: SramBuf, b: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.ADD, a, out, b, auto_chunk=auto_chunk)

    def sub(self, a: SramBuf, b: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.SUB, a, out, b, auto_chunk=auto_chunk)

    def mul(self, a: SramBuf, b: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.MUL, a, out, b, auto_chunk=auto_chunk)

    def scale(self, a: SramBuf, scalar: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.SCALE, a, out, scalar, auto_chunk=auto_chunk)

    def silu(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.SILU, x, out, auto_chunk=auto_chunk)

    def gelu(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.GELU, x, out, auto_chunk=auto_chunk)

    def relu(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.RELU, x, out, auto_chunk=auto_chunk)

    def sigmoid(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.SIGMOID, x, out, auto_chunk=auto_chunk)

    def exp(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.EXP, x, out, auto_chunk=auto_chunk)

    def copy(self, x: SramBuf, out: SramBuf, *, auto_chunk: bool = True) -> None:
        self.vec(VecOp.COPY, x, out, auto_chunk=auto_chunk)

    def _rows_cols(self, x: SramBuf, op: str) -> tuple[int, int]:
        cols = x.shape[-1]
        rows = x.numel // cols
        _check_dim(rows, 1, 0xFFFF, f"{op} rows")
        _check_dim(cols, 1, 0xFFF, f"{op} cols")
        return rows, cols

    def reduce(
        self,
        red_op: ReduceOp | str,
        x: SramBuf,
        out: SramBuf,
        *,
        w: SramBuf | None = None,
        eps_exp: int = 5,
    ) -> None:
        sub = ReduceOp[red_op.upper()] if isinstance(red_op, str) else ReduceOp(red_op)
        self._check_bf16(f"reduce({sub.name})", ("x", x), ("out", out))
        rows, cols = self._rows_cols(x, f"reduce({sub.name})")
        s1_addr, d2 = 0, 0
        if sub == ReduceOp.RMSNORM:
            if w is None:
                raise ValueError("rmsnorm requires weight buffer w")
            self._check_bf16("rmsnorm", ("w", w))
            _check_dim(eps_exp, 1, 8, "rmsnorm eps_exp")
            if out.numel != x.numel or w.numel != cols:
                raise ValueError(f"rmsnorm shape mismatch: x={x.shape}, w={w.shape}, out={out.shape}")
            s1_addr, d2 = w.addr, eps_exp
        elif sub == ReduceOp.SOFTMAX:
            if out.numel != x.numel:
                raise ValueError(f"softmax shape mismatch: x={x.shape}, out={out.shape}")
        elif out.numel != rows:
            raise ValueError(f"reduce({sub.name}) expects out.numel=={rows}, got {out.shape}")
        self._prog.append(
            Inst(Op.VEC_REDUCE, subop=int(sub), dst=out.addr, src0=x.addr, src1=s1_addr, dim0=rows, dim1=cols, dim2=d2)
        )

    def rmsnorm(self, x: SramBuf, w: SramBuf, out: SramBuf, eps_exp: int = 5) -> None:
        self.reduce(ReduceOp.RMSNORM, x, out, w=w, eps_exp=eps_exp)

    def softmax(self, x: SramBuf, out: SramBuf) -> None:
        self.reduce(ReduceOp.SOFTMAX, x, out)

    def rope(self, x: SramBuf, cos_sin: SramBuf, out: SramBuf) -> None:
        self._check_bf16("rope", ("x", x), ("cos_sin", cos_sin), ("out", out))
        n_h, hd = self._rows_cols(x, "rope")
        if hd % 2 != 0 or hd > 0xFFE or cos_sin.numel != hd or out.numel != x.numel:
            raise ValueError(f"rope shape mismatch: x={x.shape}, cos_sin={cos_sin.shape}, out={out.shape}")
        self._prog.append(Inst(Op.ROPE, dst=out.addr, src0=x.addr, src1=cos_sin.addr, dim0=n_h, dim1=hd))

    def conv_step(self, x: SramBuf, w_state: SramBuf, out: SramBuf, kernel_size: int) -> None:
        self._check_bf16("conv_step", ("x", x), ("w_state", w_state), ("out", out))
        c = x.numel
        _check_dim(c, 1, 0xFFFF, "conv_step c")
        _check_dim(kernel_size, 1, 0xFFF, "conv_step kernel_size")
        if out.numel != c or w_state.numel < c * (2 * kernel_size - 1):
            raise ValueError(
                f"conv_step size mismatch: c={c}, k={kernel_size}, w_state={w_state.shape}, out={out.shape}"
            )
        self._prog.append(Inst(Op.CONV_STEP, dst=out.addr, src0=x.addr, src1=w_state.addr, dim0=c, dim1=kernel_size))

    def ssm_step(self, params: SramBuf, state: SramBuf, out: SramBuf) -> None:
        self._check_bf16("ssm_step", ("params", params), ("out", out))
        self._check_sram(state, "state")
        d = state.numel
        _check_dim(d, 1, 0xFFFF, "ssm_step d")
        if state.dtype != "fp32" or params.numel != 4 * d or out.numel != d:
            raise ValueError(
                f"ssm_step mismatch: params={params.shape}, state={state.shape}/{state.dtype}, out={out.shape}"
            )
        self._prog.append(Inst(Op.SSM_STEP, dst=out.addr, src0=params.addr, src1=state.addr, dim0=d))

    def resize_pool(self, pool_op: PoolOp | str, x: SramBuf, out: SramBuf, factor: int) -> None:
        sub = PoolOp[pool_op.upper()] if isinstance(pool_op, str) else PoolOp(pool_op)
        self._check_bf16(f"resize_pool({sub.name})", ("x", x), ("out", out))
        if x.ndim != 2 or out.ndim != 2:
            raise ValueError(f"resize_pool requires 2D buffers, got x={x.shape}, out={out.shape}")
        h, w = x.shape
        _check_dim(h, 1, 0xFFFF, "resize_pool h")
        _check_dim(w, 1, 0xFFF, "resize_pool w")
        _check_dim(factor, 1, 0xFFF if sub == PoolOp.BILINEAR else 255, f"resize_pool({sub.name}) factor")
        exp_sh = (h * factor, w * factor) if sub == PoolOp.BILINEAR else (h // factor, w // factor)
        _check_dim(exp_sh[0], 1, 0xFFFF, f"resize_pool({sub.name}) oh")
        _check_dim(exp_sh[1], 1, 0xFFFF, f"resize_pool({sub.name}) ow")
        if out.shape != exp_sh:
            raise ValueError(f"resize_pool({sub.name}) expected out shape {exp_sh}, got {out.shape}")
        self._prog.append(Inst(Op.RESIZE_POOL, subop=int(sub), dst=out.addr, src0=x.addr, dim0=h, dim1=w, dim2=factor))


_BACKEND_CONST_OWNER: weakref.WeakKeyDictionary[Any, tuple[CompiledKernel, int | None]] = (
    weakref.WeakKeyDictionary()
)


def _get_const_owner(backend: Any) -> tuple[CompiledKernel | None, int | None]:
    try:
        return _BACKEND_CONST_OWNER.get(backend, (None, None))
    except TypeError:
        return (None, None)


def _clear_const_owner(backend: Any) -> None:
    try:
        _BACKEND_CONST_OWNER.pop(backend, None)
    except TypeError:
        pass


def _set_const_owner(backend: Any, kernel: CompiledKernel, seq: int | None) -> None:
    try:
        _BACKEND_CONST_OWNER[backend] = (kernel, seq)
    except TypeError:
        pass


@dataclass(frozen=True)
class CompiledKernel:
    """Verified binary Velta ISA program compiled from a `@velta.kernel` function."""

    name: str
    program: bytes
    insts: tuple[Inst, ...]
    dram_used: int
    dram_images: tuple[tuple[int, bytes], ...]
    io_addrs: dict[str, int]
    args: dict[str, DramBuf]
    outputs: tuple[str, ...]
    bank_proof: BankConflictProof
    cfg: TileConfig
    _inputs: tuple[str, ...] = ()

    def to_program(self) -> bytes:
        return self.program

    def run(
        self,
        backend: VeltaBackend,
        *,
        upload_constants: bool | None = None,
        **inputs: Any,
    ) -> tuple[dict[str, np.ndarray], ExecResult]:
        bcfg = getattr(backend, "cfg", None)
        if bcfg is not None and (bcfg.sram_kb, bcfg.sram_banks) != (self.cfg.sram_kb, self.cfg.sram_banks):
            raise ValueError(
                f"Backend SRAM ({bcfg.sram_kb}KB/{bcfg.sram_banks}b) != kernel ({self.cfg.sram_kb}KB/{self.cfg.sram_banks}b)"
            )
        unknown = [k for k in inputs if k not in self._inputs]
        if unknown:
            raise KeyError(f"Unexpected input(s) {unknown}; expected {list(self._inputs)}")
        missing = [k for k in self._inputs if k not in inputs]
        if missing:
            raise ValueError(f"Missing required input(s): {missing}")
        owner, saved_seq = _get_const_owner(backend)
        cur_seq = getattr(backend, "_dram_write_seq", None)
        _clear_const_owner(backend)
        skip_upload = (
            (upload_constants is False)
            or (
                upload_constants is None
                and owner is self
                and cur_seq is not None
                and saved_seq is not None
                and cur_seq == saved_seq
            )
        )
        if self.dram_images and not skip_upload:
            for addr, blob in self.dram_images:
                backend.write_dram(addr, blob)
        for name, val in inputs.items():
            buf = self.args[name]
            _, raw = _pack_io_value(val, buf.dtype, buf.shape, f"Input {name!r}")
            backend.write_dram(buf.addr, raw)
        res = backend.execute(self.program, self.dram_used)
        if self.dram_images and upload_constants is not False:
            _set_const_owner(backend, self, getattr(backend, "_dram_write_seq", None))
        out: dict[str, Any] = {}
        for name in self.outputs:
            buf = self.args[name]
            raw = backend.read_dram(buf.addr, buf.nbytes)
            out[name] = (
                unpack_blocks(raw, buf.dtype, buf.shape)
                if buf.dtype in _QUANT_DTYPES
                else _decode_typed(raw, buf.shape, buf.dtype)
            )
        return out, res


class KernelDef:
    """Wrapper returned by `@velta.kernel` supporting `.compile(...)`."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.name = fn.__name__
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def compile(
        self,
        *args: Any,
        cfg: TileConfig = EDGE_LPDDR5X_CFG,
        verify: bool = True,
        align: int = 16,
        **kwargs: Any,
    ) -> CompiledKernel:
        ctx = KernelCtx(cfg=cfg, align=align)
        self.fn(ctx, *args, **kwargs)
        if not ctx._prog or ctx._prog[-1].op != Op.HALT:
            ctx._prog.append(Inst(Op.HALT))
        program = encode_program(ctx._prog)
        proof = verify_program_zero_bank_conflicts(ctx._prog, cfg)
        if verify:
            proof.raise_if_failed()
        return CompiledKernel(
            name=self.name,
            program=program,
            insts=tuple(ctx._prog),
            dram_used=ctx._dram_cursor,
            dram_images=tuple(ctx._dram_images),
            io_addrs=dict(ctx._io_addrs),
            args=dict(ctx._args),
            outputs=tuple(ctx._outputs),
            bank_proof=proof,
            cfg=cfg,
            _inputs=tuple(ctx._inputs),
        )


def kernel(fn: Callable[..., Any]) -> KernelDef:
    """Decorate a Python function `fn(k: KernelCtx, ...)` as a compilable Velta kernel."""
    return KernelDef(fn)
