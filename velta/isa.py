"""Velta minimal 8-opcode, fixed 128-bit (16-byte) ISA."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag

from velta.quant import tensor_nbytes

ISA_VERSION = "v0.2"
INST_BYTES = 16


class Op(IntEnum):
    DMA = 0x0
    GEMM = 0x1
    ALU = 0x2
    SFU = 0x3
    REDUCE = 0x4
    WAIT = 0x5
    LOOP = 0x6
    HALT = 0x7


class DmaOp(IntEnum):
    LOAD_1D = 0
    STORE_1D = 1
    LOAD_2D = 2
    STORE_2D = 3
    GATHER = 4


class GemmFmt(IntEnum):
    MX4 = 0
    MX8 = 1
    BF16 = 2


class GemmFlag(IntFlag):
    NONE = 0
    ACCUMULATE = 1 << 0
    OUT_FP32 = 1 << 1
    TRANSPOSE_B = 1 << 2
    SRC1_FP32 = 1 << 3


class AluOp(IntEnum):
    ADD = 0
    SUB = 1
    MUL = 2
    MAX = 3
    MIN = 4
    NEG = 5
    ABS = 6
    COPY = 7
    CAST = 8


class SfuOp(IntEnum):
    EXP2 = 0
    RECIP = 1
    RSQRT = 2


class ReduceOp(IntEnum):
    SUM = 0
    MAX = 1


class VecFlag(IntFlag):
    NONE = 0
    SRC0_FP32 = 1 << 0
    SRC1_FP32 = 1 << 1
    OUT_FP32 = 1 << 2


class Bcast(IntEnum):
    ELEM = 0
    SCALAR = 1
    ROW = 2
    COL = 3


class WaitFlag(IntFlag):
    WAIT_DMA = 1
    WAIT_COMP = 2
    WAIT_ALL = 3


_SUBOP_ENUM = {Op.DMA: DmaOp, Op.GEMM: GemmFmt, Op.ALU: AluOp, Op.SFU: SfuOp, Op.REDUCE: ReduceOp}
# ALU ops that read only src0.
ALU_UNARY = frozenset({AluOp.NEG, AluOp.ABS, AluOp.COPY, AluOp.CAST})


def vec_flags(src0_fp32: bool = False, src1_fp32: bool = False, out_fp32: bool = False) -> int:
    return VecFlag.SRC0_FP32 * bool(src0_fp32) | VecFlag.SRC1_FP32 * bool(src1_fp32) | VecFlag.OUT_FP32 * bool(out_fp32)


def gemm_flags(
    accumulate: bool = False, out_fp32: bool = False, transpose_b: bool = False, src1_fp32: bool = False
) -> int:
    flags = GemmFlag.ACCUMULATE * bool(accumulate) | GemmFlag.OUT_FP32 * bool(out_fp32)
    return flags | GemmFlag.TRANSPOSE_B * bool(transpose_b) | GemmFlag.SRC1_FP32 * bool(src1_fp32)


def _u(name: str, val: object, hi: int, lbl: object, lo: int = 0) -> int:
    """Check that an instruction field is an int in [lo, hi] and return it."""
    if isinstance(val, bool):
        raise TypeError(f"ISA {name} must be an integer for {lbl}, got bool")
    iv = operator.index(val)
    if not (lo <= iv <= hi):
        raise ValueError(f"ISA {name} out of range for {lbl}: {iv} (expected {lo}..0x{hi:X})")
    return iv


def _check_semantic(op: Op, flags: int, subop: int, slot: int, dim0: int, dim2: int) -> None:
    """Raise ValueError for a header or field combination the hardware rejects."""
    if op in _SUBOP_ENUM:
        _SUBOP_ENUM[op](subop)
    elif subop != 0:
        raise ValueError(f"ISA subop must be 0 for {op.name}, got {subop}")
    if op not in (Op.DMA, Op.WAIT) and slot != 0:
        raise ValueError(f"ISA slot must be 0 for {op.name}, got {slot}")
    if op == Op.DMA and (flags != 0 or slot > 3):
        raise ValueError(f"ISA invalid DMA header: flags={flags} (expected 0), slot={slot} (expected 0..3)")
    elif op == Op.GEMM:
        if subop != GemmFmt.BF16 and (flags & (GemmFlag.TRANSPOSE_B | GemmFlag.SRC1_FP32)):
            raise ValueError("ISA TRANSPOSE_B and SRC1_FP32 are only valid for GemmFmt.BF16")
        if (flags & GemmFlag.ACCUMULATE) and not (flags & GemmFlag.OUT_FP32):
            raise ValueError("ISA GEMM ACCUMULATE requires OUT_FP32")
    elif op == Op.ALU:
        if flags > 0x7:
            raise ValueError(f"ISA flags out of range for ALU: {flags} (expected 0..7)")
        Bcast(dim2)
    elif op in (Op.SFU, Op.REDUCE) and flags not in (0, 1, 4, 5):
        raise ValueError(f"ISA flags invalid for {op.name}: {flags} (expected 0, 1, 4, or 5)")
    elif op == Op.WAIT and not (1 <= flags <= 3):
        raise ValueError(f"ISA flags out of range for WAIT: {flags} (expected 1..3)")
    elif op == Op.LOOP and (flags != 0 or dim0 < 1):
        raise ValueError(f"ISA invalid LOOP: flags={flags} (expected 0), count={dim0} (expected >= 1)")
    elif op == Op.HALT and flags != 0:
        raise ValueError(f"ISA flags must be 0 for HALT, got {flags}")


def _le(value: int, nbytes: int) -> bytes:
    return value.to_bytes(nbytes, "little")


def _from_le(raw: bytes) -> int:
    return int.from_bytes(raw, "little")


@dataclass(frozen=True, slots=True)
class Inst:
    """Single 128-bit Velta instruction.

    DMA instructions use format B (sram_addr, dram_addr, size, stride). All others use
    format A (dst, src0, src1, dim0, dim1, dim2). See docs/isa.md.
    """

    op: Op
    flags: int = 0
    subop: int = 0
    slot: int = 0
    dst: int = 0
    src0: int = 0
    src1: int = 0
    dim0: int = 0
    dim1: int = 0
    dim2: int = 0
    sram_addr: int = 0
    dram_addr: int = 0
    size: int = 0
    stride: int = 0

    def encode(self) -> bytes:
        lbl = getattr(self.op, "name", self.op)
        op_e = Op(_u("op", self.op, 0x7, lbl))
        name = op_e.name
        flags = _u("flags", self.flags, 0xF, name)
        subop = _u("subop", self.subop, 0xF, name)
        slot = _u("slot", self.slot, 0xF, name)
        hdr = bytes((op_e | (flags << 4), subop | (slot << 4)))
        if op_e == Op.DMA:
            for k in ("dst", "src0", "src1", "dim0", "dim1", "dim2"):
                if _u(k, getattr(self, k), 0xFFFFFF, name) != 0:
                    raise ValueError(f"ISA {k} must be 0 for DMA")
            _check_semantic(op_e, flags, subop, slot, 0, 0)
            sram_addr = _u("sram_addr", self.sram_addr, 0xFFFFFF, name)
            dram_addr = _u("dram_addr", self.dram_addr, 0xFFFFFFFFFF, name)
            size = _u("size", self.size, 0xFFFFFF, name)
            stride = _u("stride", self.stride, 0xFFFFFF, name)
            return hdr + _le(sram_addr, 3) + _le(dram_addr, 5) + _le(size, 3) + _le(stride, 3)
        for k in ("sram_addr", "dram_addr", "size", "stride"):
            if _u(k, getattr(self, k), 0xFFFFFFFFFF, name) != 0:
                raise ValueError(f"ISA {k} must be 0 for {name}")
        dst = _u("dst", self.dst, 0xFFFFFF, name)
        src0 = _u("src0", self.src0, 0xFFFFFF, name)
        src1 = _u("src1", self.src1, 0xFFFFFF, name)
        dim0 = _u("dim0", self.dim0, 0xFFFF, name)
        dim1 = _u("dim1", self.dim1, 0xFFF, name)
        dim2 = _u("dim2", self.dim2, 0xFFF, name)
        _check_semantic(op_e, flags, subop, slot, dim0, dim2)
        dims = _le(dim0, 2) + _le(dim1 | (dim2 << 12), 3)
        return hdr + _le(dst, 3) + _le(src0, 3) + _le(src1, 3) + dims

    @classmethod
    def decode(cls, raw: bytes | bytearray | memoryview) -> Inst:
        b = bytes(raw)
        if len(b) != INST_BYTES:
            raise ValueError(f"Expected {INST_BYTES}-byte instruction, got {len(b)}")
        op = Op(b[0] & 0xF)
        flags = (b[0] >> 4) & 0xF
        subop = b[1] & 0xF
        slot = (b[1] >> 4) & 0xF
        if op == Op.DMA:
            _check_semantic(op, flags, subop, slot, 0, 0)
            return cls(
                op=op, flags=flags, subop=subop, slot=slot, sram_addr=_from_le(b[2:5]), dram_addr=_from_le(b[5:10]),
                size=_from_le(b[10:13]), stride=_from_le(b[13:16]),
            )
        dim0 = _from_le(b[11:13])
        dim12 = _from_le(b[13:16])
        dim1 = dim12 & 0xFFF
        dim2 = (dim12 >> 12) & 0xFFF
        _check_semantic(op, flags, subop, slot, dim0, dim2)
        return cls(
            op=op, flags=flags, subop=subop, slot=slot, dst=_from_le(b[2:5]), src0=_from_le(b[5:8]),
            src1=_from_le(b[8:11]), dim0=dim0, dim1=dim1, dim2=dim2,
        )


def encode_program(insts: Sequence[Inst]) -> bytes:
    return b"".join(i.encode() for i in insts)


def decode_program(raw: bytes | bytearray | memoryview) -> list[Inst]:
    mv = memoryview(raw)
    if len(mv) % INST_BYTES != 0:
        raise ValueError(f"Program length {len(mv)} is not a multiple of {INST_BYTES} bytes")
    return [Inst.decode(mv[i : i + INST_BYTES]) for i in range(0, len(mv), INST_BYTES)]


def _pack_2d(hi: int, lo: int, name: str) -> int:
    """The 24-bit size field of a 2-D or gather DMA: 12-bit row count, 12-bit row bytes."""
    return (_u("rows", hi, 0xFFF, name) << 12) | _u("row_bytes", lo, 0xFFF, name)


def _dma(subop: DmaOp, sram_addr: int, dram_addr: int, size: int, stride: int, slot: int) -> Inst:
    return Inst(Op.DMA, subop=subop, slot=slot, sram_addr=sram_addr, dram_addr=dram_addr, size=size, stride=stride)


def dma_load(sram_addr: int, dram_addr: int, size: int, slot: int = 0) -> Inst:
    return _dma(DmaOp.LOAD_1D, sram_addr, dram_addr, size, 0, slot)


def dma_store(sram_addr: int, dram_addr: int, size: int, slot: int = 0) -> Inst:
    return _dma(DmaOp.STORE_1D, sram_addr, dram_addr, size, 0, slot)


def dma_load_2d(sram_addr: int, dram_addr: int, rows: int, row_bytes: int, stride: int, slot: int = 0) -> Inst:
    size = _pack_2d(rows, row_bytes, "LOAD_2D")
    return _dma(DmaOp.LOAD_2D, sram_addr, dram_addr, size, stride, slot)


def dma_store_2d(sram_addr: int, dram_addr: int, rows: int, row_bytes: int, stride: int, slot: int = 0) -> Inst:
    size = _pack_2d(rows, row_bytes, "STORE_2D")
    return _dma(DmaOp.STORE_2D, sram_addr, dram_addr, size, stride, slot)


def dma_gather(sram_addr: int, dram_addr: int, n_idx: int, row_bytes: int, idx_sram_addr: int, slot: int = 0) -> Inst:
    size = _pack_2d(n_idx, row_bytes, "GATHER")
    return _dma(DmaOp.GATHER, sram_addr, dram_addr, size, idx_sram_addr, slot)


def gemm(dst: int, src0: int, src1: int, m: int, n: int, k: int, fmt: GemmFmt, flags: int = 0) -> Inst:
    return Inst(Op.GEMM, flags=flags, subop=fmt, dst=dst, src0=src0, src1=src1, dim0=m, dim1=n, dim2=k)


def alu(
    subop: AluOp, dst: int, src0: int, src1: int = 0, rows: int = 1, cols: int = 1,
    bcast: Bcast = Bcast.ELEM, flags: int = 0,
) -> Inst:
    return Inst(Op.ALU, flags=flags, subop=subop, dst=dst, src0=src0, src1=src1, dim0=rows, dim1=cols, dim2=bcast)


def sfu(subop: SfuOp, dst: int, src0: int, rows: int = 1, cols: int = 1, flags: int = 0) -> Inst:
    return Inst(Op.SFU, flags=flags, subop=subop, dst=dst, src0=src0, dim0=rows, dim1=cols)


def reduce(subop: ReduceOp, dst: int, src0: int, rows: int = 1, cols: int = 1, flags: int = 0) -> Inst:
    return Inst(Op.REDUCE, flags=flags, subop=subop, dst=dst, src0=src0, dim0=rows, dim1=cols)


def wait_dma(slot_mask: int = 0) -> Inst:
    return Inst(Op.WAIT, flags=WaitFlag.WAIT_DMA, slot=slot_mask)


def wait_comp() -> Inst:
    return Inst(Op.WAIT, flags=WaitFlag.WAIT_COMP)


def wait_all(slot_mask: int = 0) -> Inst:
    return Inst(Op.WAIT, flags=WaitFlag.WAIT_ALL, slot=slot_mask)


def loop(target_pc: int, count: int) -> Inst:
    return Inst(Op.LOOP, dst=target_pc, dim0=count)


def halt() -> Inst:
    return Inst(Op.HALT)


def _dma_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    sub = DmaOp(inst.subop)
    if sub in (DmaOp.LOAD_1D, DmaOp.STORE_1D):
        return [(inst.sram_addr, inst.size)] if inst.size > 0 else []
    rows = (inst.size >> 12) & 0xFFF
    nbytes = rows * (inst.size & 0xFFF)
    if nbytes == 0:
        return []
    if sub == DmaOp.GATHER:
        # The gather's index list sits in SRAM at `stride`, 4 bytes per row.
        return [(inst.sram_addr, nbytes), (inst.stride, rows * 4)]
    return [(inst.sram_addr, nbytes)]


def _gemm_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    m, n, k = inst.dim0, inst.dim1, inst.dim2
    fmt = GemmFmt(inst.subop)
    if fmt == GemmFmt.BF16:
        w_bytes = n * k * (4 if inst.flags & GemmFlag.SRC1_FP32 else 2)
    else:
        w_bytes = tensor_nbytes((n, k), fmt.name.lower())
    out_fp32 = inst.flags & (GemmFlag.OUT_FP32 | GemmFlag.ACCUMULATE)
    out_bytes = m * n * (4 if out_fp32 else 2)
    return [(inst.src0, m * k * 2), (inst.src1, w_bytes), (inst.dst, out_bytes)]


def _vec_sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    rows, cols = inst.dim0, inst.dim1
    src0_bytes = 4 if inst.flags & VecFlag.SRC0_FP32 else 2
    out_bytes = 4 if inst.flags & VecFlag.OUT_FP32 else 2
    out_count = rows if inst.op == Op.REDUCE else rows * cols
    ranges = [(inst.src0, rows * cols * src0_bytes), (inst.dst, out_count * out_bytes)]
    if inst.op == Op.ALU and AluOp(inst.subop) not in ALU_UNARY:
        bcast = Bcast(inst.dim2)
        counts = {Bcast.ELEM: rows * cols, Bcast.SCALAR: 1, Bcast.ROW: rows, Bcast.COL: cols}
        src1_bytes = 4 if inst.flags & VecFlag.SRC1_FP32 else 2
        ranges.append((inst.src1, counts[bcast] * src1_bytes))
    return ranges


def sram_ranges(inst: Inst) -> list[tuple[int, int]]:
    """The (address, bytes) SRAM ranges an instruction reads or writes."""
    if inst.op == Op.DMA:
        return _dma_sram_ranges(inst)
    if inst.op == Op.GEMM:
        return _gemm_sram_ranges(inst)
    if inst.op in (Op.ALU, Op.SFU, Op.REDUCE):
        return _vec_sram_ranges(inst)
    return []
