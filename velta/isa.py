"""Velta v0.1 minimal 16-opcode, fixed 128-bit (16-byte) ISA encoding.

Every instruction encodes to exactly 16 bytes (little-endian) so the RTL
sequencer decodes in 1 cycle with zero variable-length complexity:

  Format A — Compute / Vector / State / Control (opcodes 0x4..0xF):
    [0]     opcode(4b) | flags(4b)
    [1]     subop(8b)
    [2..4]  dst(24b)   SRAM byte address (up to 16 MB) or LOOP target_pc
    [5..7]  src0(24b)  SRAM byte address
    [8..10] src1(24b)  SRAM byte address
    [11..12] dim0(16b) M / rows / count / aux
    [13..15] dim1(12b) | dim2(12b)   (N | K, packed in 3 bytes)

  Format B — Async DMA (opcodes 0x0..0x3):
    [0]     opcode(4b) | flags(4b)
    [1]     slot(4b)   | fmt(4b)
    [2..4]  sram_addr(24b)
    [5..9]  dram_addr(40b)  DRAM byte address (up to 1 TB)
    [10..12] size(24b)      transfer bytes (or rows:12 | cols:12 for 2D/GATHER)
    [13..15] stride(24b)    2D DRAM row stride or gather index SRAM addr
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import operator


class Op(IntEnum):
    DMA_LOAD = 0x0
    DMA_LOAD_2D = 0x1
    DMA_GATHER = 0x2
    DMA_STORE = 0x3
    MATMUL_MX4 = 0x4
    MATMUL_MX8 = 0x5
    MATMUL_BF16 = 0x6
    VEC_ELEMWISE = 0x7
    VEC_REDUCE = 0x8
    ROPE = 0x9
    CONV_STEP = 0xA
    SSM_STEP = 0xB
    RESIZE_POOL = 0xC
    WAIT = 0xD
    LOOP = 0xE
    HALT = 0xF


class FmtCode(IntEnum):
    BF16 = 0
    MX4 = 1
    INT4 = 2
    MX8 = 3
    INT8 = 4
    FP32 = 5


FMT_TO_CODE = {
    "bf16": FmtCode.BF16,
    "mx4": FmtCode.MX4,
    "int4": FmtCode.INT4,
    "mx8": FmtCode.MX8,
    "int8": FmtCode.INT8,
    "fp32": FmtCode.FP32,
}
CODE_TO_FMT = {int(v): k for k, v in FMT_TO_CODE.items()}


class VecOp(IntEnum):
    ADD = 0
    SUB = 1
    MUL = 2
    SCALE = 3
    SILU = 4
    GELU = 5
    RELU = 6
    SIGMOID = 7
    EXP = 8
    COPY = 9


class ReduceOp(IntEnum):
    RMSNORM = 0
    SOFTMAX = 1
    SUM = 2
    MAX = 3
    MEAN = 4


class PoolOp(IntEnum):
    MAXPOOL = 0
    AVGPOOL = 1
    BILINEAR = 2


# WAIT flags (used with Op.WAIT; aliases WAIT_DMA / WAIT_COMP)
WAIT_DMA = 0x1
WAIT_COMP = 0x2
WAIT_ALL = 0x3

# MATMUL flags
MM_SUBFMT_ALT = 0x1  # INT4 for MATMUL_MX4, INT8 for MATMUL_MX8
MM_SRC1_FP32 = 0x1   # src1 (B) is IEEE-754 FP32 (4B/elem) on MATMUL_BF16 (alias of MM_SUBFMT_ALT)
MM_TRANSPOSE_B = 0x2 # B stored as [K, N] in SRAM (MATMUL_BF16 attention V / recurrent state)
MM_ACCUMULATE = 0x4  # Accumulate into existing FP32 dst buffer
MM_OUT_FP32 = 0x8    # Keep output in FP32 (otherwise round to BF16)

# VEC_ELEMWISE flags (orthogonal FP32 operand/output precision)
VEC_SRC0_FP32 = 0x1  # src0 is IEEE-754 FP32 (4B/elem) instead of BF16
VEC_SRC1_FP32 = 0x2  # src1 is IEEE-754 FP32 (4B/elem) instead of BF16
VEC_DST_FP32 = 0x4   # dst is IEEE-754 FP32 (4B/elem) instead of BF16
VEC_FP32 = VEC_SRC0_FP32 | VEC_SRC1_FP32 | VEC_DST_FP32

DMA_OPS = frozenset({Op.DMA_LOAD, Op.DMA_LOAD_2D, Op.DMA_GATHER, Op.DMA_STORE})


@dataclass(frozen=True)
class Inst:
    """Single 128-bit Velta instruction."""

    op: Op
    flags: int = 0
    subop: int = 0
    # Compute/control fields
    dst: int = 0
    src0: int = 0
    src1: int = 0
    dim0: int = 0
    dim1: int = 0
    dim2: int = 0
    # DMA fields (used when op in DMA_OPS)
    slot: int = 0
    fmt: int = 0
    sram_addr: int = 0
    dram_addr: int = 0
    size: int = 0
    stride: int = 0

    def encode(self) -> bytes:
        """Encode instruction into exact 16-byte little-endian hardware word."""
        op_lbl = getattr(self.op, "name", self.op)

        def _u(name: str, val: object, mask: int) -> int:
            if isinstance(val, bool):
                raise TypeError(f"ISA {name} must be an integer for {op_lbl}, got bool")
            iv = operator.index(val)
            if not (0 <= iv <= mask):
                raise ValueError(f"ISA {name} out of range for {op_lbl}: {iv} (expected 0..0x{mask:X})")
            return iv

        op_code = _u("op", self.op, 0xF)
        flags = _u("flags", self.flags, 0xF)
        b0 = (op_code | (flags << 4)).to_bytes(1, "little")
        if self.op in DMA_OPS:
            slot = _u("slot", self.slot, 0xF)
            fmt = _u("fmt", self.fmt, 0xF)
            sram_addr = _u("sram_addr", self.sram_addr, 0xFFFFFF)
            dram_addr = _u("dram_addr", self.dram_addr, 0xFFFFFFFFFF)
            size = _u("size", self.size, 0xFFFFFF)
            stride = _u("stride", self.stride, 0xFFFFFF)
            b1 = (slot | (fmt << 4)).to_bytes(1, "little")
            return (
                b0
                + b1
                + sram_addr.to_bytes(3, "little")
                + dram_addr.to_bytes(5, "little")
                + size.to_bytes(3, "little")
                + stride.to_bytes(3, "little")
            )
        subop = _u("subop", self.subop, 0xFF)
        dst = _u("dst", self.dst, 0xFFFFFF)
        src0 = _u("src0", self.src0, 0xFFFFFF)
        src1 = _u("src1", self.src1, 0xFFFFFF)
        dim0 = _u("dim0", self.dim0, 0xFFFF)
        dim1 = _u("dim1", self.dim1, 0xFFF)
        dim2 = _u("dim2", self.dim2, 0xFFF)
        b1 = subop.to_bytes(1, "little")
        dims_12 = dim1 | (dim2 << 12)
        return (
            b0
            + b1
            + dst.to_bytes(3, "little")
            + src0.to_bytes(3, "little")
            + src1.to_bytes(3, "little")
            + dim0.to_bytes(2, "little")
            + dims_12.to_bytes(3, "little")
        )

    @classmethod
    def decode(cls, word: bytes) -> Inst:
        """Decode a 16-byte little-endian hardware instruction word."""
        if len(word) != 16:
            raise ValueError(f"Expected 16-byte instruction, got {len(word)}")
        op = Op(word[0] & 0xF)
        flags = (word[0] >> 4) & 0xF
        if op in DMA_OPS:
            return cls(
                op=op,
                flags=flags,
                slot=word[1] & 0xF,
                fmt=(word[1] >> 4) & 0xF,
                sram_addr=int.from_bytes(word[2:5], "little"),
                dram_addr=int.from_bytes(word[5:10], "little"),
                size=int.from_bytes(word[10:13], "little"),
                stride=int.from_bytes(word[13:16], "little"),
            )
        dims_12 = int.from_bytes(word[13:16], "little")
        return cls(
            op=op,
            flags=flags,
            subop=word[1],
            dst=int.from_bytes(word[2:5], "little"),
            src0=int.from_bytes(word[5:8], "little"),
            src1=int.from_bytes(word[8:11], "little"),
            dim0=int.from_bytes(word[11:13], "little"),
            dim1=dims_12 & 0xFFF,
            dim2=(dims_12 >> 12) & 0xFFF,
        )


def encode_program(insts: list[Inst]) -> bytes:
    return b"".join(i.encode() for i in insts)


def decode_program(blob: bytes) -> list[Inst]:
    if len(blob) % 16 != 0:
        raise ValueError(f"Program length {len(blob)} is not a multiple of 16 bytes")
    return [Inst.decode(blob[i : i + 16]) for i in range(0, len(blob), 16)]


# Convenience assembler aliases
def wait_dma(slot_mask: int = 0xF) -> Inst:
    return Inst(op=Op.WAIT, flags=WAIT_DMA, subop=slot_mask)


def wait_comp() -> Inst:
    return Inst(op=Op.WAIT, flags=WAIT_COMP)
