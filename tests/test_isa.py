"""Instruction encoding: bit layout, round trips, and validation."""

from __future__ import annotations

import pytest

from velta.isa import (
    INST_BYTES,
    ISA_VERSION,
    AluOp,
    Bcast,
    DmaOp,
    GemmFlag,
    GemmFmt,
    Inst,
    Op,
    ReduceOp,
    SfuOp,
    VecFlag,
    WaitFlag,
    alu,
    decode_program,
    dma_gather,
    dma_load,
    dma_load_2d,
    dma_store,
    dma_store_2d,
    encode_program,
    gemm,
    halt,
    loop,
    reduce,
    sfu,
    wait_all,
    wait_comp,
    wait_dma,
)


def _bits(word: int, lsb: int, width: int) -> int:
    return (word >> lsb) & ((1 << width) - 1)


def test_isa_version_and_instruction_size() -> None:
    assert ISA_VERSION == "v0.2"
    assert INST_BYTES == 16


def test_dma_load_bit_layout() -> None:
    # Unified [15:0] header plus Format B (40-bit DRAM address).
    inst = dma_load(sram_addr=0x123456, dram_addr=0xAB_CDEF_0123, size=0x654321, slot=3)
    raw = inst.encode()
    assert len(raw) == 16
    word = int.from_bytes(raw, "little")
    assert _bits(word, 0, 4) == Op.DMA
    assert _bits(word, 4, 4) == 0
    assert _bits(word, 8, 4) == DmaOp.LOAD_1D
    assert _bits(word, 12, 4) == 3
    assert _bits(word, 16, 24) == 0x123456
    assert _bits(word, 40, 40) == 0xAB_CDEF_0123
    assert _bits(word, 80, 24) == 0x654321
    assert _bits(word, 104, 24) == 0
    assert Inst.decode(raw) == inst


def test_gemm_bit_layout() -> None:
    # Format A.
    flags = GemmFlag.ACCUMULATE | GemmFlag.OUT_FP32 | GemmFlag.TRANSPOSE_B | GemmFlag.SRC1_FP32
    inst = gemm(
        dst=0x112233, src0=0x445566, src1=0x778899, m=0xABCD, n=0x123, k=0x456,
        fmt=GemmFmt.BF16, flags=flags,
    )
    word = int.from_bytes(inst.encode(), "little")
    assert _bits(word, 0, 4) == Op.GEMM
    assert _bits(word, 4, 4) == 0xF
    assert _bits(word, 8, 4) == GemmFmt.BF16
    assert _bits(word, 12, 4) == 0
    assert _bits(word, 16, 24) == 0x112233
    assert _bits(word, 40, 24) == 0x445566
    assert _bits(word, 64, 24) == 0x778899
    assert _bits(word, 88, 16) == 0xABCD
    assert _bits(word, 104, 12) == 0x123
    assert _bits(word, 116, 12) == 0x456
    assert Inst.decode(inst.encode()) == inst


def test_wait_bit_layout() -> None:
    # The header flags hold the WaitFlag; the slot field holds a 4-bit DMA mask.
    inst = wait_all(0b0101)
    word = int.from_bytes(inst.encode(), "little")
    assert _bits(word, 0, 4) == Op.WAIT
    assert _bits(word, 4, 4) == WaitFlag.WAIT_ALL
    assert _bits(word, 12, 4) == 0b0101
    assert Inst.decode(inst.encode()) == inst


def test_every_opcode_and_subop_round_trips() -> None:
    insts: list[Inst] = [
        dma_load(0x100, 0x2000, 4096, slot=0),
        dma_store(0x200, 0x4000, 2048, slot=1),
        dma_load_2d(0x300, 0x8000, rows=16, row_bytes=128, stride=512, slot=2),
        dma_store_2d(0x400, 0x9000, rows=8, row_bytes=64, stride=256, slot=3),
        dma_gather(0x500, 0xA000, n_idx=12, row_bytes=64, idx_sram_addr=0x600, slot=1),
    ]
    for fmt in GemmFmt:
        insts.append(gemm(0x1000, 0x2000, 0x3000, 4, 32, 64, fmt=fmt, flags=GemmFlag.OUT_FP32))
    for op in AluOp:
        for bcast in Bcast:
            insts.append(
                alu(op, 0x100, 0x200, 0x300, rows=4, cols=8, bcast=bcast, flags=VecFlag.OUT_FP32)
            )
    for op in SfuOp:
        sfu_flags = VecFlag.SRC0_FP32 | VecFlag.OUT_FP32
        insts.append(sfu(op, 0x100, 0x200, rows=2, cols=16, flags=sfu_flags))
    for op in ReduceOp:
        insts.append(reduce(op, 0x100, 0x200, rows=3, cols=32, flags=VecFlag.OUT_FP32))
    insts += [
        wait_dma(0),
        wait_dma(0b1010),
        wait_comp(),
        wait_all(0b0101),
        loop(target_pc=2, count=10),
        halt(),
    ]
    blob = encode_program(insts)
    assert len(blob) == len(insts) * INST_BYTES
    assert decode_program(blob) == insts


@pytest.mark.parametrize(
    "make_inst",
    [
        pytest.param(lambda: Inst(Op.HALT, flags=True), id="bool-flags"),
        pytest.param(lambda: dma_load(True, 0, 16), id="bool-sram-addr"),
        pytest.param(lambda: dma_load(0, 0, 16.5), id="float-size"),
        pytest.param(lambda: gemm(0, 0, 0, 1, 1, 32, GemmFmt.MX4, True), id="bool-gemm-flags"),
        pytest.param(lambda: alu(AluOp.ADD, 0, 0, 0, rows=False), id="bool-rows"),
    ],
)
def test_encode_rejects_bool_and_float_fields(make_inst) -> None:
    with pytest.raises(TypeError):
        make_inst().encode()


def test_dma_load_2d_rejects_bool_rows() -> None:
    with pytest.raises(TypeError):
        dma_load_2d(0, 0, rows=True, row_bytes=16, stride=16)


def test_dma_load_2d_rejects_too_many_rows() -> None:
    with pytest.raises(ValueError):
        dma_load_2d(0, 0, rows=0x1000, row_bytes=16, stride=16)


@pytest.mark.parametrize(
    "make_inst",
    [
        pytest.param(lambda: Inst(Op.DMA, subop=5), id="dma-bad-subop"),
        pytest.param(lambda: dma_load(0, 0, 16, slot=4), id="dma-slot-4"),
        pytest.param(lambda: dma_load(0x1000000, 0, 16), id="sram-addr-over-24-bits"),
        pytest.param(lambda: dma_load(0, 1 << 40, 16), id="dram-addr-over-40-bits"),
        pytest.param(lambda: Inst(Op.DMA, subop=0, dst=16), id="dma-with-format-a-field"),
        pytest.param(lambda: Inst(Op.GEMM, subop=3), id="gemm-bad-fmt"),
        pytest.param(
            lambda: gemm(0, 0, 0, 1, 1, 32, fmt=GemmFmt.MX4, flags=GemmFlag.TRANSPOSE_B),
            id="mx4-transpose-b",
        ),
        pytest.param(
            lambda: gemm(0, 0, 0, 1, 1, 32, fmt=GemmFmt.MX8, flags=GemmFlag.SRC1_FP32),
            id="mx8-src1-fp32",
        ),
        pytest.param(lambda: gemm(0, 0, 0, 0x10000, 1, 32, GemmFmt.MX4), id="gemm-m-over-16-bits"),
        pytest.param(lambda: gemm(0, 0, 0, 1, 0x1000, 32, GemmFmt.MX4), id="gemm-n-over-12-bits"),
        pytest.param(lambda: Inst(Op.GEMM, sram_addr=16), id="gemm-with-format-b-field"),
        pytest.param(lambda: Inst(Op.ALU, subop=9), id="alu-bad-subop"),
        pytest.param(lambda: Inst(Op.ALU, subop=0, dim2=4), id="alu-bad-bcast"),
        pytest.param(lambda: Inst(Op.SFU, subop=3), id="sfu-bad-subop"),
        pytest.param(lambda: Inst(Op.REDUCE, subop=2), id="reduce-bad-subop"),
        pytest.param(lambda: Inst(Op.WAIT, flags=0), id="wait-no-flags"),
        pytest.param(lambda: Inst(Op.WAIT, flags=4), id="wait-bad-flags"),
        pytest.param(lambda: loop(0, 0), id="loop-zero-count"),
    ],
)
def test_encode_rejects_invalid_fields(make_inst) -> None:
    with pytest.raises(ValueError):
        make_inst().encode()


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"\x08" + b"\x00" * 15, id="unknown-opcode"),
        pytest.param(b"\x00" * 15, id="short-instruction"),
    ],
)
def test_decode_rejects_malformed_instruction(raw: bytes) -> None:
    with pytest.raises(ValueError):
        Inst.decode(raw)


def test_decode_program_rejects_partial_instruction() -> None:
    with pytest.raises(ValueError):
        decode_program(b"\x00" * 17)


@pytest.mark.parametrize(
    "inst",
    [
        pytest.param(Inst(Op.DMA, flags=1, subop=DmaOp.LOAD_1D), id="dma-flags"),
        pytest.param(Inst(Op.LOOP, flags=1, dst=0, dim0=1), id="loop-flags"),
        pytest.param(Inst(Op.HALT, flags=1), id="halt-flags"),
        pytest.param(Inst(Op.ALU, flags=8, subop=AluOp.ADD), id="alu-flag-bit-3"),
        pytest.param(
            Inst(Op.SFU, flags=VecFlag.SRC1_FP32, subop=SfuOp.EXP2), id="sfu-src1-flag"
        ),
        pytest.param(
            Inst(Op.REDUCE, flags=VecFlag.SRC1_FP32, subop=ReduceOp.SUM), id="reduce-src1-flag"
        ),
        pytest.param(Inst(Op.WAIT, flags=WaitFlag.WAIT_DMA, subop=1), id="wait-subop"),
        pytest.param(Inst(Op.LOOP, subop=1, dst=0, dim0=1), id="loop-subop"),
        pytest.param(Inst(Op.HALT, subop=1), id="halt-subop"),
        pytest.param(Inst(Op.GEMM, slot=1), id="gemm-slot"),
        pytest.param(Inst(Op.ALU, slot=1), id="alu-slot"),
        pytest.param(Inst(Op.HALT, slot=1), id="halt-slot"),
    ],
)
def test_encode_rejects_reserved_header_bits(inst: Inst) -> None:
    with pytest.raises(ValueError):
        inst.encode()


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(bytes((Op.HALT | (1 << 4), 0)), id="halt-flags"),
        pytest.param(bytes((Op.GEMM, 1 << 4)), id="gemm-slot"),
    ],
)
def test_decode_rejects_reserved_header_bits(header: bytes) -> None:
    with pytest.raises(ValueError):
        Inst.decode(header + b"\x00" * 14)
