# Velta ISA and memory model

This page describes `ISA_VERSION = "v0.2"` (`velta/isa.py`): 8 opcodes, every instruction
128 bits wide. `velta/isa.py` and `velta/sim.py` are the reference. If this page and the code
disagree, the code wins.

## 1. Tile

A tile has three engines that share an on-chip SRAM scratchpad. The SRAM has 8 equal,
contiguous banks. Its size depends on the config: 1 MB in `RTL_EXACT_CFG` and
`KINTEX7_480T_CFG`, and 4 MB in the hypothetical `EDGE_LPDDR5X_CFG`.

1. **DMA engine.** Four slots (0 to 3). Moves 1D, 2D strided, and gather transfers between
   DRAM (40-bit addresses) and SRAM (24-bit addresses). Runs in parallel with compute.
2. **Matrix engine (`GEMM`).** Multiplies BF16 activations by MX4, MX8, or BF16 weights
   and accumulates in FP32. Speed depends on the config (see section 4).
3. **Vector engine (`ALU`, `SFU`, `REDUCE`).** Elementwise math in BF16 or FP32, three
   special functions (`EXP2`, `RECIP`, `RSQRT`), and row reductions (`SUM`, `MAX`) with
   FP32 accumulation. The compiler builds RMSNorm, softmax, SiLU, RoPE, and SwiGLU from
   these instructions (see the helpers in `velta/ir.py`).

A **bank conflict** happens when the DMA engine and a compute engine use the same SRAM
bank at once. `TileSim` counts conflicts and stalls the DMA. `verify_zero_bank_conflicts`
in `velta/compiler.py` walks the program and flags any compute instruction that touches a
bank used by a DMA that has not been waited on, and the reverse. It does not compare DMAs
with each other or check the order of DRAM reads and writes. It unrolls each `LOOP` at most twice.

## 2. Number formats

MX4 and MX8 follow the idea of the OCP Microscaling (MX) formats: blocks of 32 values
share one 8-bit power-of-two scale (E8M0, bias 127). MX4 elements are FP4 E2M1. MX8
elements are plain INT8 in [-127, 127], with no implied fraction bits. An element's value
is its FP4 or INT8 value times 2^(scale - 127). Each block stores `[scale | data]`. This
byte layout is Velta's own. Do not expect the bytes to match other MX implementations.
`velta/quant.py` is the reference.

| Format | Bytes per 32 values | Bits per value | Layout |
| :--- | :--- | :--- | :--- |
| `mx4` | 17 | 4.25 | 1 byte E8M0 scale (bias 127), then 16 bytes of FP4 E2M1 values, two per byte (low nibble = even index) |
| `mx8` | 33 | 8.25 | 1 byte E8M0 scale (bias 127), then 32 signed INT8 values in [-127, 127] |
| `bf16` | 64 | 16 | Little-endian 16-bit BF16, rounded to nearest even |

## 3. Instruction encoding (little-endian, 16 bytes)

Every instruction starts with a 16-bit header:
`[3:0]` op, `[7:4]` flags, `[11:8]` subop, `[15:12]` slot (DMA slot 0 to 3, or the
4-bit slot mask for `WAIT`).

The other 112 bits use one of two layouts:

- **Format A** (opcodes 0x1 to 0x7): `[39:16]` dst (24 bits), `[63:40]` src0 (24),
  `[87:64]` src1 (24), `[103:88]` dim0 (16), `[115:104]` dim1 (12), `[127:116]` dim2 (12).
- **Format B** (opcode 0x0, DMA): `[39:16]` sram_addr (24), `[79:40]` dram_addr (40),
  `[103:80]` size (24), `[127:104]` stride (24).

| Opcode | Format | Name | Fields and meaning |
| :--- | :--- | :--- | :--- |
| 0x0 | B | `DMA` | `DmaOp`: `LOAD_1D=0`, `STORE_1D=1`, `LOAD_2D=2`, `STORE_2D=3`, `GATHER=4`. 2D: `size=(rows<<12)\|row_bytes`, `stride` = DRAM row stride. `GATHER`: `size=(n_idx<<12)\|row_bytes`, `stride` = SRAM address of `u32` row indices. |
| 0x1 | A | `GEMM` | `dim0=M`, `dim1=N`, `dim2=K`. `GemmFmt`: `MX4=0`, `MX8=1`, `BF16=2`. `GemmFlag`: `ACCUMULATE=1<<0` (add to FP32 `dst`, needs `OUT_FP32`), `OUT_FP32=1<<1`, `TRANSPOSE_B=1<<2` (BF16 only, `B` is `[K, N]`), `SRC1_FP32=1<<3` (BF16 only, `B` stored as FP32). |
| 0x2 | A | `ALU` | `dim0=rows`, `dim1=cols`, `dim2` = broadcast (`ELEM=0`, `SCALAR=1`, `ROW=2`, `COL=3`). `AluOp`: `ADD=0`, `SUB=1`, `MUL=2`, `MAX=3`, `MIN=4`, `NEG=5`, `ABS=6`, `COPY=7`, `CAST=8`. `VecFlag`: `SRC0_FP32=1<<0`, `SRC1_FP32=1<<1`, `OUT_FP32=1<<2`. Unary ops ignore `src1`. |
| 0x3 | A | `SFU` | `dim0=rows`, `dim1=cols`. `SfuOp`: `EXP2=0`, `RECIP=1`, `RSQRT=2`. `VecFlag`: `SRC0_FP32`, `OUT_FP32`. |
| 0x4 | A | `REDUCE` | `dim0=rows`, `dim1=cols`, gives `dim0` outputs, FP32 accumulation. `ReduceOp`: `SUM=0`, `MAX=1`. `VecFlag`: `SRC0_FP32`, `OUT_FP32`. |
| 0x5 | A | `WAIT` | `WaitFlag`: `WAIT_DMA=1`, `WAIT_COMP=2`, `WAIT_ALL=3`. `slot` = 4-bit DMA slot mask (0 means all four). |
| 0x6 | A | `LOOP` | Hardware loop: `dim0=count` (at least 1), `dst=target_pc` (at most the current pc). Up to 4 loops can be active at once. |
| 0x7 | A | `HALT` | Ends the program. |

## 4. Timing configs

`velta/sim.py` defines three `TileConfig`s. They set clock, DRAM bandwidth, SRAM size, and
how `TileSim` counts cycles.

| Config | Clock | DRAM bandwidth | SRAM | Vector lanes | Cost model | What it stands for |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `RTL_EXACT_CFG` | 250 MHz | 3.2 GB/s | 1 MB | 8 | Compute fitted to the RTL | The commercial RTL with a 128-bit AXI memory bus |
| `KINTEX7_480T_CFG` | 200 MHz | 12.8 GB/s | 1 MB | 32 | Idealized | A what-if for a Kintex-7 480T FPGA board. It has 32 vector lanes, the RTL has 8. It does not predict the RTL on that board. |
| `EDGE_LPDDR5X_CFG` | 1 GHz | 68 GB/s | 4 MB | 32 | Idealized | Hypothetical. A chip with LPDDR5X memory. No RTL or silicon implements it. |

All three move DMA data at the configured bandwidth, after a fixed startup cost per
transfer. The `numerics` field sets how values are computed (section 5): `"rtl"` for
`RTL_EXACT_CFG`, `"fast"` for the other two. It does not change cycle counts.

The cost model is set by the config's `timing` field:

- **`timing="rtl"` (`RTL_EXACT_CFG`).** Per-instruction formulas fitted to the RTL's
  GEMM and vector units. Cost depends on the op, format, and tile shape. For example, a
  1x576x576 MX8 GEMV gets about 17 MACs per cycle, and `EXP2` costs 56 cycles per 8 BF16
  values (see below). DMA uses the same bandwidth formula as the other configs. No fit
  error is published. You cannot check the fit with this repo alone.
- **`timing="ideal"` (the other two).** GEMM takes 8 + ceil(M·N·K / 128) cycles. Every
  `ALU`, `SFU`, and `REDUCE` takes 4 + ceil(rows·cols / 32) cycles, whatever the op.

Compare the three configs:

```python
from velta.isa import GemmFmt, SfuOp, gemm, halt, sfu
from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG, TileSim

cfgs = [("rtl", RTL_EXACT_CFG), ("kintex7", KINTEX7_480T_CFG), ("edge", EDGE_LPDDR5X_CFG)]
for name, cfg in cfgs:
    gemv_prog = [gemm(0, 400_000, 200_000, 1, 576, 576, fmt=GemmFmt.MX8), halt()]
    exp2_prog = [sfu(SfuOp.EXP2, 0, 4096, rows=1, cols=1024), halt()]
    gemv = TileSim(dram_mb=1, cfg=cfg).run(gemv_prog).total_cycles
    exp2 = TileSim(dram_mb=1, cfg=cfg).run(exp2_prog).total_cycles
    print(name, "1x576x576 MX8 GEMV:", gemv, "cycles; exp2 x1024:", exp2, "cycles")
```

```text
rtl 1x576x576 MX8 GEMV: 19584 cycles; exp2 x1024: 7168 cycles
kintex7 1x576x576 MX8 GEMV: 2600 cycles; exp2 x1024: 36 cycles
edge 1x576x576 MX8 GEMV: 2600 cycles; exp2 x1024: 36 cycles
```

## 5. Simulator semantics

`TileSim` tracks data and timing separately:

- **Data.** Each instruction updates SRAM and DRAM when it issues. A program missing a
  `WAIT` still gets correct data in the simulator, though real hardware would not.
- **Timing.** The simulator tracks cycles per engine. DMA and compute overlap, and bank
  conflicts add stalls.

`TileConfig.numerics` picks one of two arithmetic models:

- **`numerics="rtl"` (`RTL_EXACT_CFG`).** Bit-exact to the commercial RTL
  (`velta/numerics.py`). The same program and DRAM contents give the same bytes on every
  machine. Commercial co-simulation compares every output with the RTL at 0 ULP. You
  cannot run that check with this repo alone. `pytest tests/test_numerics.py` checks
  rules where the RTL differs from IEEE-754.
- **`numerics="fast"` (the idealized configs).** NumPy float32. `GEMM` is a matrix
  multiply on dequantized weights and `REDUCE SUM` uses `np.sum`. BLAS sets the summation
  order, so the last bits can differ across machines and from the RTL.

The RTL arithmetic is not IEEE-754:

- **FP32 add and multiply** (`ALU`, `REDUCE SUM`, the SFU steps, GEMM accumulation, and the
  multi-tile all-reduce) round to nearest even. A subnormal input reads as zero.
  - Adding a zero returns the other operand unchanged, and zero plus zero is +0.
    Otherwise an Inf or NaN operand gives Inf with the sign of the first one, so
    Inf - Inf is Inf. A sum below the normal range becomes +0.
  - Zero times anything, even Inf or NaN, is a signed zero. Otherwise an Inf or NaN
    operand gives a signed Inf. A product that rounds below the normal range becomes a
    signed zero.
- **GEMM** treats each block of 32 K values as one dot product. It shifts every product
  to the block's largest exponent, keeping 12 guard bits and rounding toward minus
  infinity. It drops products 29 or more exponent steps below the largest, sums the rest
  exactly, and rounds once to FP32 (+0 below the normal range). Then it adds the blocks
  into the FP32 result in K order. BF16 Inf and NaN inputs count as large finite numbers
  here. An MX block with scale byte 0 counts as zero. With `SRC1_FP32`, GEMM does one FP32
  multiply and add per K value, in order.
- **`ALU MAX` and `MIN`** compare sign and magnitude bits. -0 equals +0, a NaN sorts
  past Inf, and equal inputs return `src1`.
- **`REDUCE`** gives lane i the columns i, i + 8, i + 16, and so on (steps of 4 for FP32
  input). Each lane adds, or keeps the first largest value, in column order. A tree then
  combines lanes i and i + 4, then i and i + 2, then 0 and 1.
- **`RECIP` and `RSQRT`** start from a 64-entry seed table and take two Newton steps on
  the FP32 adder and multiplier. **`EXP2`** rounds x to an integer k, evaluates a degree-6
  polynomial in x - k the same way, and adds k to the exponent. Zero, Inf, NaN, negative,
  subnormal, and out-of-range inputs give fixed results (see `sfu` in `velta/numerics.py`).
- **BF16 outputs** round to nearest even and keep NaN a NaN. `COPY` and `CAST` from BF16
  to BF16 copy the bits.

## 6. Co-simulation bundle

`velta.export_cosim_bundle(...)` writes `program.vbin`, `dram_init.bin`,
`dram_golden.bin`, and `manifest.json` (with `"isa_version": "v0.2"`). Commercial RTL
co-simulation reads this bundle and, for `RTL_EXACT_CFG`, requires the RTL output bytes to
equal the golden ones. `velta.verify_cosim_bundle(...)` re-runs the bundle on a fresh
`TileSim` and checks that DRAM bytes and cycle count match the golden files. That checks
the simulator against itself, not against RTL.
