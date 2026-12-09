# Velta ISA & Memory Model Specification

8-opcode, fixed 128-bit ISA and banked SRAM memory model specification.

## 1. Tile Architecture

A single Velta tile contains three engines sharing a banked on-chip SRAM scratchpad (`1 MB` FPGA / `4 MB` ASIC, `8` independent contiguous banks):

1. **Async DMA Engine (4 slots `0..3`)** — Moves 1D, 2D strided, and indexed-gather tensors between 40-bit DRAM and 24-bit SRAM while overlapping compute.
2. **Matrix Engine (`GEMM`)** — `MX4`, `MX8`, and `BF16` GEMV/GEMM with FP32 accumulation (`128` MACs/cycle).
3. **Vector & Reduction Engine (`ALU`, `SFU`, `REDUCE`)** — Pure primitive arithmetic (`BF16`/`FP32`), transcendental SFU (`EXP2`, `RECIP`, `RSQRT`), and FP32 row reductions (`SUM`, `MAX`). Higher-level neural-net ops (`RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `SwiGLU`) compose directly from these primitives in 5–10 instructions.

## 2. Number Formats (`G=32`, Contiguous `[scale | data]`)

| Format | Block Footprint (`G=32`) | Bits/Elem | Layout |
| :--- | :--- | :--- | :--- |
| `mx4` | `17 B` (`1B E8M0 + 16B FP4`) | `4.25` | `1B` unsigned `E8M0` scale (bias `127`) + `16B` OCP `FP4 E2M1` nibbles (low=even, high=odd) |
| `mx8` | `33 B` (`1B E8M0 + 32B INT8`) | `8.25` | `1B` unsigned `E8M0` scale (bias `127`) + `32B` signed `INT8 [-127, 127]` |
| `bf16` | `64 B` (`2 B/elem`) | `16.0` | Little-endian `uint16` IEEE round-to-nearest-even `BF16` |

## 3. Fixed 128-Bit Instruction Encoding (Little-Endian)

Every instruction is `16` bytes with a unified `[15:0]` header:
- `[3:0]` `op` (`4b`), `[7:4]` `flags` (`4b`), `[11:8]` `subop` (`4b`), `[15:12]` `slot` (`4b`: DMA slot `0..3` or `WAIT` 4-bit slot mask).

Payload `[127:16]`:
- **Format A (Compute / Control — `0x1..0x7`):**
  `[39:16] dst (24b)`, `[63:40] src0 (24b)`, `[87:64] src1 (24b)`, `[103:88] dim0 (16b)`, `[115:104] dim1 (12b)`, `[127:116] dim2 (12b)`.
- **Format B (Async DMA — `0x0`):**
  `[39:16] sram_addr (24b)`, `[79:40] dram_addr (40b)`, `[103:80] size (24b)`, `[127:104] stride (24b)`.

| Opcode | Format | Instruction | `subop` / `flags` / Semantics |
| :--- | :--- | :--- | :--- |
| `0x0` | B | `DMA` | `DmaOp`: `LOAD_1D=0`, `STORE_1D=1`, `LOAD_2D=2`, `STORE_2D=3`, `GATHER=4`. For 2D: `size=(rows<<12)\|row_bytes`, `stride=dram_row_stride`. For `GATHER`: `size=(n_idx<<12)\|row_bytes`, `stride=idx_sram_addr` (`u32` indices in SRAM). |
| `0x1` | A | `GEMM` | `dim0=M`, `dim1=N`, `dim2=K`. `GemmFmt`: `MX4=0`, `MX8=1`, `BF16=2`. `GemmFlag`: `ACCUMULATE=1<<0` (FP32 `dst` acc, requires `OUT_FP32`), `OUT_FP32=1<<1`, `TRANSPOSE_B=1<<2` (`BF16` `B[K,N]`), `SRC1_FP32=1<<3` (`BF16` `B` in FP32). |
| `0x2` | A | `ALU` | `dim0=rows`, `dim1=cols`, `dim2=Bcast` (`ELEM=0`, `SCALAR=1`, `ROW=2`, `COL=3`). `AluOp`: `ADD=0`, `SUB=1`, `MUL=2`, `MAX=3`, `MIN=4`, `NEG=5`, `ABS=6`, `COPY=7`, `CAST=8`. `VecFlag`: `SRC0_FP32=1<<0`, `SRC1_FP32=1<<1`, `OUT_FP32=1<<2`. Unary ops ignore `src1`. |
| `0x3` | A | `SFU` | `dim0=rows`, `dim1=cols`. `SfuOp`: `EXP2=0`, `RECIP=1`, `RSQRT=2`. `VecFlag`: `SRC0_FP32=1<<0`, `OUT_FP32=1<<2`. |
| `0x4` | A | `REDUCE` | `dim0=rows`, `dim1=cols` -> `dim0` outputs (FP32 acc). `ReduceOp`: `SUM=0`, `MAX=1`. `VecFlag`: `SRC0_FP32=1<<0`, `OUT_FP32=1<<2`. |
| `0x5` | A | `WAIT` | `WaitFlag`: `WAIT_DMA=1`, `WAIT_COMP=2`, `WAIT_ALL=3`. `slot` = 4-bit DMA slot mask (`0` = all 4 slots). |
| `0x6` | A | `LOOP` | Zero-overhead hardware static loop: `dim0=count` (`>=1`), `dst=target_pc` (`<= pc`, `24b`), max `4` nested active loops. |
| `0x7` | A | `HALT` | Terminate tile program execution. |

## 4. Hardware Profiles (`velta/sim.py`)

| Profile | Clock | Peak DRAM BW | MAC / VEC | SRAM | Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `KINTEX7_480T_CFG` | `200 MHz` | `12.8 GB/s` | `128 MAC/cyc`, `32`-lane VEC | `1 MB` (`8` banks) | Kintex-7 480T FPGA |
| `EDGE_LPDDR5X_CFG` | `1.0 GHz` | `68.0 GB/s` | `128 MAC/cyc`, `32`-lane VEC | `4 MB` (`8` banks) | Edge ASIC (`LPDDR5X`) |
| `RTL_EXACT_CFG` | `250 MHz` | `3.2 GB/s` | `128 MAC/cyc`, `8`-lane VEC | `1 MB` (`8` banks) | `128`-bit AXI4 RTL @ `250 MHz` |

## 5. Golden Co-Sim Bundle Contract

`velta.sim.export_cosim_bundle(...)` emits `program.vbin`, `dram_init.bin`, `dram_golden.bin`, and `manifest.json` with wire-format schema `"isa_version": "v0.2"` (`ISA_VERSION = "v0.2"` in `velta/isa.py`).
