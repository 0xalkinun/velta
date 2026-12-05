# Velta ISA & Memory Model Specification (v0.1 — Draft)

Status: **Draft** (locks to `v0.1-frozen` at the end of Phase 2).

## 1. Tile Architecture

A single Velta v0.1 tile comprises three decoupled engines sharing a banked on-chip SRAM scratchpad (`2–8 MB` ASIC target; scaled to BRAM/URAM on FPGA):

1. **Async Double-Buffered DMA + Block Dequant** — Streams packed `G=32` 4-bit/8-bit blocks and shared scales between commodity DRAM and SRAM while overlapping compute.
2. **Dual-Regime Composable MAC Engine (`MX4` / `MX8` / `BF16`, `FP32` acc)** — Executes skinny GEMV (`M=1–4`, channel-parallel decode) and tiled GEMM (`M>=16`, weight-reusing prefill/vision/DiT).
3. **SRAM Vector & State Engine (`BF16` / `FP32`)** — Runs `RMSNorm`, `RoPE`, `SiLU`/`GELU`, `Softmax`, short-conv / SSM state updates, depthwise conv, pooling, and bilinear resize entirely in SRAM (zero host CPU fallback).

## 2. Number Formats & v0.1 Tile Geometry (Locked — Phase 1)

- **Block Size:** `G=32` elements along the reduction dimension (`K`), packed contiguous in DRAM.
- **Matrix Formats:**
  - `MX4` (`4.25 bpw`): OCP `FP4 E2M1` nibbles (low=even, high=odd; `-0.0` canonicalized to `0`) + 1-byte `E8M0` scale (bias `127`, MSE-optimal offline exponent).
  - `INT4` (`4.50 bpw`): Signed two'''s-complement `[-7, +7]` nibbles + `FP16` scale (GGUF `Q4_0`-aligned).
  - `MX8` (`8.25 bpw`): Signed `INT8 [-127, +127]` + 1-byte `E8M0` scale (default for `lm_head`, tiny SSM gates `min(shape)<=64`, vision/VAE/control).
  - `INT8` (`8.50 bpw`): Signed `INT8 [-127, +127]` + `FP16` scale (GGUF `Q8_0`-aligned).
  - `BF16` (`16.0 bpw`): IEEE round-to-nearest-even `BF16`.
- **Accumulation & Vector:** `FP32` dot-product accumulation; `BF16` / `FP32` vector & state ops.
- **v0.1 Tile Working Geometry:** `K_tile=256`, `N_tile=128`, `M_prefill=32` (`178 KB` peak double-buffered working set — fits cleanly in `1 MB` FPGA BRAM/URAM and `2–8 MB` ASIC SRAM; FPGA baseline `>=256` MAC/cycle @ `250 MHz` keeps decode DRAM-bound).

## 3. Minimal Instruction Set (~16 Instructions)

| Category | Instruction | Role |
| :--- | :--- | :--- |
| **DMA** | `DMA_LOAD` | Async 1D burst load from DRAM to SRAM (with optional block dequant) |
| **DMA** | `DMA_LOAD_2D` | Async 2D/strided load (`im2col` for Conv2D/3D, patch extraction) |
| **DMA** | `DMA_GATHER` | Async indexed gather from DRAM to SRAM (KV-cache, MoE experts) |
| **DMA** | `DMA_STORE` | Async store from SRAM to DRAM |
| **Matrix** | `MATMUL_MX4` | Block-scaled 4-bit GEMV / GEMM (`G=32`, `FP32` acc) |
| **Matrix** | `MATMUL_MX8` | Block-scaled 8-bit GEMV / GEMM (`G=32`, `FP32` acc) |
| **Matrix** | `MATMUL_BF16` | Native `BF16` GEMV / GEMM (`FP32` acc) |
| **Vector / State** | `VEC_ELEMWISE` | Elementwise `BF16`/`FP32` ops (`SiLU`, `GELU`, add, mul, scale) |
| **Vector / State** | `VEC_REDUCE` | Row/group reductions (`RMSNorm`, `Softmax`, max/sum) |
| **Vector / State** | `ROPE` | Rotary positional embedding update in SRAM |
| **Vector / State** | `CONV_STEP` | Short-conv / depthwise conv step with in-SRAM state |
| **Vector / State** | `SSM_STEP` | Recurrence / state-space update in SRAM (`LFM2` / hybrid SSMs) |
| **Vector / State** | `RESIZE_POOL` | Pooling and bilinear resize in SRAM (vision / VLA / DiT) |
| **Control** | `WAIT_DMA` | Deterministic barrier waiting for pending DMA slot(s) |
| **Control** | `WAIT_COMP` | Deterministic barrier waiting for pending MAC/Vector completion |
| **Control** | `LOOP` | Hardware zero-overhead static loop over tiled blocks |
| **Control** | `HALT` | Terminate tile program execution |

*(Note: 17 mnemonics listed above; Phase 2 will finalize exact opcode encoding and decide whether `CONV_STEP`/`SSM_STEP` or `WAIT_*` share sub-opcodes to hold strictly to a compact ~16-opcode encoding.)*

## 4. Phase 2 Lock Items

- [ ] Fixed-width binary instruction encoding & sub-opcode layout
- [x] Exact `G=32` `MX4` / `MX8` bit-packing and scale format (locked in `velta/quant.py`)
- [ ] SRAM bank geometry, alignment, and double-buffer slot addressing
- [ ] Formal synchronization rules for `WAIT_DMA` / `WAIT_COMP`
- [ ] Golden co-sim trace format consumed by `velta-rtl`
