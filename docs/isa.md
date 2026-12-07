# Velta ISA & Memory Model Specification (v0.1-frozen)

Frozen `v0.1` architecture specification — verified bit-exact across LLM decode, prefill GEMM, paged KV gather, hybrid short-conv/SSM, and ViT vision blocks.

## 1. Tile Architecture

A single Velta v0.1 tile comprises three decoupled engines sharing a banked on-chip SRAM scratchpad (`2–8 MB` ASIC target; scaled to `1 MB` BRAM/URAM on FPGA):

1. **Async Double-Buffered DMA + Block Dequant** — Streams packed `G=32` 4-bit/8-bit blocks and shared scales between commodity DRAM and SRAM while overlapping compute across 4 DMA slots (`0..3`).
2. **Dual-Regime Composable MAC Engine (`MX4` / `MX8` / `BF16`, `FP32` acc)** — Executes skinny GEMV (`M=1–4`, channel-parallel decode) and tiled GEMM (`M>=16`, weight-reusing prefill/vision/DiT).
3. **SRAM Vector & State Engine (`BF16` / `FP32`)** — Runs `RMSNorm`, `RoPE`, `SiLU`/`GELU`, `Softmax`, short-conv / SSM state updates, depthwise conv, pooling, and bilinear resize entirely in SRAM (zero host CPU fallback).

## 2. Number Formats & Contiguous DRAM/SRAM Block Layout

- **Block Size:** `G=32` elements along the reduction dimension (`K`), packed contiguously as `[scale | packed_data]` so every weight tile fetches in a single DMA burst:
  - `MX4` (`17 B / 32 elems`, `4.25 bpw`): `1B E8M0` scale (bias `127`, MSE-optimal offline exponent) + `16B` OCP `FP4 E2M1` nibbles (low=even, high=odd; `-0.0` canonicalized to `0`).
  - `INT4` (`18 B / 32 elems`, `4.50 bpw`): `2B FP16` scale + `16B` signed two's-complement `[-7, +7]` nibbles (even=low, odd=high). Matches GGUF `Q4_0`'s **18-byte block footprint**, while GGUF `Q4_0` stores split halves (`[0..15]` low, `[16..31]` high) with offset-8 unsigned encoding (`GGUFStore` in `velta/weights.py` unpacks and re-quantizes on load).
  - `MX8` (`33 B / 32 elems`, `8.25 bpw`): `1B E8M0` scale + `32B` signed `INT8 [-127, +127]` (default for `lm_head`, tiny SSM gates `min(shape)<=64`, vision/VAE/control).
  - `INT8` (`34 B / 32 elems`, `8.50 bpw`): `2B FP16` scale + `32B` signed `INT8 [-127, +127]` (**byte-compatible with GGUF `Q8_0`**).
  - `BF16` (`2 B / elem`, `16.0 bpw`): IEEE round-to-nearest-even `BF16` little-endian `uint16`.
- **Accumulation & Vector:** `FP32` dot-product accumulation; `BF16` / `FP32` vector & state ops.
- **v0.1 Tile Working Geometry:** `K_tile=256`, `N_tile=128`, `M_prefill=32` (`178 KB` peak double-buffered working set — fits cleanly in `1 MB` FPGA BRAM/URAM and `2–8 MB` ASIC SRAM).

### Hardware Profiles (`velta/sim.py`)

| Profile | Clock | Peak DRAM BW | MAC / VEC Engine | On-Chip SRAM | Target Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `EDGE_LPDDR5X_CFG` | `1.0 GHz` | `136.5 GB/s` | `1024 MAC/cyc`, `128`-lane VEC | `4 MB` (`8` banks) | Edge ASIC target (`LPDDR5X`) |
| `FPGA_DDR4_CFG` | `0.25 GHz` | `25.6 GB/s` | `256 MAC/cyc`, `64`-lane VEC | `1 MB` (`8` banks) | FPGA DDR4 target |
| `RTL_EXACT_CFG` | `0.25 GHz` | `3.375 GB/s` rd / `1.825 GB/s` wr | `32 MAC/cyc`, `8`-lane SIMD VEC | `1 MB` (`8` banks) | Calibrated `128`-bit `2`-outstanding AXI4-MM RTL |

## 3. Minimal Instruction Set (16 Opcodes, Fixed 128-Bit Word)

Every instruction is a fixed **16-byte (128-bit) little-endian word** for single-cycle RTL decode:

- **Format A (Compute / Vector / State / Control — opcodes `0x4..0xF`):**
  `[0] op[3:0] | flags[7:4]`, `[1] subop(8b)`, `[2..4] dst(24b)`, `[5..7] src0(24b)`, `[8..10] src1(24b)`, `[11..12] dim0(16b)`, `[13..15] dim1[11:0] | dim2[23:12]` (little-endian)
- **Format B (Async DMA — opcodes `0x0..0x3`):**
  `[0] op[3:0] | flags[7:4]`, `[1] slot[3:0] | fmt[7:4]`, `[2..4] sram_addr(24b)`, `[5..9] dram_addr(40b)`, `[10..12] size(24b)`, `[13..15] stride(24b)` (little-endian)

| Opcode | Category | Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x0` | **DMA** | `DMA_LOAD` | Async 1D burst load from DRAM to SRAM |
| `0x1` | **DMA** | `DMA_LOAD_2D` | Async 2D/strided load (`im2col` for Conv2D/3D, patch extraction) |
| `0x2` | **DMA** | `DMA_GATHER` | Async indexed gather from DRAM to SRAM (KV-cache, MoE experts) |
| `0x3` | **DMA** | `DMA_STORE` | Async store from SRAM to DRAM |
| `0x4` | **Matrix** | `MATMUL_MX4` | Block-scaled 4-bit GEMV / GEMM (`MX4`, or `INT4` with `flags&1`; `FP32` acc; `flags&4` = `MM_ACCUMULATE`, `flags&8` = `MM_OUT_FP32`) |
| `0x5` | **Matrix** | `MATMUL_MX8` | Block-scaled 8-bit GEMV / GEMM (`MX8`, or `INT8` with `flags&1`; `FP32` acc; `flags&4` = `MM_ACCUMULATE`, `flags&8` = `MM_OUT_FP32`) |
| `0x6` | **Matrix** | `MATMUL_BF16` | Native `BF16` GEMV / GEMM (`FP32` acc; `flags&1` = FP32 `src1`, `flags&2` = transpose B `[K,N]` for attention V / state, `flags&4` = `MM_ACCUMULATE`, `flags&8` = `MM_OUT_FP32`) |
| `0x7` | **Vector** | `VEC_ELEMWISE` | Elementwise `BF16`/`FP32` ops (`ADD, SUB, MUL, SCALE, SILU, GELU, RELU, SIGMOID, EXP, COPY`; `flags[2:0]` = FP32 `dst`/`src1`/`src0`) |
| `0x8` | **Vector** | `VEC_REDUCE` | Row reductions (`RMSNORM, SOFTMAX, SUM, MAX, MEAN`) |
| `0x9` | **Vector** | `ROPE` | Rotary positional embedding update in SRAM |
| `0xA` | **State** | `CONV_STEP` | Causal short-conv / depthwise conv step with in-SRAM state |
| `0xB` | **State** | `SSM_STEP` | Recurrence / state-space update in SRAM (`LFM2` / hybrid SSMs) |
| `0xC` | **Vector** | `RESIZE_POOL` | `MAXPOOL`, `AVGPOOL`, `BILINEAR` in SRAM (vision / VLA / DiT) |
| `0xD` | **Control** | `WAIT` | Barrier (`WAIT_DMA`: `flags=1`, `WAIT_COMP`: `flags=2`, `WAIT_ALL`: `flags=3`) |
| `0xE` | **Control** | `LOOP` | Hardware zero-overhead static loop (`dim0=count`, `dst=target_pc`) |
| `0xF` | **Control** | `HALT` | Terminate tile program execution |

## 4. Memory Alignment & Execution Guarantees

- Fixed-width 128-bit binary instruction encoding & 16-opcode layout (`velta/isa.py`).
- Exact `G=32` `MX4` / `INT4` / `MX8` / `INT8` bit-packing & contiguous `[scale|data]` layout (`velta/quant.py`).
- Banked SRAM geometry, 64B alignment, bank-separated PING/PONG slots (`SRAMPlan` in `velta/schedule.py`), and static compile-time zero-bank-conflict verification (`verify_program_zero_bank_conflicts` in `velta/compiler.py`, `velta sanitize`).
- Cycle-accurate barrier semantics for `WAIT_DMA` / `WAIT_COMP` and async overlap (`TileSim` in `velta/sim.py`).

## 5. Golden Co-Sim Bundle Contract

`velta.sim.export_cosim_bundle(...)` emits a deterministic directory bundle consumed directly by an external RTL co-simulation harness:

- `program.vbin` — `N * 16` bytes little-endian 128-bit binary instruction stream.
- `dram_init.bin` — exact initial DRAM byte image `[0..dram_bytes)`.
- `dram_golden.bin` — exact post-`HALT` DRAM byte image `[0..dram_bytes)`.
- `manifest.json` — `isa_version` (`"v0.1-frozen"`), `tile_cfg`, output tensor byte slices, and `[sim]` reference stats.
