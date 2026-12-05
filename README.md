# Velta

Open software stack (`Apache-2.0`) for **Velta**, a compiler-first on-device AI accelerator targeting commodity DRAM (`LPDDR5X` / `GDDR6` / `DDR4`) across LLMs, hybrid SSMs (`Liquid LFM2`), sparse MoEs, vision/CNNs, `DiT`/world models, and deterministic robotics/automotive (`FSD`/`VLA`).

## Principles

- **Minimal ISA & Compiler:** ~16 orthogonal instructions and a `<3,000`-line Python compiler sustaining **>80% commodity DRAM bandwidth**.
- **Production Block Formats:** Native `G=32` block-scaled `MX4`/`INT4`, `MX8`/`INT8`, and `BF16` with `FP32` accumulation — zero retraining required.
- **Deterministic Execution:** Explicit async DMA, explicit SRAM tiling, and static scheduling for zero-jitter `p99` latency.
- **Real Models from Day 1:** Every milestone verifies real HuggingFace/GGUF weights bit-exact end-to-end.

## Target Layout

```text
velta/
├── docs/isa.md        # Frozen v0.1 16-opcode ISA & memory-model spec
├── velta/
│   ├── isa.py         # 16-opcode 128-bit binary instruction encoder/decoder
│   ├── quant.py       # G=32 MX4/INT4/MX8/BF16 block quantizer & golden math
│   ├── ir.py          # Minimal tensor graph IR (safetensors / GGUF loaders)
│   ├── compile.py     # Tiling, SRAM allocation, double-buffered DMA scheduler
│   └── sim.py         # Bit-exact functional + cycle-accurate sim & co-sim exporter
├── bench/             # Analytical roofline, RTX 3090 baseline & real-weight quant sweep
└── test.py            # Fast end-to-end regression suite
```

## Running Tests

```bash
python3 test.py
```
