# Velta

Open software stack (`Apache-2.0`) for **Velta**, a compiler-first on-device AI accelerator targeting commodity DRAM (`LPDDR5X` / `GDDR6` / `DDR4`) across LLMs, hybrid SSMs (`Liquid LFM2`), sparse MoEs, vision/CNNs, `DiT`/world models, and deterministic robotics/automotive (`FSD`/`VLA`).

## Principles

- **Minimal ISA & Compiler:** 16 frozen orthogonal opcodes (128-bit fixed word) and a tiny Python compiler (`<3,000` LOC) sustaining **>94% commodity DRAM bandwidth** (`[sim]`).
- **Production Block Formats:** Native `G=32` block-scaled `MX4`/`INT4`, `MX8`/`INT8`, and `BF16` with `FP32` accumulation — zero retraining required.
- **Deterministic Execution:** Explicit async DMA, bank-separated SRAM tiling, and static double-buffered scheduling for zero-jitter `p99` latency.
- **Real Models from Day 1:** Every milestone verifies real HuggingFace `safetensors` / `GGUF` weights bit-exact end-to-end.

## Layout

```text
velta/
├── docs/isa.md        # Frozen v0.1 16-opcode ISA & memory-model spec
├── velta/
│   ├── isa.py         # 16-opcode 128-bit binary instruction encoder/decoder
│   ├── quant.py       # G=32 MX4/INT4/MX8/INT8/BF16 block quantizer & golden math
│   ├── ir.py          # Minimal tensor graph IR (zero-dep safetensors / GGUF loaders)
│   ├── compile.py     # Dual-regime tiler, static SRAM layout, double-buffered DMA scheduler
│   ├── sim.py         # Bit-exact functional + cycle-accurate sim & co-sim exporter
│   ├── runtime.py     # Unified host runtime (SimBackend / VerilatorAXIBackend / FPGAMmioBackend)
│   └── __main__.py    # CLI (`python3 -m velta run ...`)
├── bench/             # Analytical roofline, RTX 3090 baseline & real-weight quant sweep
└── test.py            # Fast end-to-end regression suite
```

## Quickstart

```bash
# Run full regression suite
python3 test.py

# Run real HuggingFace or GGUF model on simulator or live AXI4 Verilator RTL
python3 -m velta run --model HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --tokens 8 --backend sim
python3 -m velta run --model HuggingFaceTB/SmolLM-135M --prompt "The" --tokens 1 --layers 1 --backend verilator-axi4
```
