# Velta Software Repo Rules

1. **Minimal & Dependency-Light:** Keep code minimal, readable, and tidy (Python stdlib + NumPy; PyTorch/transformers optional for reference checks). Zero stray caches or temp files.
2. **ISA Restraint:** The 8-opcode, fixed 128-bit ISA (`docs/isa.md`, `ISA_VERSION = "v0.2"`) is minimal by design. Never add an instruction or pass unless a real target model proves it improves DRAM bandwidth or latency.
3. **Real Weights Only:** Validate changes on real HuggingFace/GGUF models (`SmolLM-135M`, `Qwen3.5-2B/4B`) — never toy GEMMs alone.
4. **Always Green:** `python3 test.py` must pass on every commit.
5. **Single Source of Truth:** Plans, milestones, and issues live in Linear (`Velta Compute` / `VEL` / `P-VEL-1`). Do not add roadmap or plan `.md` files to this repo.
6. **Strict Metric Provenance:** Never mix `[analytical]`, `[published-ref]`, `[rtx3090]`, `[sim]`, `[verilator]`, `[verilator-axi4]`, `[verilator-axi4-ddr4]`, `[verilator-axi4-lpddr5x]`, `[eda]`, or `[fpga]` numbers.
7. **Public Repo Hygiene (`AGPL-3.0` / Commercial):** Never commit proprietary RTL, FPGA scripts, or EDA files into this public repository.
