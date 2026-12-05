# Velta Software Repo Rules

1. **Small & Dependency-Light:** Keep every file minimal, readable, and dependency-light (Python stdlib + NumPy/PyTorch for reference). Keep the compiler `<3,000` LOC.
2. **ISA Restraint:** Never add an ISA instruction or compiler pass unless a real target model proves it improves DRAM bandwidth or latency.
3. **Real Weights Only:** Validate changes on real HuggingFace/GGUF models — never toy `16x16` GEMMs alone.
4. **Always Green:** `python3 test.py` must pass on every commit.
5. **Metric Provenance:** Strictly separate `[analytical]`, `[rtx3090]`, `[sim]`, `[verilator]`, `[fpga]`, and `[eda]` numbers — never mix them.
6. **Public Repo Hygiene:** This repository is public (`Apache-2.0`). Never commit proprietary RTL, synthesis scripts, or physical design files from `velta-rtl/`.
