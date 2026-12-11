# Rules for agents working in this repo

Velta is the open compiler, simulator, and runtime. The RTL, FPGA, and Verilator models
are commercial and live elsewhere.

1. Run `pytest` before every commit. It must pass. Tests whose optional pieces (torch,
   cached HF weights, a C++ compiler) are missing are skipped and listed at the end of
   the output; say which ones were skipped.
2. Every performance or accuracy number in the docs names its tool, config, and clock,
   and comes with a command that reproduces it. If you cannot reproduce a number, delete it.
3. State known limitations plainly. Do not describe the simulator as bit-exact or
   hardware-measured, and label `EDGE_LPDDR5X_CFG` as hypothetical.
4. Write simply. Short sentences, no marketing words, no em dashes.
5. No code golf: one idea per line, new lines under 100 characters.
6. Prefer deleting code to adding it. Keep the core to Python and NumPy; PyTorch stays
   optional.
7. Keep the ISA small. Add an instruction only if a real model shows it helps.
8. Never commit RTL, FPGA, or EDA files, bitstreams, binaries, or model weights.
9. Commit subjects: conventional (`fix:`, `docs:`, `feat:`), at most 72 characters,
   no ticket IDs or metrics.
