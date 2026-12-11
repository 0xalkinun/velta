# Rules for agents working in this repo

Velta is the open compiler, simulator, and runtime. The RTL, FPGA, and Verilator models
are commercial and live elsewhere.

1. Run `pytest` and `ruff check .` before every commit. Both must pass. Pytest skips
   tests missing optional pieces (torch, cached HF weights, a C++ compiler) and lists
   them at the end. Report which tests were skipped.
2. Every performance or accuracy number in the docs must name its tool, config, and
   clock, and include a command to reproduce it. Delete any number you cannot reproduce.
3. State known limitations plainly. Never call the simulator hardware-measured. Call it
   bit-exact only for `numerics="rtl"` and only against the commercial RTL.
4. Write in plain English. Short sentences, no marketing words, no em dashes.
5. No code golf: one idea per line, lines under 120 characters.
6. Prefer deleting code to adding it. Keep the core to Python and NumPy. PyTorch stays
   optional. CI caps the line count of `velta/` (`ci.yml`). Lower the cap after deletions.
   Raise it only with a reason in the commit message.
7. Keep the ISA small. Add an instruction only if a real model shows it helps.
8. Never commit RTL, FPGA, or EDA files, bitstreams, binaries, or model weights.
9. Commit subjects: conventional (`fix:`, `docs:`, `feat:`), at most 72 characters,
   no ticket IDs or metrics.
