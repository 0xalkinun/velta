# Velta

Velta is a compiler-first, deterministic AI accelerator targeting commodity DRAM (`LPDDR5X` / `DDR4`) across LLMs, hybrid SSMs, vision, audio, and diffusion models. This repository (`Apache-2.0`) provides the frozen 16-opcode, 128-bit ISA, native `G=32` `MX4`/`INT4`/`MX8`/`INT8`/`BF16` quantization, a 27-op canonical SSA IR (+ 3 fused ops), a 3-pass compiler with Belady SRAM spilling and static `0`-bank-conflict proofs, a zero-rewrite PyTorch frontend, a composable `@velta.kernel` eDSL, and a pure-NumPy + zero-dependency C++17 `libvelta` runtime.

## 60-Second Quickstart

```bash
pip install -e .             # Pure-NumPy core (no PyTorch required)
pip install -e '.[torch]'    # Optional PyTorch / HuggingFace frontend
python3 test.py              # End-to-end test suite (pure NumPy + optional PyTorch)
```

### Zero-Rewrite PyTorch

```python
import torch
import torch.nn as nn
import velta

model = nn.Sequential(nn.Linear(64, 128, bias=False), nn.SiLU(), nn.Linear(128, 64, bias=False)).eval()
x = torch.randn(4, 64)
vm = velta.compile(model, x, linear_fmt="mx8")
y = vm(x)
assert vm.bank_proof.verified and vm.last_result.bank_conflicts == 0
assert torch.nn.functional.cosine_similarity(y.flatten(), model(x).flatten(), dim=0) > 0.999
```

### Custom Kernel DSL (`@velta.kernel`)

```python
import numpy as np
import velta

@velta.kernel
def fused_silu_mlp(k, m: int, n: int, d: int):
    x_d, w_d = k.arg("x", (m, d), "bf16"), k.arg("w", (n, d), "mx4")
    y_d = k.arg("y", (m, n), "bf16", output=True)
    x_s, w_s = k.sram((m, d), "bf16", bank=0), k.sram((n, d), "mx4", bank=4)
    y_s = k.sram((m, n), "bf16", bank=1)
    k.load(x_s, x_d, slot=0)
    k.load(w_s, w_d, slot=1)
    k.wait_dma()
    k.matmul(x_s, w_s, y_s)
    k.silu(y_s, y_s)
    k.wait_comp()
    k.store(y_d, y_s, slot=0)
    k.wait_dma()

ck = fused_silu_mlp.compile(4, 64, 64)
out, res = ck.run(
    velta.SimBackend(dram_mb=16),
    x=np.ones((4, 64), np.float32),
    w=np.ones((64, 64), np.float32) * 0.1,
)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and out["y"].shape == (4, 64)
```

### 1-Command Developer CLI

```bash
velta verify --target cnn
velta profile --target cnn
velta sanitize --target cnn
velta run --model HuggingFaceTB/SmolLM-135M --prompt "Hello" --tokens 8
```

> Note: `velta verify`/`profile`/`sanitize --target <preset>` and `velta run` require `pip install "velta[torch]"` (and `velta run` / `--target smollm` require a locally cached HuggingFace snapshot or local `.gguf` weights with tokenizer). `velta sanitize --target <program.vbin>` is pure-NumPy.

## Verified Numbers

> Provenance: `[sim]` cycle-accurate simulator (`TileSim`), `[verilator-axi4]` AXI4-MM RTL co-sim, `[verilator-axi4-ddr4]` AXI4-MM RTL + DDR4-2400 controller co-sim, `[rtx3090]` measured NVIDIA RTX 3090 GPU baseline.

| Workload | Format | Provenance | Result |
| :--- | :--- | :--- | :--- |
| `SmolLM-135M` 30L decode (`EDGE_LPDDR5X_CFG`) | `MX4` + `MX8` | `[sim]` | `92.7%` DRAM BW util, `0` bank conflicts, exact next token (`" Paris"`) |
| `SmolLM-135M` Layer 0 E2E (DDR4-2400) | `MX4` | `[verilator-axi4-ddr4]` | `3.30 GB/s` sustained, `0-ULP` hardware parity, `0` bank conflicts |
| `Qwen3.5-2B` GatedDeltaNet + GQA (`FP32` state) | `MX4` / `MX8` | `[verilator-axi4]` | `0-ULP` output & `FP32`-state parity; PyTorch DeltaNet `MX8` `cos=0.9994` vs `FP32`, `0` bank conflicts |
| `SigLIP` vision & `DiT` AdaLN-Zero blocks | `MX8` | `[verilator-axi4]` | `cos=0.99999` / `0.999995`, `0-ULP` parity, `0` bank conflicts |
| `Whisper-small` encoder block (`velta verify`) | `MX8` | `[sim]` | `cos=0.99993`, sanitizer `PASS`, `0` bank conflicts |
| `RTL_EXACT_CFG` cycle calibration (4 workloads) | `MX4` / `MX8` / `BF16` | `[sim]` | `0.04%–2.45%` cycle error vs AXI4-MM RTL |
| RTX 3090 GPU baseline (BF16 skinny GEMV) | `BF16` | `[rtx3090]` | `736.5 GB/s` (`78.7%` of `936 GB/s` peak) |

## Repository Map

- **ISA, Quantization & Weights:** `velta/isa.py` (frozen 16-op 128-bit ISA), `velta/quant.py` (`G=32` `MX4`/`INT4`/`MX8`/`INT8`/`BF16`), `velta/weights.py` (zero-dependency Safetensors + GGUF loaders and HF cache resolver).
- **IR, Compiler & Models:** `velta/ir.py` (27-op canonical SSA IR + 3 fused ops = 30 total), `velta/schedule.py` (banked `SRAMPlan`, double-buffered DMA & FlashAttention decode/prefill schedulers), `velta/compiler.py` (3-pass deterministic compiler: fusion + quantization, dynamic 8-bank SRAM + Belady MIN DRAM spilling, K/N streaming + tiled matmul/conv2d + `gather` + `custom_kernel` + static `0`-bank-conflict proof), `velta/models.py` (`CompiledTransformer` & `CompiledHybridModel` unified onto `IRGraph` + `compile_graph`, zero manual raw ISA), `velta/mesh.py` (multi-tile ring NoC sharding).
- **Frontends & DSL:** `velta/torch_frontend.py` (`velta.compile`, `velta.torch_backend` — dynamic embedding, tiled FlashAttention SDPA, grouped/depthwise `conv2d` + lazy NHWC, BatchNorm/GroupNorm/Gemma RMSNorm), `velta/kernel.py` (`@velta.kernel` eDSL composable inside `IRGraph`).
- **Runtime & C++17 `libvelta`:** `velta/sim.py` (`TileSim` + 3 hardware profiles), `velta/runtime.py` + `velta/native.py` + `velta/csrc/` (single C++17 `libvelta` runtime for Verilator AXI4 & Linux MMIO + `SimBackend`).
- **Profiler, Sanitizer & Verify CLI:** `velta/profiler.py` (roofline & Chrome-trace profiler), `velta/sanitizer.py` (`sanitize_compiled`, `sanitize_program`, `sanitize_static`), `velta/verify.py` (`verify_target`, `verify_kernel`), `velta/__main__.py` (`velta` CLI entrypoint).
- **Benchmarks & Tests:** `bench/` (`roofline.py`, `quant_sweep.py`, `vla_pipeline.py`), `test.py` + `tests/` (modular end-to-end test suite).

## Documentation

- [ISA & Memory Model Specification (`v0.1-frozen`)](docs/isa.md)
- [Developer Guide (PyTorch, `@velta.kernel`, `libvelta`, CLI)](docs/guide.md)
