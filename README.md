# Velta

Velta is an open, compiler-first AI accelerator stack for deterministic, low-power edge, robotics, VLA, and local LLM inference. It pairs a minimal 8-opcode, 128-bit ISA and 10-op algebraic IR with a cycle-accurate simulator, zero-rewrite PyTorch frontend, custom kernel DSL, and multi-tile tensor-parallel mesh compiler.

```text
PyTorch / HuggingFace / @velta.kernel
                |
                v
     10-Op Algebraic SSA IR          linear, gemm, alu, sfu, reduce, gather, ...
                |
                v
        3-Pass Compiler              lowering -> 8-bank SRAM + Belady -> static 0-conflict proof
                |
                v
       8-Op Fixed 128-bit ISA        DMA, GEMM, ALU, SFU, REDUCE, WAIT, LOOP, HALT
                |
                v
    TileSim / RTL / FPGA / Mesh      bit-exact sim, AXI4 Verilator, MMIO FPGA, 2x/4x Ring NoC
```

## Why Velta

- **Native Hardware Microscaling (`G=32`):** First-class `MX4` (`4.25` bits/elem), `MX8` (`8.25` bits/elem), and `BF16` with `FP32` accumulation maximize effective memory bandwidth on commodity `LPDDR5X` and `DDR4`.
- **8 Orthogonal Primitives, Zero Model Bloat:** A fixed 128-bit ISA and 10-op algebraic IR compose `RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `SwiGLU`, `SDPA`, `Conv2d`, and stateful recurrences cleanly — running dense LLMs, hybrid SSMs (`Qwen3.5` GatedDeltaNet), ViTs, DiTs, and VLAs day one.
- **Deterministic Banked SRAM & Double-Buffered DMA:** `8` independent on-chip SRAM banks, `4` async DMA slots, Belady MIN DRAM spilling, and compile-time static `0`-bank-conflict proofs deliver predictable latency without cache thrashing.

## Quickstart

```bash
pip install -e .             # Pure-NumPy core (no PyTorch required)
pip install -e '.[torch]'    # Optional PyTorch frontend
python3 test.py              # 31 end-to-end tests (pure-NumPy + optional PyTorch)
```

### Run a Model

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 16 --fmt mx8
velta run Qwen/Qwen3.5-0.8B --prompt "The capital of France is" --max-tokens 5 --fmt mx8
```

### Compile PyTorch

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

### Write a Custom Kernel

```python
import numpy as np
import velta

@velta.kernel
def linear_mx4(k, m: int, n: int, d: int):
    x_d, w_d = k.arg("x", (m, d), "bf16"), k.arg("w", (n, d), "bf16", fmt="mx4")
    y_d = k.arg("y", (m, n), "bf16", is_output=True)
    x_s, w_s, y_s = k.sram((m, d), bank=0, dtype="bf16"), k.sram(w_d.nbytes, bank=4), k.sram((m, n), bank=1, dtype="bf16")
    k.load(x_s, x_d, slot=0)
    k.load(w_s, w_d, slot=1)
    k.wait_dma()
    k.gemm(y_s, x_s, w_s, m, n, d, fmt="mx4")
    k.wait_comp()
    k.store(y_s, y_d, slot=0)
    k.wait_dma()

ck = linear_mx4(4, 64, 64)
w_q = velta.quantize(np.ones((64, 64), np.float32) * 0.1, "mx4")
out, res = ck.run(velta.SimBackend(dram_mb=16, cfg=ck.cfg), x=np.ones((4, 64), np.float32), w=w_q)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and out["y"].shape == (4, 64)
```

### Scale Across Tiles

```python
import numpy as np
import velta

g = velta.IRGraph("tp_swiglu")
x = g.input("x", (1, 128), "bf16")
wg, wu, wd = (g.weight(n, np.ones(s, np.float32) * 0.1, "mx4") for n, s in [("wg", (256, 128)), ("wu", (256, 128)), ("wd", (128, 256))])
g.mark_output(g.swiglu(x, wg, wu, wd, fmt="mx4"))
cm = velta.compile_mesh(g, n_tiles=4, shard={"wg": "col", "wu": "col", "wd": "row"})
outs, res = cm.execute(velta.SimMeshBackend(n_tiles=4, dram_mb=32), {"x": np.ones((1, 128), np.float32)})
assert cm.bank_proof_verified and cm.num_allreduces == 1 and res.bank_conflicts == 0
```

### CLI Verification

```bash
velta --version
velta verify --target mlp           # Pure-NumPy SwiGLU MLP
velta verify --target smollm        # Real SmolLM-135M Layer 0 (local HF cache)
velta verify --target cnn           # PyTorch depthwise/pointwise Conv2d + GroupNorm
velta verify --target transformer   # PyTorch RMSNorm + Causal SDPA + SwiGLU
velta verify --target deltanet      # PyTorch stateful GatedDeltaNet recurrence
```

## Verified Benchmarks (`[sim]`)

> Provenance: `[sim]` cycle-accurate `TileSim`. Every compiled program passes static `bank_proof=True` and executes with `0` runtime bank conflicts.

### Single-Block Workloads (`RTL_EXACT_CFG`: `250 MHz`, `3.2 GB/s`, `128` MAC/cyc, `1 MB` 8-bank SRAM)

| Target | Workload | Format | Accuracy vs FP32 | Insts | Cycles | Utilization | Bank Conflicts |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `mlp` | SwiGLU MLP (`2x128 -> 256 -> 128`) | `MX8` | `cos=0.999909` | `40` | `32,334` | `74.5%` comp, `25.4%` DMA | `0` |
| `cnn` | DW-Conv2d + GroupNorm + ReLU + PW-Conv2d | `MX8` | `cos=0.999990` | `2,617` | `40,401` | `97.8%` comp, `2.1%` DMA | `0` |
| `transformer` | RMSNorm + Causal SDPA + SwiGLU block | `MX8` | `cos=0.999991` | `136` | `31,902` | `87.8%` comp, `12.0%` DMA | `0` |
| `deltanet` | Stateful GatedDeltaNet step (`FP32` state) | `MX8` | `cos=0.999974` | `222` | `6,103` | `85.6%` comp, `14.1%` DMA | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX8` | `cos=0.999960` | `133` | `287,164` | `74.9%` DMA, `71.7%` comp, `133,627` ovl (`46.5%`) | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX4` | `cos=0.991615` | `93` | `177,518` | `62.5%` DMA, `72.1%` comp, `61,455` ovl (`34.6%`), `1.62x` faster | `0` |

### Full-Model Autoregressive Decode (`EDGE_LPDDR5X_CFG`: `1.0 GHz`, `68.0 GB/s`, `4 MB` 8-bank SRAM)

| Model | Layers | Format | Accuracy vs FP32 | Cycles / Token | Throughput & Bandwidth | Bank Conflicts |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: |
| `SmolLM-135M` | `30L` | `MX8` | `cos=0.998693`, top-1 match | `2,819,939` | `354.62 tok/s`, `50.39 GB/s` | `0` |
| `Qwen3.5-0.8B` | `24L` | `MX8` | `5/5` top-1 (`0.999459..0.999924`) | `16,406,496` | `60.95 tok/s`, `58.16 GB/s` | `0` |

## Project Structure

The entire stack is ~5.2K LOC of pure-NumPy Python plus ~900 LOC of zero-dependency C++17 (`libvelta`).

| Path | Role |
| :--- | :--- |
| `velta/isa.py` | 8-opcode, fixed 128-bit ISA (`DMA`, `GEMM`, `ALU`, `SFU`, `REDUCE`, `WAIT`, `LOOP`, `HALT`) |
| `velta/quant.py` | Native `G=32` `MX4` (`4.25b`), `MX8` (`8.25b`), and `BF16` packing & dequantization |
| `velta/ir.py` | 10-op algebraic SSA IR + composable helpers (`rmsnorm`, `softmax`, `rope`, `swiglu`, `sdpa`, `conv2d`) |
| `velta/compiler.py` | 3-pass compiler: algebraic lowering, 8-bank SRAM + Belady spilling, K/N streaming, zero-recompile KV stepping, static `0`-conflict proof |
| `velta/sim.py` | Cycle-accurate `TileSim` (`KINTEX7_480T_CFG`, `EDGE_LPDDR5X_CFG`, `RTL_EXACT_CFG`) + co-sim bundles |
| `velta/torch_frontend.py` | Zero-rewrite PyTorch `torch.export` & `torch.compile` frontend (`velta.compile`, `velta.torch_backend`) |
| `velta/kernel.py` | `@velta.kernel` eDSL with compile-time bounds, alignment, and static `0`-bank-conflict verification |
| `velta/runner.py` | Autoregressive LLM runner (`load_model`, `VeltaModel`) for `SmolLM` & `Qwen3.5` hybrid GatedDeltaNet + GQA |
| `velta/mesh.py` | Declarative `2x`/`4x` tensor-parallel `compile_mesh`, `SimMeshBackend`, and `VerilatorMeshBackend` |
| `velta/runtime.py` | Unified `VeltaBackend` (`SimBackend`, `VerilatorAXIBackend`, `FPGAMmioBackend`) & `ExecResult` telemetry |
| `velta/native.py` | `ctypes` bridge (`NativeBackend`) and on-demand build for `libvelta.so` |
| `velta/weights.py` | Zero-dependency Safetensors, GGUF (`Q4_0`/`Q8_0`), and local HF cache loader |
| `velta/__main__.py` | `velta` CLI (`--version`, `verify --target ...`, `run <model>`) |
| `velta/__init__.py` | Public package exports |
| `velta/csrc/` | Zero-dependency C11/C++17 `libvelta` runtime (`velta.h`, `libvelta.cpp`, `Makefile`) |
| `test.py` + `tests/` | End-to-end regression suite (`31` tests; runs with or without PyTorch) |

## Documentation

- [ISA Specification](docs/isa.md)
- [Developer Guide](docs/guide.md)

## Licensing

Velta is dual-licensed:

- **Open Source (`AGPL-3.0`):** Free to use, study, modify, and contribute under the [GNU Affero General Public License v3.0](LICENSE) for open-source projects, research, and evaluation.
- **Commercial & Hardware IP License:** For proprietary products, commercial silicon/FPGA deployments, or licensing the Velta RTL IP, contact [hello@veltacompute.com](mailto:hello@veltacompute.com).
- **Contributing:** Contributions are accepted under the [Velta Contributor License Agreement](CLA.md).
