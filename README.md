# Velta (`v0.2`)

Velta is an open, compiler-first AI accelerator stack (`Apache-2.0`) targeting sub-15W, low-cost, deterministic edge/robotics/VLA and local LLM inference — and a minimal, verifiable NPU architecture.

## Why Velta `v0.2`

1. **Native `G=32` `MX4` / `MX8` in Hardware:** First-class microscaling `MX4` (`4.25` bits/elem, `E8M0` + `FP4 E2M1`), `MX8` (`8.25` bits/elem, `E8M0` + signed `INT8`), and `BF16` with `FP32` accumulation unlock high effective bandwidth on commodity `LPDDR5X` / `DDR4`.
2. **8 Orthogonal Primitives + ~4.4K-LOC Python Stack:** A fixed 128-bit, 8-opcode ISA (`DMA`, `GEMM`, `ALU`, `SFU`, `REDUCE`, `WAIT`, `LOOP`, `HALT`) and 10-op algebraic SSA IR compose `RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `SwiGLU`, `SDPA`, `Conv2d`, and stateful recurrences cleanly — supporting day-1 LLMs, hybrid SSMs (e.g., `Qwen3.5` GatedDeltaNet), ViTs, DiTs, and VLAs without per-model ISA bloat.
3. **Deterministic Banked SRAM + Double-Buffered DMA:** `8` independent on-chip SRAM banks, `4` async DMA slots, Belady MIN DRAM spilling, and compile-time static `0`-bank-conflict proofs deliver predictable latency without hardware cache thrashing.

## 60-Second Quickstart

```bash
pip install -e .             # Pure-NumPy core (no PyTorch required)
pip install -e '.[torch]'    # Optional PyTorch frontend
python3 test.py              # 21 end-to-end tests (pure-NumPy + optional PyTorch)
```

### Zero-Rewrite PyTorch (`velta.compile`)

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
def gemm_relu_mx4(k, m: int, n: int, d: int):
    x_d = k.arg("x", (m, d), "bf16")
    w_d = k.arg("w", (n, d), "bf16", fmt="mx4")
    zero_d = k.arg("zero", (1,), "bf16")
    y_d = k.arg("y", (m, n), "bf16", is_output=True)
    x_s = k.sram((m, d), bank=0, dtype="bf16")
    w_s = k.sram(w_d.nbytes, bank=4)
    zero_s = k.sram((1,), bank=2, dtype="bf16")
    y_s = k.sram((m, n), bank=1, dtype="bf16")
    k.load(x_s, x_d, slot=0)
    k.load(w_s, w_d, slot=1)
    k.load(zero_s, zero_d, slot=2)
    k.wait_dma()
    k.gemm(y_s, x_s, w_s, m, n, d, fmt="mx4")
    k.max(y_s, y_s, zero_s, rows=m, cols=n, bcast="scalar")
    k.wait_comp()
    k.store(y_s, y_d, slot=0)
    k.wait_dma()

ck = gemm_relu_mx4(4, 64, 64)
out, res = ck.run(
    velta.SimBackend(dram_mb=16, cfg=ck.cfg),
    x=np.ones((4, 64), np.float32),
    w=velta.quantize(np.ones((64, 64), np.float32) * 0.1, "mx4"),
    zero=np.zeros((1,), np.float32),
)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and out["y"].shape == (4, 64)
```

### 1-Command CLI (`velta verify`)

```bash
velta --version
velta verify --target mlp           # Pure-NumPy (no PyTorch required)
velta verify --target smollm        # Pure-NumPy + locally cached SmolLM-135M weights
velta verify --target cnn           # Optional velta[torch]
velta verify --target transformer   # Optional velta[torch]
velta verify --target deltanet      # Optional velta[torch]
```

## Verified `v0.2` Simulator Results (`[sim]`)

> Provenance: `[sim]` cycle-accurate `TileSim` (`RTL_EXACT_CFG`: `250 MHz`, `4.0 GB/s`, `128 MAC/cyc`, `32`-lane VEC, `1 MB` 8-bank SRAM). Every compiled program below passes static `bank_proof=True` and executes with `0` runtime bank conflicts.

| Target | Workload | Format | Cos Sim vs FP32 | Insts | Cycles | Utilization / Overlap | Bank Conflicts |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `mlp` | SwiGLU MLP (`2x128 -> 256 -> 128`) | `MX8` | `0.999909` | `40` | `8,378` | `79.0%` DMA, `20.8%` compute | `0` |
| `cnn` | DW-Conv2d + GroupNorm + ReLU + PW-Conv2d | `MX8` | `0.999990` | `2,617` | `14,250` | `94.4%` compute, `5.3%` DMA | `0` |
| `transformer` | RMSNorm + Causal SDPA + SwiGLU block | `MX8` | `0.999991` | `136` | `5,142` | `61.4%` DMA, `37.9%` compute | `0` |
| `deltanet` | Stateful GatedDeltaNet step (`FP32` state) | `MX8` | `0.999974` | `282` | `2,087` | `63.5%` compute, `35.5%` DMA | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX8` | `0.999960` | `133` | `175,495` | `98.1%` DMA, `18,149` ovl cyc (`10.3%`) | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX4` | `0.991615` | `93` | `92,979` | `95.6%` DMA, `17,388` ovl cyc (`18.7%`), `1.89x` faster | `0` |

## `v0.1` -> `v0.2` Software Evolution

| Dimension | `v0.1-baseline` | `v0.2` | Delta |
| :--- | :--- | :--- | :--- |
| ISA Opcodes (128-bit fixed) | `16` | `8` | `-50%` |
| Hardware Quant Formats (`G=32`) | `5` (`MX4`/`INT4`/`MX8`/`INT8`/`BF16`) | `3` (`MX4`/`MX8`/`BF16`) | `-40%` |
| IR Ops | `27` canonical + `3` fused (`30`) | `10` canonical (`0` fused) | `-67%` |
| Python Stack (`velta/*.py`) | `13,821` LOC (`18` files) | `4,358` LOC (`12` files) | `-68.5%` (`3.17x` smaller) |
| C++17 Runtime (`velta/csrc/*`) | `906` LOC (`3` files) | `906` LOC (`3` files) | Stable ABI (`0` warnings) |
| Test Suite (`test.py` + `tests/`) | `9,490` LOC (`9` files) | `1,735` LOC (`5` files) | `21/21` PASS (PyTorch & pure-NumPy) |

## Repository Map

| Path | LOC | Role |
| :--- | ---: | :--- |
| `velta/isa.py` | `272` | 8-opcode, fixed 128-bit ISA (`DMA`, `GEMM`, `ALU`, `SFU`, `REDUCE`, `WAIT`, `LOOP`, `HALT`) |
| `velta/quant.py` | `190` | Native `G=32` `MX4` (`4.25b`), `MX8` (`8.25b`), and `BF16` packing & dequantization |
| `velta/ir.py` | `385` | 10-op algebraic SSA IR + composable helpers (`rmsnorm`, `softmax`, `rope`, `swiglu`, `sdpa`, `conv2d`) |
| `velta/compiler.py` | `1,060` | 3-pass compiler: algebraic lowering, 8-bank SRAM + Belady spilling, K/N streaming, static `0`-conflict proof |
| `velta/sim.py` | `537` | Cycle-accurate `TileSim` (`KINTEX7_480T_CFG`, `EDGE_LPDDR5X_CFG`, `RTL_EXACT_CFG`) + co-sim bundles |
| `velta/torch_frontend.py` | `523` | Zero-rewrite PyTorch `torch.export` & `torch.compile` frontend (`velta.compile`, `velta.torch_backend`) |
| `velta/kernel.py` | `222` | `@velta.kernel` eDSL with compile-time bounds, alignment, and static `0`-bank-conflict verification |
| `velta/runtime.py` | `333` | Unified `VeltaBackend` (`SimBackend`, `VerilatorAXIBackend`, `FPGAMmioBackend`) & `ExecResult` telemetry |
| `velta/native.py` | `403` | `ctypes` bridge (`NativeBackend`) and on-demand build for `libvelta.so` |
| `velta/weights.py` | `259` | Zero-dependency Safetensors, GGUF (`Q4_0`/`Q8_0`), and local HF cache loader |
| `velta/__main__.py` | `125` | `velta` CLI (`--version`, `verify --target {mlp,cnn,transformer,deltanet,smollm}`) |
| `velta/__init__.py` | `49` | Public package exports (`__version__ = "0.2.0"`) |
| `velta/csrc/` | `906` | Zero-dependency C11/C++17 `libvelta` runtime (`velta.h`, `libvelta.cpp`, `Makefile`) |
| `test.py` + `tests/` | `1,735` | End-to-end regression suite (`21` tests; runs with or without PyTorch) |

## Documentation

- [ISA & Memory Model Specification (`v0.2`)](docs/isa.md)
- [Developer Guide (PyTorch, IR, `@velta.kernel`, `libvelta`, CLI)](docs/guide.md)
