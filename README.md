# Velta (`v0.2`)

Velta is an open, compiler-first AI accelerator stack (`Apache-2.0`) targeting sub-15W, low-cost, deterministic edge/robotics/VLA and local LLM inference — and a minimal, verifiable NPU architecture.

## Why Velta `v0.2`

1. **Native `G=32` `MX4` / `MX8` in Hardware:** First-class microscaling `MX4` (`4.25` bits/elem, `E8M0` + `FP4 E2M1`), `MX8` (`8.25` bits/elem, `E8M0` + signed `INT8`), and `BF16` with `FP32` accumulation unlock high effective bandwidth on commodity `LPDDR5X` / `DDR4`.
2. **8 Orthogonal Primitives + ~5.2K-LOC Python Stack:** A fixed 128-bit, 8-opcode ISA (`DMA`, `GEMM`, `ALU`, `SFU`, `REDUCE`, `WAIT`, `LOOP`, `HALT`) and 10-op algebraic SSA IR compose `RMSNorm`, `Softmax`, `SiLU`, `RoPE`, `SwiGLU`, `SDPA`, `Conv2d`, and stateful recurrences cleanly — supporting day-1 LLMs, hybrid SSMs (e.g., `Qwen3.5` GatedDeltaNet), ViTs, DiTs, and VLAs without per-model ISA bloat.
3. **Deterministic Banked SRAM + Double-Buffered DMA:** `8` independent on-chip SRAM banks, `4` async DMA slots, Belady MIN DRAM spilling, and compile-time static `0`-bank-conflict proofs deliver predictable latency without hardware cache thrashing.

## 60-Second Quickstart

```bash
pip install -e .             # Pure-NumPy core (no PyTorch required)
pip install -e '.[torch]'    # Optional PyTorch frontend
python3 test.py              # 31 end-to-end tests (pure-NumPy + optional PyTorch)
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

### Autoregressive LLM Runner (`velta run`)

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 16 --fmt mx8
velta run Qwen/Qwen3.5-0.8B --prompt "The capital of France is" --max-tokens 5 --fmt mx8
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 --fmt mx4
```

### Declarative `2x`/`4x` Tensor-Parallel Mesh (`velta.compile_mesh`)

```python
cm = velta.compile_mesh(g, n_tiles=4, shard={"wg": "col", "wu": "col", "wd": "row"})
outs, res = cm.execute(velta.SimMeshBackend(n_tiles=4, dram_mb=32), {"x": x_in})
assert cm.bank_proof_verified and cm.num_allreduces == 1 and res.bank_conflicts == 0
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

> Provenance: `[sim]` cycle-accurate `TileSim`. Single-block targets use calibrated `RTL_EXACT_CFG` (`250 MHz`, `3.2 GB/s`, `128` MAC/cyc, `8`-lane BF16 / `4`-lane FP32 VEC, `1 MB` 8-bank SRAM); full-model `velta run` rows use `EDGE_LPDDR5X_CFG` (`1.0 GHz`, `68.0 GB/s`, `4 MB` SRAM). Every compiled program passes static `bank_proof=True` and executes with `0` runtime bank conflicts.

| Target | Workload | Format | Accuracy vs FP32 | Insts | Cycles | Utilization / Throughput | Bank Conflicts |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `mlp` | SwiGLU MLP (`2x128 -> 256 -> 128`) | `MX8` | `cos=0.999909` | `40` | `32,334` | `74.5%` compute, `25.4%` DMA | `0` |
| `cnn` | DW-Conv2d + GroupNorm + ReLU + PW-Conv2d | `MX8` | `cos=0.999990` | `2,617` | `40,401` | `97.8%` compute, `2.1%` DMA | `0` |
| `transformer` | RMSNorm + Causal SDPA + SwiGLU block | `MX8` | `cos=0.999991` | `136` | `31,902` | `87.8%` compute, `12.0%` DMA | `0` |
| `deltanet` | Stateful GatedDeltaNet step (`FP32` state) | `MX8` | `cos=0.999974` | `222` | `6,103` | `85.6%` compute, `14.1%` DMA | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX8` | `cos=0.999960` | `133` | `287,164` | `74.9%` DMA, `71.7%` comp, `133,627` ovl (`46.5%`) | `0` |
| `smollm` | `SmolLM-135M` L0 RMSNorm + SwiGLU | `MX4` | `cos=0.991615` | `93` | `177,518` | `62.5%` DMA, `72.1%` comp, `61,455` ovl (`34.6%`), `1.62x` faster | `0` |
| `velta run` | Full 30L `SmolLM-135M` (`EDGE_LPDDR5X_CFG`) | `MX8` | `cos=0.998693`, top-1 match | `30L` | `2,819,939` / tok | `354.62 tok/s`, `50.39 GB/s` | `0` |
| `velta run` | Full 24L `Qwen3.5-0.8B` (`EDGE_LPDDR5X_CFG`) | `MX8` | `5/5` top-1 (`0.999459..0.999924`) | `24L` | `16,406,496` / tok | `60.95 tok/s`, `58.16 GB/s` | `0` |

## `v0.1` -> `v0.2` Software Evolution

| Dimension | `v0.1-baseline` | `v0.2` | Delta |
| :--- | :--- | :--- | :--- |
| ISA Opcodes (128-bit fixed) | `16` | `8` | `-50%` |
| Hardware Quant Formats (`G=32`) | `5` (`MX4`/`INT4`/`MX8`/`INT8`/`BF16`) | `3` (`MX4`/`MX8`/`BF16`) | `-40%` |
| IR Ops | `27` canonical + `3` fused (`30`) | `10` canonical (`0` fused) | `-67%` |
| Python Stack (`velta/*.py`) | `13,821` LOC (`18` files) | `5,229` LOC (`14` files) | `-62.2%` (`2.64x` smaller) |
| C++17 Runtime (`velta/csrc/*`) | `906` LOC (`3` files) | `906` LOC (`3` files) | Stable ABI (`0` warnings) |
| Test Suite (`test.py` + `tests/`) | `9,490` LOC (`9` files) | `2,365` LOC (`7` files) | `31/31` PASS (PyTorch & pure-NumPy) |

## Repository Map

| Path | LOC | Role |
| :--- | ---: | :--- |
| `velta/isa.py` | `272` | 8-opcode, fixed 128-bit ISA (`DMA`, `GEMM`, `ALU`, `SFU`, `REDUCE`, `WAIT`, `LOOP`, `HALT`) |
| `velta/quant.py` | `190` | Native `G=32` `MX4` (`4.25b`), `MX8` (`8.25b`), and `BF16` packing & dequantization |
| `velta/ir.py` | `409` | 10-op algebraic SSA IR + composable helpers (`rmsnorm`, `softmax`, `rope`, `swiglu`, `sdpa`, `conv2d`) |
| `velta/compiler.py` | `1,167` | 3-pass compiler: algebraic lowering, 8-bank SRAM + Belady spilling, K/N streaming, zero-recompile KV stepping, static `0`-conflict proof |
| `velta/sim.py` | `569` | Cycle-accurate `TileSim` (`KINTEX7_480T_CFG`, `EDGE_LPDDR5X_CFG`, `RTL_EXACT_CFG`) + co-sim bundles |
| `velta/torch_frontend.py` | `523` | Zero-rewrite PyTorch `torch.export` & `torch.compile` frontend (`velta.compile`, `velta.torch_backend`) |
| `velta/kernel.py` | `222` | `@velta.kernel` eDSL with compile-time bounds, alignment, and static `0`-bank-conflict verification |
| `velta/runner.py` | `288` | Autoregressive LLM runner (`load_model`, `VeltaModel`) for `SmolLM` & `Qwen3.5` hybrid GatedDeltaNet + GQA |
| `velta/mesh.py` | `360` | Declarative `2x`/`4x` tensor-parallel `compile_mesh`, `SimMeshBackend`, and `VerilatorMeshBackend` |
| `velta/runtime.py` | `334` | Unified `VeltaBackend` (`SimBackend`, `VerilatorAXIBackend`, `FPGAMmioBackend`) & `ExecResult` telemetry |
| `velta/native.py` | `403` | `ctypes` bridge (`NativeBackend`) and on-demand build for `libvelta.so` |
| `velta/weights.py` | `259` | Zero-dependency Safetensors, GGUF (`Q4_0`/`Q8_0`), and local HF cache loader |
| `velta/__main__.py` | `181` | `velta` CLI (`--version`, `verify --target ...`, `run <model>`) |
| `velta/__init__.py` | `52` | Public package exports (`__version__ = "0.2.0"`) |
| `velta/csrc/` | `906` | Zero-dependency C11/C++17 `libvelta` runtime (`velta.h`, `libvelta.cpp`, `Makefile`) |
| `test.py` + `tests/` | `2,365` | End-to-end regression suite (`31` tests; runs with or without PyTorch) |

## Documentation

- [ISA & Memory Model Specification (`v0.2`)](docs/isa.md)
- [Developer Guide (PyTorch, IR, `@velta.kernel`, `velta run`, `compile_mesh`, `libvelta`, CLI)](docs/guide.md)
