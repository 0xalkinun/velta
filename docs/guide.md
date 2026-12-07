# Velta Developer Guide

Workflows for compiling PyTorch models, writing and composing custom SRAM-tiled kernels, loading weights without PyTorch, driving the C++17 runtime, and verifying hardware safety. Every Python block below is executed automatically by `test.py`.

## 1. Zero-Rewrite PyTorch (`velta.compile` & `torch.compile`)

`velta.compile(model, example_inputs, linear_fmt=...)` exports an `nn.Module` via `torch.export`, lowers it into Velta's 27-op canonical SSA IR (+ 3 fused ops), quantizes linear weights to `"bf16"`, `"mx8"`, `"mx4"`, `"int8"`, or `"int4"` (with optional `fmt_overrides`), and proves zero SRAM bank conflicts at compile time. Supported lowerings include dynamic `nn.Embedding`, tiled FlashAttention SDPA, grouped/depthwise `Conv2d` with lazy NHWC layout propagation, and `BatchNorm`/`GroupNorm`/Gemma `RMSNorm`. Mutated buffers persist in DRAM across calls; call `.sync_states_to_module()` to copy updated states back to PyTorch. For stateless graphs, `velta.torch_backend(...)` plugs directly into `torch.compile`.

```python
import torch
import torch.nn as nn
import velta

class RunningSum(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("state", torch.zeros(1, 32))
        self.proj = nn.Linear(32, 32, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.proj(x) + self.state
        self.state.copy_(out)
        return out

m_ref, m_vel = RunningSum().eval(), RunningSum().eval()
m_vel.load_state_dict(m_ref.state_dict())
x = torch.randn(1, 32)
vm = velta.compile(m_vel, x, linear_fmt="mx8")
y_vel = vm(x)
with torch.no_grad():
    y_ref = m_ref(x)
vm.sync_states_to_module()
assert vm.bank_proof.verified and vm.last_result.bank_conflicts == 0
assert torch.nn.functional.cosine_similarity(y_vel.flatten(), y_ref.flatten(), dim=0) > 0.999
assert torch.allclose(m_vel.state, y_vel, atol=1e-2)

stateless = nn.Sequential(nn.Linear(32, 64, bias=False), nn.GELU(), nn.Linear(64, 32, bias=False)).eval()
compiled = torch.compile(stateless, backend=velta.torch_backend(linear_fmt="mx4"))
assert compiled(x).shape == (1, 32)
```

## 2. Custom Fused Kernels (`@velta.kernel` & `IRGraph.custom_kernel`)

`@velta.kernel` compiles typed `DramBuf` and `SramBuf` ops directly to Velta's 128-bit ISA with compile-time checks for SRAM/DRAM bounds, byte alignment, dtype legality, and zero bank conflicts.

Each tile exposes **8 independent SRAM banks (`0..7`)** and **4 async DMA slots (`0..3`)** — place active DMA and compute buffers on distinct banks so async prefetch overlaps compute with zero bank conflicts, and use `with k.loop(count):` for zero-overhead hardware loops (up to 4 levels deep). Any `@velta.kernel` (or `CompiledKernel`) can also be composed directly inside a 27-op `IRGraph` via `g.custom_kernel(...)` alongside automatic SRAM allocation and Belady spilling.

```python
import numpy as np
import velta

@velta.kernel
def overlapped_loop_kernel(k, m: int, n: int, d: int):
    x_d = k.arg("x", (m, d), "bf16")
    w0_d, w1_d = k.arg("w0", (n, d), "mx4"), k.arg("w1", (n, d), "mx4")
    y_d = k.arg("y", (m, n), "bf16", output=True)
    x_s = k.sram((m, d), "bf16", bank=0)
    acc_s = k.sram((m, n), "fp32", bank=1)            # FP32 accumulator on bank 1
    y_s = k.sram((m, n), "bf16", bank=2)
    w_ping, w_pong = k.sram((n, d), "mx4", bank=4), k.sram((n, d), "mx4", bank=5)
    k.load(x_s, x_d, slot=0)
    k.load(w_ping, w0_d, slot=1)
    k.wait_dma()
    k.matmul(x_s, w_ping, acc_s)                      # Initialize FP32 accumulator
    k.load(w_pong, w1_d, slot=2)                      # Prefetch bank 5 while looping on bank 4
    with k.loop(2):
        k.matmul(x_s, w_ping, acc_s, accumulate=True) # Accumulate 2x into FP32 acc_s
    k.wait_all()
    k.matmul(x_s, w_pong, acc_s, accumulate=True)     # Add prefetched w_pong tile
    k.silu(acc_s, y_s)                                # Fused FP32 -> BF16 SiLU
    k.wait_comp()
    k.store(y_d, y_s, slot=0)
    k.wait_dma()

ck = overlapped_loop_kernel.compile(4, 64, 128)
rng = np.random.default_rng(0)
out, res = ck.run(
    velta.SimBackend(dram_mb=16),
    x=rng.standard_normal((4, 128)).astype(np.float32) * 0.5,
    w0=rng.standard_normal((64, 128)).astype(np.float32) * 0.2,
    w1=rng.standard_normal((64, 128)).astype(np.float32) * 0.2,
)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and res.overlap_cycles > 0
assert out["y"].shape == (4, 64)

@velta.kernel
def silu_bf16(k, n: int):
    x_d, y_d = k.arg("x", (1, n), "bf16"), k.arg("y", (1, n), "bf16", output=True)
    x_s, y_s = k.sram((1, n), "bf16", bank=0), k.sram((1, n), "bf16", bank=1)
    k.load(x_s, x_d, slot=0)
    k.wait_dma()
    k.silu(x_s, y_s)
    k.wait_comp()
    k.store(y_d, y_s, slot=0)
    k.wait_dma()

g = velta.IRGraph("composed_custom")
x_in = g.input("x", (1, 32), "bf16")
h = g.custom_kernel(silu_bf16, [x_in], compile_kwargs={"n": 32})
g.mark_output(g.add(h, x_in))
cg = velta.compile_graph(g, cfg=velta.RTL_EXACT_CFG)
be = velta.SimBackend(dram_mb=8, cfg=velta.RTL_EXACT_CFG)
cg.load_into(be)
cg_out, cg_res = cg.execute(be, {"x": np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(1, 32)})
assert cg.bank_proof.verified and cg_res.bank_conflicts == 0 and cg_out[g.outputs[0]].shape == (1, 32)
```

## 3. Zero-Dependency Weights & C++17 Runtime (`velta/weights.py`, `libvelta`)

- **Weight Loaders (`velta/weights.py`):** `velta.SafetensorsStore.open(path)` (single or sharded `.safetensors`, lazy per-tensor native `BF16`/`FP16`/`FP32`), `velta.GGUFStore.open(path)` (`.gguf` v2/v3 including `Q4_0`/`Q8_0`), and `velta.resolve_model_path(repo_or_path)` (local path or cached HuggingFace Hub snapshot) require only stdlib + NumPy.
- **C++17 Runtime (`velta/csrc/velta.h`):** Defines a zero-dependency C11/C++17 ABI (`velta_open`, `velta_write_dram`, `velta_read_dram`, `velta_execute`, `velta_close`) built into `libvelta.so` and wrapped by `velta.NativeBackend` (as well as `VerilatorAXIBackend` and `FPGAMmioBackend`):
  - `kind="sim"` — Host DRAM buffer + in-process cycle-accurate simulator callback (`[sim]`).
  - `kind="verilator"` — Out-of-process AXI4-MM/AXI4-Lite co-sim binary (`verilator_bin=...` or `VELTA_VERILATOR_BIN` env var; supports `dram_mode="fixed"|"ddr4"|"lpddr5x"`).
  - `kind="mmio"` — Direct Linux `mmap` over `/dev/uio*`, `/dev/mem`, or `/dev/xdma*` AXI4-Lite BAR (`0x00..0x58` control, telemetry, and I-cache registers) plus contiguous FPGA DRAM (`[fpga]`).

```python
import numpy as np
import velta

@velta.kernel
def vec_silu(k, n: int):
    x_d, y_d = k.arg("x", (1, n), "bf16"), k.arg("y", (1, n), "bf16", output=True)
    x_s, y_s = k.sram((1, n), "bf16", bank=0), k.sram((1, n), "bf16", bank=1)
    k.load(x_s, x_d, slot=0)
    k.wait_dma()
    k.silu(x_s, y_s)
    k.wait_comp()
    k.store(y_d, y_s, slot=0)
    k.wait_dma()

ck = vec_silu.compile(64)
x_arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(1, 64)
with velta.NativeBackend(kind="sim", dram_mb=16) as be:
    out, res = ck.run(be, x=x_arr)
assert res.tag == "[sim]" and res.bank_conflicts == 0 and out["y"].shape == (1, 64)

san_k = velta.sanitize_compiled(ck, {"x": x_arr})
ver_k = velta.verify_kernel(ck, {"x": x_arr}, ref_fn=lambda x: x / (1.0 + np.exp(-x)))
assert san_k.passed and ver_k.passed and ver_k.bank_conflicts_static == 0 and ver_k.bank_conflicts_runtime == 0
```

## 4. Profiling, Sanitizing & Verification (`velta profile|sanitize|verify`)

Inspect roofline utilization, export Chrome/Perfetto traces (`--chrome-trace`), run static + dynamic sanitizers (`sanitize_compiled` / `sanitize_static` for bank conflicts, OOB, uninitialized SRAM reads, `NaN`/`Inf`), and verify PyTorch targets (`verify_target`) or custom kernels (`verify_kernel`) against FP32 references (plus optional `--verilator-bin`):

```bash
velta profile --target cnn --chrome-trace trace.json
velta sanitize --target cnn
velta verify --target cnn --fmt mx8 --verilator-bin "$VELTA_VERILATOR_BIN"
```

```python
import velta
from velta.verify import resolve_target

rep = velta.verify_target("cnn", fmt="mx8")
assert rep.passed and rep.bank_conflicts_static == 0 and rep.bank_conflicts_runtime == 0

# resolve_target() returns (ref_model, vel_model, input_steps, meta)
_, mod, steps, _ = resolve_target("cnn")
vm = velta.compile(mod, steps[0], cfg=velta.RTL_EXACT_CFG, linear_fmt="mx8")
prof = velta.profile_compiled(vm, steps[0], cfg=velta.RTL_EXACT_CFG)
trace = prof.to_chrome_trace()
san = velta.sanitize_compiled(vm, steps[0], cfg=velta.RTL_EXACT_CFG)
assert san.passed and prof.cycles > 0 and len(trace["traceEvents"]) > 0
```
