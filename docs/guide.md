# Velta `v0.2` Developer Guide

Workflows for compiling PyTorch models, building 10-op algebraic IR graphs, writing custom SRAM-tiled `@velta.kernel` programs, running full autoregressive LLMs (`velta run`), sharding graphs across `2x`/`4x` tensor-parallel meshes (`velta.compile_mesh`), loading weights without PyTorch, and driving the C++17 `libvelta` runtime.

## 1. Zero-Rewrite PyTorch (`velta.compile` & `torch.compile`)

`velta.compile(model, example_inputs, linear_fmt=...)` exports an `nn.Module` via `torch.export`, lowers it mechanically onto Velta's 10-op algebraic SSA IR, quantizes linear weights to `"mx4"`, `"mx8"`, or `"bf16"` (with optional `fmt_overrides`), and statically proves zero SRAM bank conflicts. Mutated buffers persist in DRAM across calls; call `.sync_states_to_module()` to copy updated states back to PyTorch. For stateless graphs, `velta.torch_backend(...)` plugs directly into `torch.compile`.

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

## 2. 10-Op Algebraic IR (`velta.IRGraph` & `velta.compile_graph`)

All neural-network layers compose from 10 canonical IR ops (`linear`, `gemm`, `alu`, `sfu`, `reduce`, `gather`, `view`, `slice`, `permute`, `cat`) with pure-NumPy helpers (`rmsnorm`, `layernorm`, `softmax`, `silu`, `gelu`, `rope`, `swiglu`, `sdpa`, `conv2d`). The 3-pass compiler handles quantization, 8-bank SRAM allocation with Belady MIN DRAM spilling, double-buffered K/N tiling, and static bank-conflict proofs.

```python
import numpy as np
import velta

rng = np.random.default_rng(0)
g = velta.IRGraph("rmsnorm_swiglu")
x = g.input("x", (2, 64), "bf16")
wn = g.const("wn", np.ones((64,), np.float32), "fp32")
wg = g.weight("wg", rng.standard_normal((128, 64)).astype(np.float32) * 0.1, "mx8")
wu = g.weight("wu", rng.standard_normal((128, 64)).astype(np.float32) * 0.1, "mx8")
wd = g.weight("wd", rng.standard_normal((64, 128)).astype(np.float32) * 0.1, "mx4")

h = g.rmsnorm(x, wn, eps=1e-5, out_dtype="bf16")
y = g.swiglu(h, wg, wu, wd)
g.mark_output(y)

cg = velta.compile_graph(g, cfg=velta.RTL_EXACT_CFG)
outs, res = cg.execute(velta.SimBackend(dram_mb=16, cfg=velta.RTL_EXACT_CFG), {"x": rng.standard_normal((2, 64)).astype(np.float32)})
assert cg.bank_proof.verified and res.bank_conflicts == 0 and outs[y].shape == (2, 64)
```

## 3. Custom Fused Kernels (`@velta.kernel`)

`@velta.kernel` compiles explicit `DramArg` and `SramBuf` operations directly to Velta's 8-opcode 128-bit ISA with compile-time bounds, bank, dtype, and static zero-bank-conflict checks.

Each tile exposes **8 independent SRAM banks (`0..7`)** and **4 async DMA slots (`0..3`)**. Place active DMA and compute buffers on distinct banks so async prefetch overlaps compute with zero bank conflicts, and use `with k.loop(count):` for zero-overhead hardware loops (up to `4` nested levels).

```python
import numpy as np
import velta

@velta.kernel
def overlapped_loop_mx4(k, m: int, n: int, d: int):
    x_d = k.arg("x", (m, d), "bf16")
    w0_d = k.arg("w0", (n, d), "bf16", fmt="mx4")
    w1_d = k.arg("w1", (n, d), "bf16", fmt="mx4")
    y_d = k.arg("y", (m, n), "bf16", is_output=True)

    x_s = k.sram((m, d), bank=0, dtype="bf16")
    acc_s = k.sram((m, n), bank=1, dtype="fp32")        # FP32 accumulator on bank 1
    y_s = k.sram((m, n), bank=2, dtype="bf16")
    w_ping = k.sram(w0_d.nbytes, bank=4)                # Ping weight tile on bank 4
    w_pong = k.sram(w1_d.nbytes, bank=5)                # Pong weight tile on bank 5

    k.load(x_s, x_d, slot=0)
    k.load(w_ping, w0_d, slot=1)
    k.wait_dma()
    k.gemm(acc_s, x_s, w_ping, m, n, d, fmt="mx4", out_fp32=True)
    k.load(w_pong, w1_d, slot=2)                        # Prefetch bank 5 while looping on bank 4
    with k.loop(2):
        k.gemm(acc_s, x_s, w_ping, m, n, d, fmt="mx4", accumulate=True, out_fp32=True)
    k.wait_all()
    k.gemm(acc_s, x_s, w_pong, m, n, d, fmt="mx4", accumulate=True, out_fp32=True)
    k.cast(y_s, acc_s, rows=m, cols=n)                  # Cast FP32 accumulator -> BF16
    k.wait_comp()
    k.store(y_s, y_d, slot=0)
    k.wait_dma()

ck = overlapped_loop_mx4(4, 64, 128)
rng = np.random.default_rng(0)
out, res = ck.run(
    velta.SimBackend(dram_mb=16, cfg=ck.cfg),
    x=rng.standard_normal((4, 128)).astype(np.float32) * 0.5,
    w0=velta.quantize(rng.standard_normal((64, 128)).astype(np.float32) * 0.2, "mx4"),
    w1=velta.quantize(rng.standard_normal((64, 128)).astype(np.float32) * 0.2, "mx4"),
)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and res.overlap_cycles > 0
assert out["y"].shape == (4, 64)
```

## 4. Autoregressive LLM Runner (`velta.load_model` & `velta run`)

`velta.load_model(model_id, ...)` compiles every layer and LM head of a cached HuggingFace `.safetensors` model onto a single shared-DRAM `VeltaBackend` (`SimBackend`, `VerilatorAXIBackend`, or `FPGAMmioBackend`) with **zero-recompile KV-cache stepping** (`cg.set_pos(pos)` patches DMA store addresses in-place without recompiling). Both dense GQA Transformers (`SmolLM-135M`, 30 layers) and hybrid `GatedDeltaNet` + `GQA` architectures (`Qwen3.5-0.8B`, 24 layers) run natively in pure NumPy.

```python
import velta

model = velta.load_model("HuggingFaceTB/SmolLM-135M", fmt="mx8", max_ctx=64, n_layers=1, compute_logits=False)
hidden, res = model.step(504)
assert model.bank_proof_verified and res.bank_conflicts == 0 and hidden.shape == (model.hidden_size,)
```

From the CLI, `velta run` executes full-model autoregressive generation (pass `--prompt` with `tokenizers`/`transformers` installed, or `--token-ids` for pure-NumPy mode):

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 16 --fmt mx8
velta run Qwen/Qwen3.5-0.8B --prompt "The capital of France is" --max-tokens 5 --fmt mx8
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 --fmt mx4 --backend sim
```

## 5. Declarative `2x`/`4x` Tensor-Parallel Mesh (`velta.compile_mesh`)

`velta.compile_mesh(graph, n_tiles, shard, cfg=...)` shards an `IRGraph` across `1`, `2`, or `4` tiles using Megatron-style `"col"` (column-parallel) and `"row"` (row-parallel) weight annotations. The compiler automatically partitions each stage, verifies static zero-bank-conflict proofs on every tile, and inserts direct-SRAM Ring NoC `AllReduce(SUM)` barriers after row-parallel projections. Execute the compiled mesh identically on `SimMeshBackend` (`[sim-mesh-2x]`/`[sim-mesh-4x]`) or `VerilatorMeshBackend` (`[verilator-mesh-2x]`/`[verilator-mesh-4x]`).

```python
import numpy as np
import velta

rng = np.random.default_rng(0)
g = velta.IRGraph("tp_swiglu")
x = g.input("x", (1, 128), "bf16")
wg = g.weight("wg", rng.standard_normal((256, 128)).astype(np.float32) * 0.1, "mx4")
wu = g.weight("wu", rng.standard_normal((256, 128)).astype(np.float32) * 0.1, "mx4")
wd = g.weight("wd", rng.standard_normal((128, 256)).astype(np.float32) * 0.1, "mx4")
y = g.swiglu(x, wg, wu, wd, fmt="mx4")
g.mark_output(y)

cm = velta.compile_mesh(g, n_tiles=4, shard={"wg": "col", "wu": "col", "wd": "row"})
outs, res = cm.execute(velta.SimMeshBackend(n_tiles=4, dram_mb=32), {"x": rng.standard_normal((1, 128)).astype(np.float32)})
assert cm.bank_proof_verified and cm.num_allreduces == 1
assert res.tag == "[sim-mesh-4x]" and res.bank_conflicts == 0 and res.noc_cycles > 0 and outs[y].shape == (1, 128)
```

## 6. Zero-Dependency Weights, Co-Sim Bundles & C++17 Runtime (`libvelta`)

- **Weight Loaders (`velta/weights.py`):** `velta.SafetensorsStore.open(path)` (single or sharded `.safetensors`, lazy per-tensor `BF16`/`FP16`/`FP32`), `velta.GGUFStore.open(path)` (`.gguf` v2/v3 including `Q4_0`/`Q8_0`), and `velta.resolve_model_path(repo_or_path)` (local path or cached HuggingFace snapshot) require only stdlib + NumPy.
- **Golden Co-Sim Bundles (`velta/sim.py`):** `velta.export_cosim_bundle(...)` and `velta.verify_cosim_bundle(...)` emit and validate `program.vbin`, `dram_init.bin`, `dram_golden.bin`, and `manifest.json` (`"isa_version": "v0.2"`).
- **C++17 Runtime (`velta/csrc/velta.h`):** Defines a zero-dependency C11/C++17 ABI (`velta_open`, `velta_write_dram`, `velta_read_dram`, `velta_execute`, `velta_close`) built into `libvelta.so` and wrapped by `velta.NativeBackend` (as well as `VerilatorAXIBackend` and `FPGAMmioBackend`):
  - `kind="sim"` — Host DRAM buffer + in-process `TileSim` callback (`[sim]`).
  - `kind="verilator"` — Out-of-process AXI4-MM/AXI4-Lite co-sim binary (`verilator_bin=...` or `VELTA_VERILATOR_BIN`; `dram_mode="fixed"|"ddr4"|"lpddr5x"`).
  - `kind="mmio"` — Direct Linux `mmap` over `/dev/uio*`, `/dev/mem`, or `/dev/xdma*` AXI4-Lite BAR (`0x00..0x58` control, telemetry, and I-cache registers) plus contiguous FPGA DRAM (`[fpga]`).

```python
import numpy as np
import velta

@velta.kernel
def vec_neg_bf16(k, n: int):
    x_d = k.arg("x", (1, n), "bf16")
    y_d = k.arg("y", (1, n), "bf16", is_output=True)
    x_s = k.sram((1, n), bank=0, dtype="bf16")
    y_s = k.sram((1, n), bank=1, dtype="bf16")
    k.load(x_s, x_d, slot=0)
    k.wait_dma()
    k.neg(y_s, x_s, rows=1, cols=n)
    k.wait_comp()
    k.store(y_s, y_d, slot=0)
    k.wait_dma()

ck = vec_neg_bf16(64)
x_arr = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(1, 64)
with velta.NativeBackend(kind="sim", dram_mb=16, cfg=ck.cfg) as be:
    out, res = ck.run(be, x=x_arr)
assert res.tag == "[sim]" and res.bank_conflicts == 0 and np.allclose(out["y"], -x_arr, atol=2e-2)
```

## 7. CLI Verification (`velta verify`)

Run end-to-end compilation and `TileSim` accuracy + zero-bank-conflict checks from the command line:

```bash
velta --version
velta verify --target mlp           # Pure-NumPy SwiGLU MLP
velta verify --target smollm        # Real SmolLM-135M Layer 0 weights (local HF cache)
velta verify --target cnn           # PyTorch depthwise/pointwise Conv2d + GroupNorm
velta verify --target transformer   # PyTorch RMSNorm + Causal SDPA + SwiGLU
velta verify --target deltanet      # PyTorch stateful GatedDeltaNet recurrence
```
