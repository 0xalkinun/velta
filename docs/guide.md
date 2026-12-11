# Velta guide

How to compile PyTorch modules, build graphs by hand, write kernels, run LLMs, split work
across tiles, and use the C/C++ runtime. Every example here runs on a CPU with this repo.
See the [README](../README.md) for what is open and what is commercial, and
[isa.md](isa.md) for the instruction set and timing configs.

All cycle counts are `TileSim` output. Unless a section says otherwise, they use
`RTL_EXACT_CFG` (250 MHz, 3.2 GB/s).

## 1. PyTorch frontend (`velta.compile`, `torch.compile`)

Needs torch 2.9 or newer (`pip install -e '.[torch]'`). Older versions fail the torch
tests: 2.4 and 2.5 export attention as an op the frontend does not handle, and 2.6 to
2.8 fail to export the stateful GatedDeltaNet test module (`velta verify --target deltanet`).

`velta.compile(model, example_inputs, linear_fmt=...)` does four things:

1. exports the module with `torch.export` (`strict=False`);
2. converts each ATen op to Velta's graph IR, one handler per op;
3. quantizes linear weights to `"mx4"`, `"mx8"`, or `"bf16"` (`fmt_overrides` sets the
   format per weight);
4. compiles the graph and runs the bank-conflict check.

Buffers that the module changes in place (such as a running state) stay in simulated
DRAM between calls. `.sync_states_to_module()` copies them back to the PyTorch module.
For modules without state, `velta.torch_backend(...)` works as a `torch.compile` backend.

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

stateless = nn.Sequential(nn.Linear(32, 64, bias=False), nn.GELU(approximate="tanh"), nn.Linear(64, 32, bias=False)).eval()
compiled = torch.compile(stateless, backend=velta.torch_backend(linear_fmt="mx4"))
assert compiled(x).shape == (1, 32)
```

What the frontend covers: `linear`, `matmul`/`bmm`/`addmm`, `conv1d`/`conv2d` (not
transposed), `embedding`, `layer_norm`, `group_norm`, `batch_norm` (inference),
`rms_norm`, `softmax`, `scaled_dot_product_attention` (no dropout, static masks only),
`avg_pool2d`, `max_pool2d`, `adaptive_avg_pool2d` to 1x1, common activations (`silu`,
`gelu`, `sigmoid`, `tanh`, `relu`, `relu6`, `clamp`), elementwise math, reductions
(`sum`, `mean`, `amax`), and shape ops (`view`, `permute`, `cat`, `split`, `slice`, and
so on). The full list is the `if op == ...` chain in `velta/torch_frontend.py`. Unknown
ops raise `NotImplementedError`.

Ops that are lowered wrongly, with no error:

- `div` ignores `rounding_mode`.
- `gelu` always uses the tanh approximation. `nn.GELU()` defaults to exact erf, so use
  `nn.GELU(approximate="tanh")` to match.
- `rms_norm` with `eps=None` uses 1e-6, not PyTorch's default of the dtype's epsilon.
- `native_layer_norm`, `native_group_norm`, and `_native_batch_norm_legit_no_training`
  return the normalized tensor in place of the mean and rstd outputs.
- `max_pool2d_with_indices` returns the pooled values in place of the indices.

## 2. Graph IR (`velta.IRGraph`, `velta.compile_graph`)

The IR has 10 ops: `linear`, `gemm`, `alu`, `sfu`, `reduce`, `gather`, `view`, `slice`,
`permute`, `cat`. Helpers build common layers from them: `rmsnorm`, `layernorm`,
`softmax`, `silu`, `gelu` (tanh form), `rope`, `swiglu`, `sdpa`, `conv2d`.

The compiler has three passes. Pass 1 quantizes weights and removes dead nodes. Pass 2
places tensors in the 8 SRAM banks and, when SRAM is full, spills to DRAM the tensor
whose next use is furthest away (Belady's rule). Pass 3 emits instructions, splitting
large GEMMs along K and N and loading the next weight tile into a second bank while the
current one computes. The bank-conflict check runs last.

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

## 3. Hand-written kernels (`@velta.kernel`)

`@velta.kernel` turns a Python function into Velta instructions. You declare DRAM
arguments (`k.arg`) and SRAM buffers (`k.sram`) and issue loads, stores, and compute.
At build time it checks bounds, banks, and dtypes, and runs the bank-conflict check.

A tile has 8 SRAM banks (0 to 7) and 4 DMA slots (0 to 3). To let a DMA load overlap
with compute, put the buffer being loaded on a different bank from every buffer the
compute reads or writes. `with k.loop(count):` emits a hardware `LOOP`. `TileSim` gives
`LOOP` itself zero cycles. Up to 4 loops can be nested.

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
    w_ping = k.sram(w0_d.nbytes, bank=4)                # first weight tile on bank 4
    w_pong = k.sram(w1_d.nbytes, bank=5)                # second weight tile on bank 5

    k.load(x_s, x_d, slot=0)
    k.load(w_ping, w0_d, slot=1)
    k.wait_dma()
    k.gemm(acc_s, x_s, w_ping, m, n, d, fmt="mx4", out_fp32=True)
    k.load(w_pong, w1_d, slot=2)                        # load bank 5 while computing on bank 4
    with k.loop(2):
        k.gemm(acc_s, x_s, w_ping, m, n, d, fmt="mx4", accumulate=True, out_fp32=True)
    k.wait_all()
    k.gemm(acc_s, x_s, w_pong, m, n, d, fmt="mx4", accumulate=True, out_fp32=True)
    k.cast(y_s, acc_s, rows=m, cols=n)                  # FP32 -> BF16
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

`TileSim` applies each instruction's data effect when it issues, so it will not catch a
missing `WAIT`. The bank-conflict check will catch a compute instruction that touches a
bank a pending DMA uses, but not two DMAs that overlap.

## 4. LLM runner (`velta.load_model`, `velta run`)

`velta.load_model(model_id, ...)` reads a safetensors model from a local path or the
Hugging Face cache. It compiles every layer and the output head once, places all of them
in one shared simulated DRAM, and returns a model you can `step()` one token at a time.
The KV cache write address changes with the position; `set_pos(pos)` patches those DMA
addresses in the compiled program, so nothing is recompiled per token.

Tested models: `HuggingFaceTB/SmolLM-135M` (30 Llama-style layers) and
`Qwen/Qwen3.5-0.8B` (18 GatedDeltaNet and 6 attention layers). Batch size is 1.

`load_model` defaults to the hypothetical `EDGE_LPDDR5X_CFG`. Pass `cfg=` to choose:

```python
import velta

model = velta.load_model(
    "HuggingFaceTB/SmolLM-135M", fmt="mx8", cfg=velta.RTL_EXACT_CFG,
    max_ctx=64, n_layers=1, compute_logits=False,
)
hidden, res = model.step(504)
assert model.bank_proof_verified and res.bank_conflicts == 0 and hidden.shape == (model.hidden_size,)
```

From the command line, `velta run` runs the full model. It defaults to
`RTL_EXACT_CFG`; `--cfg kintex7` and `--cfg edge` pick the other two configs. Text
prompts need `tokenizers` or `transformers`; `--token-ids` needs neither.

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 8
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 --fmt mx4
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 --cfg edge
```

The output names the config and its clock, and labels `tok/s` as simulated. `tok/s` is
the clock rate divided by the average cycles per token over every forward pass in the
run, prompt tokens included. `--backend verilator` and `--backend fpga` need commercial
binaries or a bitstream.

## 5. Multiple tiles (`velta.compile_mesh`)

`velta.compile_mesh(graph, n_tiles, shard, cfg=...)` splits a graph across 1, 2, or 4
tiles. You mark each weight `"col"` (each tile gets a slice of the output features) or
`"row"` (each tile gets a slice of the input features), as in Megatron-LM. After each row-split projection the compiler inserts an all-reduce
(sum) between tiles. It runs the bank-conflict check on every tile's program. Graphs with
state are not supported on more than one tile.

`SimMeshBackend` runs each tile on its own `TileSim`. The all-reduce is done in NumPy, and
its modeled cost goes into `res.noc_cycles`. `res.cycles` does not include it, so compare
`cycles + noc_cycles` when you judge a speedup. `VerilatorMeshBackend` needs a commercial
Verilator binary.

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

## 6. Weights, co-simulation files, and the C/C++ runtime

- **Weight readers** (`velta/weights.py`, stdlib and NumPy only):
  `velta.SafetensorsStore.open(path)` reads single or sharded safetensors (BF16, FP16,
  FP32), one tensor at a time. `velta.resolve_model_path(repo_or_path)` finds a local path
  or a cached Hugging Face snapshot (it honors `HF_HUB_CACHE` and `HF_HOME`).
  `velta.GGUFStore.open(path)` reads GGUF v2/v3 (F32, F16, BF16, Q4_0, Q8_0); it has no
  tests, and `load_model` does not use it.
- **Co-simulation files** (`velta/sim.py`): `velta.export_cosim_bundle(...)` writes
  `program.vbin`, `dram_init.bin`, `dram_golden.bin`, and `manifest.json`.
  `velta.verify_cosim_bundle(...)` re-runs them on `TileSim` and checks the simulator
  against its own golden output. See [isa.md](isa.md#6-co-simulation-bundle).
- **C/C++ runtime** (`velta/csrc/`): `velta.h` is a C ABI (`velta_open`,
  `velta_write_dram`, `velta_read_dram`, `velta_execute`, `velta_close`) implemented in
  C++17 as `libvelta.so`. `velta.NativeBackend` loads it with `ctypes` and builds it with
  `g++` or `clang++` on first use. It has three kinds:
  - `kind="sim"`: host memory plus a callback into `TileSim`. Works with this repo.
    Defaults to `EDGE_LPDDR5X_CFG`; pass `cfg=`.
  - `kind="verilator"`: talks to an out-of-process Verilator binary over AXI4. Needs the
    commercial binary (`verilator_bin=...` or `VELTA_VERILATOR_BIN`).
  - `kind="mmio"`: maps an FPGA's AXI4-Lite registers and DRAM through `/dev/uio*`,
    `/dev/mem`, or `/dev/xdma*`. Needs the commercial bitstream on a board.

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

## 7. `velta verify`

Each target builds a small workload, compiles it, runs it on `TileSim` with
`RTL_EXACT_CFG` (250 MHz), and compares the output to a float32 reference (NumPy or
PyTorch). It exits non-zero if the cosine similarity is too low or a bank conflict is
found.

| Command | Workload | Needs | Output (`RTL_EXACT_CFG`, 250 MHz) |
| :--- | :--- | :--- | :--- |
| `velta verify --target mlp` | SwiGLU MLP, MX8 | NumPy | `cos=0.999909 ... cycles=32334` |
| `velta verify --target smollm` | SmolLM-135M layer 0 RMSNorm + SwiGLU, MX8 | cached SmolLM-135M | `cos=0.999960 ... cycles=287164` |
| `velta verify --target cnn` | depthwise conv, GroupNorm, ReLU, pointwise conv | torch | `cos=0.999990 ... cycles=40401` |
| `velta verify --target transformer` | RMSNorm, causal attention, SwiGLU | torch | `cos=0.999991 ... cycles=31902` |
| `velta verify --target deltanet` | one GatedDeltaNet-style state update | torch | `cos=0.999974 ... cycles=6103` |

The last digits of `cos` can differ on other machines because NumPy's matrix multiply
order depends on the BLAS library.
