# Velta guide

This guide covers the PyTorch frontend, graph IR, hand-written kernels, the LLM runner,
multi-tile execution, the C/C++ runtime, and tests. Every example runs on a CPU. Section 4
needs the SmolLM-135M weights (541 MB), and its accuracy subsection needs torch and
transformers. Section 6 needs `g++` or `clang++`. See the [README](../README.md) for what
is open versus commercial, and [isa.md](isa.md) for the instruction set and timing
configs.

All cycle counts come from `TileSim`. Unless stated otherwise, they use `RTL_EXACT_CFG`
(250 MHz, 3.2 GB/s).

## 1. PyTorch frontend (`velta.compile`, `torch.compile`)

Needs torch 2.9 or newer (`pip install -e '.[torch]'`). Older versions are not supported.

`velta.compile(model, example_inputs, linear_fmt=...)` runs four steps:

1. Export the module with `torch.export` (`strict=False`).
2. Convert each ATen op to Velta's graph IR, one handler per op.
3. Quantize linear weights to `"mx4"`, `"mx8"`, or `"bf16"`. Use `fmt_overrides` to set
   the format per weight.
4. Compile the graph and run the bank-conflict check.

Buffers that the module changes in place (such as running state) stay in simulated DRAM
between calls. `.sync_states_to_module()` copies them back to the PyTorch module. For
stateless modules, `velta.torch_backend(...)` works as a `torch.compile` backend.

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

stateless = nn.Sequential(
    nn.Linear(32, 64, bias=False), nn.GELU(approximate="tanh"), nn.Linear(64, 32, bias=False)
).eval()
compiled = torch.compile(stateless, backend=velta.torch_backend(linear_fmt="mx4"))
assert compiled(x).shape == (1, 32)
```

Supported ops: `linear`, `matmul`/`bmm`/`addmm`, `conv1d`/`conv2d` (not transposed),
`embedding`, `layer_norm`, `group_norm`, `batch_norm` (inference), `rms_norm`, `softmax`,
`scaled_dot_product_attention`, `avg_pool2d`, `max_pool2d`, `adaptive_avg_pool2d` to 1x1,
common activations (`silu`, `gelu`, `sigmoid`, `tanh`, `relu`, `relu6`, `clamp`),
elementwise math, reductions (`sum`, `mean`, `amax`), and shape ops (`view`, `permute`,
`cat`, `split`, `slice`, and others). `scaled_dot_product_attention` does not support dropout. Its boolean mask must be
constant, while a float mask can be an input. The `_LOWERINGS` table at the top of
`velta/torch_frontend.py` lists every op, and `gelu` supports both forms.

### Known limitations

Unknown ops raise `NotImplementedError` at compile time. So do these arguments and
outputs:

- `div` with a `rounding_mode`, or by a literal 0.
- `addmm` with `beta` or `alpha` other than 1.
- `layer_norm` and `rms_norm` over more than the last dim.
- `conv1d` and `conv2d` with a string `padding`, such as `"same"`.
- `repeat_interleave` with a tensor of repeats.
- `batch_norm` in training mode.
- Casts to fp16 or float64, and `dtype=torch.float16` in `sum`, `mean`, or `softmax`.
- The mean and rstd outputs of `native_layer_norm`, `native_group_norm`, and
  `_native_batch_norm_legit_no_training`, if the graph uses them.
- The indices from `max_pool2d_with_indices`, if the graph uses them.

These compile without an error but differ from PyTorch:

- Float user inputs are rounded to bf16, whatever their dtype (fp32, fp16, or float64).
- `dtype=torch.float64` in `sum`, `mean`, or `softmax` computes in fp32.
- `sqrt(x)` and `pow(x, 0.5)` of a negative `x` give a large negative number, not NaN.
- Exact `gelu` computes erf with the Abramowitz and Stegun 7.1.26 polynomial.

## 2. Graph IR (`velta.IRGraph`, `velta.compile_graph`)

The IR has 10 ops: `linear`, `gemm`, `alu`, `sfu`, `reduce`, `gather`, `view`, `slice`,
`permute`, `cat`. Helpers build common layers from them: `rmsnorm`, `layernorm`,
`softmax`, `silu`, `gelu` (tanh form), `rope`, `swiglu`, `sdpa`, `conv2d`.

Where you can leave out a weight format, it defaults to MX8: `g.weight`, `velta.compile`,
`velta.torch_backend`, `load_model`, and `velta run`. `g.conv2d` defaults to BF16. `k.gemm`
in kernels (section 3) and `velta.isa.gemm` read packed weights, so they need `fmt`.

The compiler runs three passes. Pass 1 quantizes weights and removes dead nodes. Pass 2
places tensors in the 8 SRAM banks. When SRAM fills up, it spills to DRAM the tensor
whose next use is furthest away (Belady's rule). Pass 3 emits instructions. It splits
large GEMMs along K and N and loads the next weight tile into another bank while the
current tile computes. The bank-conflict check runs last.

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
be = velta.SimBackend(dram_mb=16, cfg=velta.RTL_EXACT_CFG)
outs, res = cg.execute(be, {"x": rng.standard_normal((2, 64)).astype(np.float32)})
assert cg.bank_proof.verified and res.bank_conflicts == 0 and outs[y].shape == (2, 64)
```

### Use the same config everywhere

A program is compiled for one `TileConfig`. `CompiledGraph.execute`,
`CompiledKernel.execute`, and `CompiledMesh.execute` raise a `ValueError` if the backend
uses a config with other values. `load_model(cfg=, backend=)` and
`velta.compile(backend=)` raise the same error. This example runs the `velta verify` graph
on a matching backend, then on a `KINTEX7_480T_CFG` backend:

```python
import numpy as np
import velta

rng = np.random.default_rng(0)
g = velta.IRGraph("mlp")
x = g.input("x", (2, 128), "bf16")
ws = [
    g.weight(name, rng.standard_normal(shape).astype(np.float32) * 0.1, "mx8")
    for name, shape in (("wg", (256, 128)), ("wu", (256, 128)), ("wd", (128, 256)))
]
g.mark_output(g.swiglu(x, *ws, fmt="mx8"))
cg = velta.compile_graph(g, cfg=velta.RTL_EXACT_CFG)
xin = {"x": rng.standard_normal((2, 128)).astype(np.float32)}
_, same = cg.execute(velta.SimBackend(dram_mb=16, cfg=velta.RTL_EXACT_CFG), xin)
print("same cfg:", same.cycles, "cycles")
try:
    cg.execute(velta.SimBackend(dram_mb=16, cfg=velta.KINTEX7_480T_CFG), xin)
except ValueError as err:
    print(err)
```

```text
same cfg: 32334 cycles
Backend config 'Velta-Kintex7-480T' differs from compiled config 'Velta-RTL-AXI4' in clock_ghz, dram_bw_gbs, dram_startup_cyc, dram_gather_row_cyc, vec_lanes, timing; pass the same cfg= to both
```

## 3. Hand-written kernels (`@velta.kernel`)

`@velta.kernel` compiles a Python function into Velta instructions. Declare DRAM arguments
(`k.arg`) and SRAM buffers (`k.sram`), then issue loads, stores, and compute. At build
time it checks bounds, banks, and dtypes, and runs the bank-conflict check. The decorator
defaults to `RTL_EXACT_CFG`. `ck.cfg` holds that config, so pass it to the backend.
`ck.execute(backend, inputs)` runs the kernel, like `CompiledGraph.execute`. Each input
is a NumPy array, a `velta.quantize` result for an argument with `fmt`, or raw bytes.

A single MX4 linear layer:

```python
import numpy as np
import velta

@velta.kernel
def linear_mx4(k, m: int, n: int, d: int):
    x_d = k.arg("x", (m, d), "bf16")
    w_d = k.arg("w", (n, d), "bf16", fmt="mx4")
    y_d = k.arg("y", (m, n), "bf16", is_output=True)
    x_s = k.sram((m, d), bank=0, dtype="bf16")
    w_s = k.sram(w_d.nbytes, bank=4)
    y_s = k.sram((m, n), bank=1, dtype="bf16")
    k.load(x_s, x_d, slot=0)
    k.load(w_s, w_d, slot=1)
    k.wait_dma()
    k.gemm(y_s, x_s, w_s, m, n, d, fmt="mx4")
    k.wait_comp()
    k.store(y_s, y_d, slot=0)
    k.wait_dma()

ck = linear_mx4(4, 64, 64)
w_q = velta.quantize(np.ones((64, 64), np.float32) * 0.1, "mx4")
x = np.ones((4, 64), np.float32)
out, res = ck.execute(velta.SimBackend(dram_mb=16, cfg=ck.cfg), {"x": x, "w": w_q})
assert ck.bank_proof.verified and res.bank_conflicts == 0 and out["y"].shape == (4, 64)
```

A tile has 8 SRAM banks (0 to 7) and 4 DMA slots (0 to 3). To overlap a DMA load with
compute, put the loaded buffer in a bank that compute does not read or write.
`with k.loop(count):` emits a hardware `LOOP`. `TileSim` charges zero cycles for `LOOP`
itself. Up to 4 loops can nest.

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
inputs = {
    "x": rng.standard_normal((4, 128)).astype(np.float32) * 0.5,
    "w0": velta.quantize(rng.standard_normal((64, 128)).astype(np.float32) * 0.2, "mx4"),
    "w1": velta.quantize(rng.standard_normal((64, 128)).astype(np.float32) * 0.2, "mx4"),
}
out, res = ck.execute(velta.SimBackend(dram_mb=16, cfg=ck.cfg), inputs)
assert ck.bank_proof.verified and res.bank_conflicts == 0 and res.overlap_cycles > 0
assert out["y"].shape == (4, 64)
```

`TileSim` applies each instruction's data effect on issue, so it does not catch a missing
`WAIT`. The bank-conflict check catches a compute instruction that touches a bank used by
a pending DMA, but it does not catch two overlapping DMAs.

## 4. LLM runner (`velta.load_model`, `velta run`)

`velta.load_model(model_id, ...)` reads a safetensors model from a local path or the
Hugging Face cache. It compiles each layer and the output head once and places them in
one shared simulated DRAM. You then call `step()` one token at a time. The KV cache write
address changes with position. `set_pos(pos)` patches those DMA addresses in place
instead of recompiling.

Attention cost follows the position, not `max_ctx`. For each attention layer,
`load_model` also compiles programs that read only the first 16, 32, 64, and so on cache
slots, up to `max_ctx`. It compiles them with `compile_graph(..., share=cg)`, so they use
the layer's weights and KV cache in DRAM, not copies. `step()` runs the shortest program
that holds the position, so attention reads only up to the position rounded up to a power
of two or to `max_ctx`. This prints the simulated cycles of one SmolLM-135M layer (MX8,
`RTL_EXACT_CFG`, 250 MHz) at a few positions:

```python
import velta

model = velta.load_model("HuggingFaceTB/SmolLM-135M", max_ctx=1024, n_layers=1, compute_logits=False)
cycles = [model.step(504)[1].cycles for _ in range(257)]
for pos in (0, 16, 32, 64, 128, 256):
    print(f"position {pos}: {cycles[pos]:,} cycles")
```

```text
position 0: 415,650 cycles
position 16: 435,623 cycles
position 32: 475,929 cycles
position 64: 556,397 cycles
position 128: 667,491 cycles
position 256: 1,224,355 cycles
```

Positions 0 to 15 run the 16-slot program, 16 to 31 the 32-slot one, and so on. From 512
slots on, attention no longer fits in SRAM, so each slot costs more.

Tested models: `HuggingFaceTB/SmolLM-135M` (30 Llama-style layers) and `Qwen/Qwen3.5-0.8B`
(18 GatedDeltaNet linear-attention and 6 attention layers). Batch size is 1.

`load_model` defaults to `RTL_EXACT_CFG`. Pass `cfg=` to pick another config:

```python
import velta

model = velta.load_model(
    "HuggingFaceTB/SmolLM-135M", fmt="mx8", cfg=velta.RTL_EXACT_CFG,
    max_ctx=64, n_layers=1, compute_logits=False,
)
hidden, res = model.step(504)
assert model.bank_proof_verified and res.bank_conflicts == 0
assert hidden.shape == (model.hidden_size,)
```

`velta run` runs the full model from the command line. It defaults to `RTL_EXACT_CFG`.
Use `--cfg kintex7` for the other config. Text prompts need
`tokenizers` (`pip install tokenizers`). `--token-ids` does not.

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 8
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 --fmt mx4
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 --cfg kintex7
```

The output prints the config and clock and marks `tok/s` as simulated. All 13 positions in
a 5-prompt, 8-generated run fit in the 16-slot attention programs, so `--max-ctx` (default
128) hardly changes it. For SmolLM-135M MX8 on `RTL_EXACT_CFG` (250 MHz), it gives 16.92
tok/s at `--max-ctx 16`, and 16.91 at 128 and at 1024 (swap `--max-ctx 16` for
`--max-ctx 1024`):

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 \
    --max-ctx 16
```

Host work is not counted (see the [README](../README.md#simulated-performance)).
`--backend verilator` and `--backend fpga` need commercial binaries or a bitstream.
`--backend fpga` also needs `--ctrl-path` and `--dram-path`; it reads cycles from the
board's cycle counters and labels `tok/s` with the clock it assumes, such as
`tok/s at 250 MHz, from cycle counters`.

If the model is not in the Hugging Face cache, `velta run` prints the `hf download`
command to fetch it and exits with status 2.

### Check accuracy against transformers

`velta accuracy` runs float32 Hugging Face `transformers` on a CPU twice on a JSON file of
token IDs. The first run uses the original weights. The second unties the output head from
the embedding and sets each linear weight to the value Velta stores after quantizing it,
as `load_model` would. It prints perplexity, top-1 match (the share of positions whose top
token equals the float32 top token), mean KL divergence from the float32 next-token
distribution in nats, and bits per weight. Bits per weight count the layers and the output
head; the embedding lookup runs on the host in float32.

It needs `pip install -e '.[torch,hf]'`. On Linux, the default torch wheel includes CUDA
and is several GB. Optional, on Linux, for CPU-only torch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[torch,hf]'
```

SmolLM-135M (`tests/accuracy_text.json`) and Qwen3.5-0.8B (`tests/accuracy_text_qwen.json`)
are tested. Qwen3.5 needs a `transformers` release with Qwen3.5 (tested with 5.27.1). The
[README](../README.md#accuracy) has both result tables.

Why MX4 keeps the output head at MX8 by default:

- In SmolLM-135M, the output head (49,152 x 576, shared with the embedding) is the most
  sensitive weight. With bf16 layers and an MX4 head, perplexity is 14.02, worse than MX4
  in all 30 layers with an MX8 head (12.94). The checkpoint is bf16, so bf16 layers lose
  nothing; reproduce with `--fmt bf16 --head-fmt mx4`. So with `fmt="mx4"` (`--fmt mx4`),
  `load_model` and `velta run` keep the head at MX8 unless you pass `head_fmt="mx4"`
  (`--head-fmt mx4`).
- In Qwen3.5-0.8B, the output head (248,320 x 1,024, shared with the embedding) holds 34%
  of the linear weights. GatedDeltaNet layers keep their small `in_proj_a` and `in_proj_b`
  weights in bf16, as `load_model` does, so MX8 comes to 8.26 bits per weight, not 8.25.
  Here the head is not the main cost: bf16 layers with an MX4 head give perplexity 10.21
  (`--fmt bf16 --head-fmt mx4`). The MX8 head lowers perplexity from 11.97 to 11.61 and
  raises top-1 match from 76.2% to 80.1%, for 1.35 more bits per weight.

The tables come from `transformers` because it runs the whole text in seconds, though it
leaves out `TileSim` and does not round activations to bf16. `--check-sim N` also runs the
first N tokens on `TileSim` (`RTL_EXACT_CFG`) with the same weights and prints the mean
logit cosine similarity and the number of positions with the same top token. On
SmolLM-135M (first 64 tokens, MX8, `RTL_EXACT_CFG`), mean cosine similarity is 0.9999 and
the top token matches at 64 of 64 positions (about 40 seconds on a desktop CPU):

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --check-sim 64
```

```text
fp32, 519 tokens: perplexity 9.99
mx8 layers, mx8 head, 8.25 bits/weight: perplexity 10.02 | top-1 match 95.6% | KL 0.0059
TileSim, first 64 tokens: mean logit cosine 0.9999 | same top-1 at 64 of 64 positions
```

On Qwen3.5-0.8B (first 16 tokens, MX4 layers with MX8 head, `RTL_EXACT_CFG`), mean logit
cosine is 1.0000 to four places and the top token matches at 16 of 16 positions; MX8 gives
the same. That takes about 2.5 minutes on a desktop CPU, or about 20 seconds without
`--check-sim 16`.

`tests/test_runner.py` holds the regression bounds: on 64 SmolLM-135M tokens with MX8
(`simulator_matches_transformers`), mean cosine similarity at least 0.999 and same top-1
at 90% of positions or more; MX8 perplexity at most 1.02 times float32 and top-1 match at
least 93%. Each top-1 bound sits about 3 points below the measured value (1.5 to 3
standard errors on 519 tokens). A slow test checks Qwen3.5-0.8B with MX4 layers and an MX8
head on the same text: top-1 match at least 77%, against 80.1% measured.

```bash
pytest tests/test_runner.py -k "accuracy or simulator_matches_transformers"
```

This command built `tests/accuracy_text_qwen.json`. It needs `tokenizers` and an installed
velta (`pip install -e .`). Given `HuggingFaceTB/SmolLM-135M`, it rebuilds
`tests/accuracy_text.json` byte for byte:

```bash
python scripts/accuracy_ids.py tests/accuracy_text.json Qwen/Qwen3.5-0.8B > tests/accuracy_text_qwen.json
```

## 5. Multiple tiles (`velta.compile_mesh`)

`velta.compile_mesh(graph, n_tiles, shard, cfg=...)` splits a graph across 2 or 4
tiles. Mark each weight `"col"` (split output features) or `"row"` (split input
features), as in Megatron-LM. After each row-split projection, the compiler inserts a sum
all-reduce across tiles. It runs the bank-conflict check on every tile's program.
Graphs with state are not supported. For one tile, use `velta.compile_graph`.

`SimMeshBackend` runs each tile on its own `TileSim`. NumPy computes the all-reduce, and
its modeled cost goes into `res.noc_cycles`. `res.cycles` omits it, so compare
`cycles + noc_cycles` when judging speedup. `VerilatorMeshBackend` needs a commercial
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
be = velta.SimMeshBackend(n_tiles=4, dram_mb=32)
outs, res = cm.execute(be, {"x": rng.standard_normal((1, 128)).astype(np.float32)})
assert cm.bank_proof_verified and cm.num_allreduces == 1
assert res.tag == "[sim-mesh-4x]" and res.bank_conflicts == 0 and res.noc_cycles > 0
assert outs[y].shape == (1, 128)
```

## 6. Weights, co-simulation files, and the C/C++ runtime

- **Weight reader** (`velta/weights.py`, stdlib and NumPy only):
  `velta.SafetensorsStore.open(path)` reads single or sharded safetensors (BF16, FP16,
  FP32), one tensor at a time. `velta.resolve_model_path(repo_or_path)` finds a local path
  or a cached Hugging Face snapshot and honors `HF_HUB_CACHE` and `HF_HOME`.
- **Co-simulation files** (`velta/sim.py`): `velta.export_cosim_bundle(...)` writes
  `program.vbin`, `dram_init.bin`, `dram_golden.bin`, and `manifest.json`.
  `velta.verify_cosim_bundle(...)` re-runs them on `TileSim` and checks the simulator
  against its own golden output. See [isa.md](isa.md#6-co-simulation-bundle).
- **C/C++ runtime** (`velta/csrc/`): `velta.h` defines a C ABI (`velta_open`,
  `velta_write_dram`, `velta_read_dram`, `velta_execute`, `velta_close`) built as C++17
  `libvelta.so`. `velta.NativeBackend` compiles it with `g++` or `clang++` on first use
  and loads it with `ctypes`. It has three kinds:
  - `kind="sim"`: host memory plus a callback into `TileSim`. Works with this repo.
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
    out, res = ck.execute(be, {"x": x_arr})
assert res.tag == "[sim]" and res.bank_conflicts == 0
assert np.allclose(out["y"], -x_arr, atol=2e-2)
```

## 7. `velta verify`

`velta verify` builds and compiles a SwiGLU MLP with MX8 weights, runs it on `TileSim`
with `RTL_EXACT_CFG` (250 MHz), and compares the output to a float32 NumPy reference. It
needs only NumPy and prints `cos=0.999909 ... cycles=32334`. It exits non-zero if cosine
similarity is too low or if it finds a bank conflict.

The last digits of `cos` can differ across machines. With `numerics="rtl"`, `TileSim`
gives the same bytes on every machine for the same program and DRAM contents. But the
host builds those contents with NumPy, and BLAS sets the summation order of the reference.

## 8. Tests

The tests use pytest. Install it with the `dev` extra and run everything:

```bash
pip install -e '.[dev]'
pytest
```

With torch and both models, `pytest` takes about 5 minutes on a 20-core desktop and
`pytest -m "not slow"` about 50 seconds. Pytest skips a test that needs a missing optional
piece; it never passes it. The summary lists each skipped test, the reason, and the
command to fix it. Markers show what a test needs:

| Marker | Needs | How to get it |
| :--- | :--- | :--- |
| `torch` | PyTorch 2.9 or newer | `pip install -e '.[torch]'` |
| `hf` | model weights in the Hugging Face cache | `hf download`, as in the [README](../README.md#run-a-real-model) |
| `native` | a C++17 compiler (`g++` or `clang++`) | your system package manager |
| `slow` | nothing; the test takes more than about 5 seconds | |

The `hf` tests use `HuggingFaceTB/SmolLM-135M` and `Qwen/Qwen3.5-0.8B`. Tests that
compare against Hugging Face `transformers` also need `pip install -e '.[torch,hf]'`. The
Qwen3.5 comparison needs a `transformers` version with `qwen3_5`. In `tests/test_mesh.py`,
the SwiGLU and transformer block tests run with random weights, and run again with
SmolLM-135M weights when cached. Other multi-tile tests use random weights only.

Pick tests with `-m` and `-k`:

```bash
pytest -m "not slow"              # the fast set
pytest -m "not torch and not hf"  # NumPy only
pytest tests/test_mesh.py -k swiglu
```

`tests/test_docs.py` runs every Python example in the README, this guide, and
[isa.md](isa.md). When a `text` block follows an example, the example's output must
match it exactly.

CI (`.github/workflows/ci.yml`) runs the tests on Python 3.10 and 3.14, with NumPy only
and with CPU PyTorch, and once more from the sdist. CI has no model weights, so it skips the `hf`
tests. CI also runs `ruff check .` (rules in `pyproject.toml`) and prints the line count
of each module in `velta/` with `python scripts/sz.py`. It fails if `velta/` has more lines
than the `MAX_LINE_COUNT` ceiling in `ci.yml`.
