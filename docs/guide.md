# Velta guide

Every example runs on a CPU. Section 4 needs the SmolLM-135M weights (541 MB); its
accuracy subsection needs torch and transformers; section 6 needs `g++` or `clang++`. All
cycle counts come from `TileSim` with `RTL_EXACT_CFG` (250 MHz, 3.2 GB/s) unless stated
otherwise. See the [README](../README.md) for open versus commercial parts, and
[isa.md](isa.md) for the instruction set and timing configs.

## 1. PyTorch frontend (`velta.compile`, `torch.compile`)

Needs torch 2.9 or newer (`pip install -e '.[torch]'`); older versions are not supported.
`velta.compile(model, example_inputs, linear_fmt=...)` runs four steps:

1. Export the module with `torch.export` (`strict=False`).
2. Convert each ATen op to Velta's graph IR, one handler per op.
3. Quantize linear weights to `"mx4"`, `"mx8"`, or `"bf16"` (per weight via `fmt_overrides`).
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
`scaled_dot_product_attention` (no dropout; boolean masks must be constant, float masks
can be inputs), `avg_pool2d`, `max_pool2d`, `adaptive_avg_pool2d` to 1x1, activations
(`silu`, `gelu` in both forms, `sigmoid`, `tanh`, `relu`, `relu6`, `clamp`), elementwise
math, reductions (`sum`, `mean`, `amax`), and shape ops (`view`, `permute`, `cat`,
`split`, `slice`, and others). `_LOWERINGS` in `velta/torch_frontend.py` lists every op.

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
`permute`, `cat`. Helpers build `rmsnorm`, `layernorm`, `softmax`, `silu`, `gelu` (tanh
form), `rope`, `swiglu`, `sdpa`, and `conv2d`. Where you can omit a weight format, it
defaults to MX8 (`g.weight`, `velta.compile`, `velta.torch_backend`, `load_model`,
`velta run`); `g.conv2d` defaults to BF16. `k.gemm` (section 3) and `velta.isa.gemm` read
packed weights and require `fmt`.

The compiler runs three passes. Pass 1 quantizes weights and removes dead nodes. Pass 2
places tensors in the 8 SRAM banks. When SRAM fills, it spills the tensor whose next use
is furthest away (Belady's rule) to DRAM. Pass 3 emits instructions. It splits large
GEMMs along K and N, and loads the next weight tile into another bank while computing. The
bank-conflict check runs last.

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

A program compiles for one `TileConfig`. `CompiledGraph.execute`, `CompiledKernel.execute`,
`CompiledMesh.execute`, `load_model(cfg=, backend=)`, and `velta.compile(backend=)` raise
`ValueError` if the backend config differs. Example on the `velta verify` graph, matching
and then `KINTEX7_480T_CFG`:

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

`@velta.kernel` compiles a Python function to Velta instructions. Declare DRAM args
(`k.arg`) and SRAM buffers (`k.sram`), then emit loads, stores, and compute. Build time
checks bounds, banks, dtypes, and bank conflicts. It defaults to `RTL_EXACT_CFG` (pass
`ck.cfg` to the backend). `ck.execute(backend, inputs)` takes NumPy arrays,
`velta.quantize` results for `fmt` args, or raw bytes. Single MX4 linear layer:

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

A tile has 8 SRAM banks (0 to 7) and 4 DMA slots (0 to 3). To overlap DMA with compute,
load into a bank compute does not read or write. `with k.loop(count):` emits a hardware
`LOOP` (zero cycles in `TileSim`; up to 4 nested):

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

Note that `TileSim` does not catch missing `WAIT`s, and the bank-conflict check does not
compare two DMAs ([isa.md section 1](isa.md#1-tile), [section 5](isa.md#5-simulator-semantics)).

## 4. LLM runner (`velta.load_model`, `velta run`)

`velta.load_model(model_id, ...)` reads safetensors from a local path or the Hugging Face
cache, compiles each layer and the output head once into one shared simulated DRAM, and
runs one token per `step()`. `set_pos(pos)` patches KV cache write DMA addresses in place
instead of recompiling.

Attention cost follows position, not `max_ctx`. For each attention layer, `load_model`
compiles programs for 16, 32, 64, and so on cache slots up to `max_ctx` via
`compile_graph(..., share=cg)`, sharing the weights and KV cache in DRAM. `step()` runs
the shortest program holding the position (rounded up to a power of two or `max_ctx`).
Simulated cycles for one SmolLM-135M layer (MX8, `RTL_EXACT_CFG`, 250 MHz):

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

Positions 0 to 15 run the 16-slot program, 16 to 31 the 32-slot one, and so on; from 512
slots on, attention no longer fits in SRAM, so each slot costs more. Tested models (batch
size 1): `HuggingFaceTB/SmolLM-135M` (30 Llama-style layers) and `Qwen/Qwen3.5-0.8B` (18
GatedDeltaNet linear-attention and 6 attention layers). `load_model` defaults to
`RTL_EXACT_CFG`; pass `cfg=` to pick another:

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

`velta run` runs the full model from the CLI (defaults to `RTL_EXACT_CFG`; use
`--cfg kintex7` for the other config). Text prompts need `tokenizers`
(`pip install tokenizers`); `--token-ids` does not:

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 8
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 --fmt mx4
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 --cfg kintex7
```

The output prints the config and clock and marks `tok/s` as simulated. All 13 positions in
a 5-prompt, 8-generated run fit in the 16-slot attention programs, so `--max-ctx` (default
128) hardly changes it. SmolLM-135M MX8 on `RTL_EXACT_CFG` (250 MHz) gives 16.92 tok/s at
`--max-ctx 16`, and 16.91 at 128 and 1024 (swap `--max-ctx 16` for `--max-ctx 1024`):

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 \
    --max-ctx 16
```

Host work is not counted ([README](../README.md#simulated-performance)).
`--backend verilator` and `--backend fpga` need commercial binaries or a bitstream.
`--backend fpga` also needs `--ctrl-path` and `--dram-path`. It reads board cycle
counters and labels `tok/s` with the assumed clock, such as
`tok/s at 250 MHz, from cycle counters`. If the model is not cached, `velta run` prints
the `hf download` command and exits with status 2.

### Check accuracy against transformers

`velta accuracy` runs float32 Hugging Face `transformers` on a CPU twice on a JSON
token-ID file. The first run uses the original weights. The second unties the output head
from the embedding and sets each linear weight to Velta's quantized value, as `load_model`
does. It scores the text in windows of 1,024 tokens with no overlap, and each window starts
with an empty context. It prints perplexity, top-1 match (share of positions matching the
float32 top token), and mean KL divergence from float32 in nats. It also prints bits per
weight for the layers and output head; the embedding runs on the host in float32. Needs
`pip install -e '.[torch,hf]'` ([README](../README.md#accuracy) shows a CPU-only torch
install for Linux).

Tested: SmolLM-135M (`tests/accuracy_text.json`) and Qwen3.5-0.8B
(`tests/accuracy_text_qwen.json`; needs `transformers` with Qwen3.5, tested with 5.27.1).
The [README](../README.md#accuracy) has both result tables. Why `--fmt mx4` keeps the
output head at MX8 by default:

- **SmolLM-135M:** the output head (49,152 x 576, shared with embedding) is the most
  sensitive weight. With bf16 layers and an MX4 head (`--fmt bf16 --head-fmt mx4`),
  perplexity is 18.78, worse than MX4 in all 30 layers with an MX8 head (16.58). The
  checkpoint is bf16, so bf16 layers lose nothing. So `load_model` and `velta run` keep the head at
  MX8 with `fmt="mx4"` (`--fmt mx4`) unless you pass `head_fmt="mx4"` (`--head-fmt mx4`).
- **Qwen3.5-0.8B:** the output head (248,320 x 1,024, shared with embedding) holds 34% of
  linear weights. GatedDeltaNet keeps small `in_proj_a` and `in_proj_b` weights in bf16
  (as `load_model` does), so MX8 is 8.26 bits/weight, not 8.25. Here the head is not the
  main cost: bf16 layers with an MX4 head give perplexity 12.04
  (`--fmt bf16 --head-fmt mx4`). The MX8 head lowers perplexity from 13.77 to 13.35 and
  raises top-1 match from 80.1% to 83.3%, for 1.35 more bits/weight.

The tables use `transformers` because it runs in seconds, though it skips `TileSim` and
does not round activations to bf16. `--check-sim N` also runs the first N tokens on
`TileSim` (`RTL_EXACT_CFG`) with the same weights and prints mean logit cosine similarity
and top-1 agreement. On SmolLM-135M (first 64 tokens, MX8, `RTL_EXACT_CFG`), mean cosine
is 0.9999 and top-1 matches at 63 of 64 positions (about 1 minute on a desktop CPU):

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --check-sim 64
```

```text
fp32, 7494 tokens: perplexity 12.77
mx8 layers, mx8 head, 8.25 bits/weight: perplexity 12.84 | top-1 match 96.0% | KL 0.0048
TileSim, first 64 tokens: mean logit cosine 0.9999 | same top-1 at 63 of 64 positions
```

On Qwen3.5-0.8B (first 16 tokens, MX4 layers with MX8 head, `RTL_EXACT_CFG`), mean logit
cosine is 1.0000 to four places and top-1 matches at 15 of 16 positions (MX8: 16 of 16).
That takes about 4 minutes on a desktop CPU, or about 2.5 minutes without
`--check-sim 16`. The command is in the [README](../README.md#accuracy).

`tests/test_runner.py` checks regression bounds. On 64 SmolLM-135M MX8 tokens
(`simulator_matches_transformers`), mean cosine must be at least 0.999 and top-1 at least
90%. For MX8 on the whole text, perplexity must be at most 1.02x float32 and top-1 at
least 94%, about 2 points below measured. A slow test checks Qwen3.5-0.8B (MX4 layers,
MX8 head) for top-1 at least 81%, against 83.3% measured. The bounds catch regressions. They are not a general accuracy claim.

```bash
pytest tests/test_runner.py -k "accuracy or simulator_matches_transformers"
```

The token-id files come from `scripts/accuracy_ids.py` (needs `tokenizers` and
`pip install -e .`). The first command checks that it rebuilds `tests/accuracy_text.json`
from `tests/accuracy_text.txt` byte for byte; the second writes the Qwen file:

```bash
python scripts/accuracy_ids.py tests/accuracy_text.txt HuggingFaceTB/SmolLM-135M | cmp - tests/accuracy_text.json
python scripts/accuracy_ids.py tests/accuracy_text.txt Qwen/Qwen3.5-0.8B > tests/accuracy_text_qwen.json
```

### Round MX4 weights with GPTQ

`velta gptq MODEL CALIB_TEXT OUT_DIR` writes a copy of a model whose layer weights are
already MX4 values. Instead of rounding each weight to the nearest FP4 value, it uses GPTQ
([Frantar et al. 2022](https://arxiv.org/abs/2210.17323)): it rounds one input column at
a time and moves the rounding error onto the columns not yet rounded, weighted by how the
layer's inputs on the calibration text correlate. Run the copy with `--fmt mx4` as usual.
`load_model` and `velta accuracy` read it unchanged. Each 32-weight block is rounded at the
scale plain MX4 picks, and quantizing the copy returns the same values bit for bit. For
0.39% of Qwen3.5-0.8B blocks it picks a smaller scale, because GPTQ lowered the block's
largest weight.

- **Recipe (fixed):** the first 262,144 tokens of `CALIB_TEXT` as 512 sequences of 512
  tokens, in float32 `transformers` (measured with 5.27.1), on CUDA if there is a GPU.
  Layers go in order, each calibrated on the inputs that the already rounded layers
  produce. Damping is 1% of the mean Hessian diagonal; columns go in their natural order.
- **Left alone:** the embedding, the output head, and the bf16 GatedDeltaNet `in_proj_a`
  and `in_proj_b`. `OUT_DIR` gets the top-level files of the model directory, not its
  subdirectories. Safetensors files keep their file names, tensor names and dtypes, and their
  metadata becomes `{"format": "pt"}`. If a dtype cannot hold the MX4 values exactly
  (float16, for small scales), the command fails. It writes `OUT_DIR.tmp` and renames it
  when complete; a failed run removes it.
- **Time:** 129 to 150 s for SmolLM-135M and 396 s for Qwen3.5-0.8B with an RTX 3090.
  Without a GPU it takes much longer, because the model reruns up to each layer.

The README table used 262,144 tokens of WikiText-2 test, CNN/DailyMail validation and
UltraChat test_sft (not in this repo; no 8-word overlap with `tests/accuracy_text.txt`).
In an earlier run of the same algorithm (a float32 PyTorch script before this command), a
smaller calibration text (98,304 tokens of the same three sources) closed 45% of the gap
on SmolLM-135M and 46% on Qwen3.5-0.8B. The measured runs used an RTX 3090 and
`transformers` 5.27.1. Another device or `transformers` version gives slightly different
Hessians, so a few weights may round differently (SmolLM-135M with 5.1.0: 14.69, not
14.67). Score the copy against the original float32 model with `--ref`, or the top-1
match and KL compare it with itself:

```bash
velta gptq HuggingFaceTB/SmolLM-135M calib.txt smollm-gptq
velta accuracy smollm-gptq tests/accuracy_text.json --fmt mx4 --ref HuggingFaceTB/SmolLM-135M
```

```text
wrote smollm-gptq: 210 linear weights rounded to MX4 by GPTQ; run it with --fmt mx4
fp32, 7494 tokens: perplexity 12.77
mx4 layers, mx8 head, 5.09 bits/weight: perplexity 14.67 | top-1 match 81.0% | KL 0.1510
```

## 5. Multiple tiles (`velta.compile_mesh`)

`velta.compile_mesh(graph, n_tiles, shard, cfg=...)` splits a stateless graph across 2 or
4 tiles (for one tile, use `velta.compile_graph`). Mark each weight `"col"` (split output
features) or `"row"` (split input features), as in Megatron-LM; each row-split projection
adds a sum all-reduce, and every tile gets the bank-conflict check. `SimMeshBackend` runs
each tile on its own `TileSim` and computes the all-reduce in NumPy; its modeled cost goes
into `res.noc_cycles` (omitted from `res.cycles`, so compare `cycles + noc_cycles`).
`VerilatorMeshBackend` needs a commercial Verilator binary.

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
- **Co-simulation files** (`velta/sim.py`): `velta.export_cosim_bundle(...)` and
  `velta.verify_cosim_bundle(...)` write and replay simulator bundles; replaying checks the simulator against itself, not the
  RTL ([isa.md section 6](isa.md#6-co-simulation-bundle)).
- **C/C++ runtime** (`velta/csrc/`): `velta.h` defines a C ABI (`velta_open`,
  `velta_write_dram`, `velta_read_dram`, `velta_execute`, `velta_close`) built as C++17
  `libvelta.so`. `velta.NativeBackend` builds it with `g++` or `clang++` on first use and
  loads it via `ctypes`:
  - `kind="sim"`: host memory plus a `TileSim` callback (works with this repo).
  - `kind="verilator"`: out-of-process Verilator binary over AXI4; needs commercial
    binary (`verilator_bin=...` or `VELTA_VERILATOR_BIN`).
  - `kind="mmio"`: maps FPGA AXI4-Lite registers and DRAM via `/dev/uio*`, `/dev/mem`, or
    `/dev/xdma*`; needs commercial bitstream on a board.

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

`velta verify` runs the SwiGLU MLP check from [Quickstart](../README.md#quickstart) using
only NumPy. It exits non-zero if cosine similarity is too low or if it finds a bank
conflict. The last digits of `cos` can differ across machines. With `numerics="rtl"`,
`TileSim` gives the same bytes on every machine for the same program and DRAM contents.
But the host builds those contents with NumPy, and BLAS sets the reference summation order.

## 8. Tests

Install with `pip install -e '.[dev]'` and run `pytest` (commands in
[README](../README.md#tests)). With torch and both models, `pytest` takes about 5 minutes
on a 20-core desktop and `pytest -m "not slow"` under a minute. Pytest skips tests
missing optional pieces (never passes them) and lists the reason and install command:

| Marker | Needs | How to get it |
| :--- | :--- | :--- |
| `torch` | PyTorch 2.9 or newer | `pip install -e '.[torch]'` |
| `hf` | model weights in the Hugging Face cache | `hf download`, as in the [README](../README.md#run-a-real-model) |
| `native` | a C++17 compiler (`g++` or `clang++`) | your system package manager |
| `slow` | nothing; the test takes more than about 5 seconds | |

The `hf` tests use `HuggingFaceTB/SmolLM-135M` and `Qwen/Qwen3.5-0.8B`. Comparisons
against `transformers` also need `pip install -e '.[torch,hf]'` (and a version with
`qwen3_5` for Qwen3.5). In `tests/test_mesh.py`, the SwiGLU and transformer block tests
run with random weights, and again with cached SmolLM-135M weights; other multi-tile tests
use random weights only. Pick tests with `-m` and `-k`:

```bash
pytest -m "not slow"              # the fast set
pytest -m "not torch and not hf"  # NumPy only
pytest tests/test_mesh.py -k swiglu
```

`tests/test_docs.py` runs every Python example in the README, this guide, and
[isa.md](isa.md) and checks any following `text` block for an exact stdout match. CI
(`.github/workflows/ci.yml`) runs tests on Python 3.10 and 3.14 with NumPy only, with CPU
PyTorch, and from the sdist. It skips `hf` tests because CI has no weights. CI also runs
`ruff check .` (rules in `pyproject.toml`), checks `velta/csrc/` with `clang-format` (rules
in `.clang-format`), and fails if `velta/` exceeds `MAX_LINE_COUNT` in `ci.yml`
(`python scripts/sz.py`).
