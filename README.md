# Velta

Velta is a compiler, simulator, and runtime for an AI accelerator that exists only in
simulation. Its hardware design (the RTL) is commercial and not in this repo.
It compiles PyTorch modules, NumPy graphs, and hand-written kernels into programs for an
instruction set with 8 opcodes and 128-bit instructions. A cycle-level simulator in Python
and NumPy runs those programs.

## What is in this repo, and what is not

Open source, in this repo (AGPL-3.0-or-later):

- the compiler: graph IR, SRAM allocator, code generator, and a bank-conflict check
- `TileSim`, the functional and cycle-level simulator, with two timing configs
- a PyTorch frontend (`velta.compile`, built on `torch.export`)
- `@velta.kernel`, a small Python DSL for writing kernels by hand
- an LLM runner for SmolLM-135M and Qwen3.5-0.8B
- a tensor-parallel compiler and simulator for 2 or 4 tiles (a tile is one accelerator core)
- `libvelta`, a C/C++ host runtime, and a safetensors weight reader

Commercial, not in this repo:

- the accelerator RTL (Verilog)
- FPGA bitstreams and build scripts
- Verilator co-simulation binaries

These backends need commercial binaries or a bitstream, so they do not work with this
repo alone: `VerilatorAXIBackend`, `VerilatorMeshBackend`, `FPGAMmioBackend`,
`NativeBackend(kind="verilator")`, `NativeBackend(kind="mmio")`, and
`velta run --backend verilator` or `--backend fpga`. Everything else runs on a CPU.
`NativeBackend(kind="sim")` also needs a C++17 compiler (`g++` or `clang++`). Every
performance number below comes from the simulator.

## Quickstart

Needs Python 3.10 or newer and NumPy 1.24 or newer. Velta is not on PyPI, so install it
from source:

```bash
git clone https://github.com/0xalkinun/velta && cd velta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
velta --version
velta verify
```

Expected output:

```text
velta 0.2.0 (ISA v0.2)
verify mlp [sim]: cos=0.999909 bank_proof=True conflicts=0 cycles=32334
```

`velta verify` builds and compiles a SwiGLU MLP (input 2x128, hidden 256) with MX8
weights. It runs the program on `TileSim` with `RTL_EXACT_CFG` and compares the output to
a float32 NumPy reference. `cos` is the cosine similarity to that reference.
`bank_proof=True` means the compiler's bank-conflict check passed. `cycles` is the
simulated cycle count: 32,334 cycles, or about 129 µs at 250 MHz. The last digits of `cos`
can vary across machines. With `numerics="rtl"`, `TileSim` gives the same bytes on every
machine for the same program and DRAM contents, but the host quantizes the weights and
computes the reference with NumPy and BLAS.

Terms used everywhere:

- **MX4 and MX8** follow the idea of [OCP Microscaling (MX)][ocp-mx]: each block of 32
  values shares one 8-bit power-of-two scale. MX4 stores 4-bit floats (FP4 E2M1), 4.25
  bits per value. MX8 stores 8-bit integers in [-127, 127], 8.25 bits per value. The byte
  layout is Velta's own. Do not expect it to match other MX implementations
  ([details](docs/isa.md#2-number-formats)).
- **Bank conflict.** On-chip SRAM has 8 banks. Here a bank conflict means the DMA engine
  and a compute engine use the same bank at once. The compiler checks that this cannot
  happen between `WAIT` instructions, which stall until earlier DMA or compute work ends.
- **`RTL_EXACT_CFG`** is the timing config whose compute cycles are fitted to the
  commercial RTL (250 MHz). It computes with `numerics="rtl"`, which models the RTL
  arithmetic bit for bit.

[ocp-mx]: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

## Run a real model

Download SmolLM-135M (541 MB) into the Hugging Face cache. `hf` comes from
`pip install huggingface_hub` or `pip install -e '.[hf]'`.

```bash
hf download HuggingFaceTB/SmolLM-135M --include "*.json" --include "*.safetensors"
```

Run it with token IDs. This needs only NumPy:

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8
```

```text
tokens: [504, 3575, 282, 4649, 314] -> [7042, 28, 260, 3575, 282, 4649, 314, 7042]
cfg: RTL_EXACT_CFG 250 MHz 3.2 GB/s
run HuggingFaceTB/SmolLM-135M [sim] (mx8, head mx8, 30L): 16.91 tok/s simulated | 14,782,230 cyc/tok | avg DRAM 2.36 GB/s | bank_proof=True | bank_conflicts=0
```

For a text prompt, install `tokenizers` (`pip install tokenizers`):

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 8
```

```text
The capital of France is Paris, the capital of France is Paris
```

It then prints the same `cfg:` and `run` lines as above.

Velta compiles each of the 30 layers and the output head into its own program. Each
token runs these 31 programs on `TileSim`. The host runs the embedding lookup and argmax
in NumPy. Tokens pass through the model one at a time, including the prompt. `tok/s` is
the clock rate divided by the average simulated cycles per token. `avg DRAM` is the DRAM
bytes read and written per second of simulated time.

An attention layer has one program per cache length: 16, 32, 64, and so on up to
`--max-ctx` slots. All of them use the layer's weights and KV cache in the same DRAM.
Each token runs the shortest one that holds its position, so attention reads only the
slots up to the position, rounded up to a power of two, or to `--max-ctx`.

Qwen3.5-0.8B also works. It has 18 GatedDeltaNet layers (linear attention with a
fixed-size state) and 6 attention layers, so each token runs 25 programs. The download is
about 1.8 GB. A run takes about 70 seconds on a desktop CPU:

```bash
hf download Qwen/Qwen3.5-0.8B --include "*.json" --include "*.safetensors"
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8
```

These two are the only models tested.

### Accuracy

This table is for SmolLM-135M on a 519-token English text, `tests/accuracy_text.json`.
The text is one genre, and the top-1 match has a standard error of about 1 point for MX8
and 2 points for MX4. So the table is a regression check, not a general accuracy claim.
Tool: float32 Hugging Face `transformers` on a CPU, with each linear weight set to the
value Velta stores after quantizing it. Top-1 match is the share of positions where the
top token equals the float32 top token. KL is the mean KL divergence from the float32
next-token distribution, in nats. Bits per weight count the layers and the output head.
The embedding lookup runs on the host in float32.

| Weights | Bits per weight | Perplexity | Top-1 match | KL |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 9.99 | 100% | 0 |
| MX8 | 8.25 | 10.02 | 95.6% | 0.0059 |
| MX4 layers, MX8 head (the default for MX4) | 5.09 | 12.94 | 77.1% | 0.2275 |
| MX4 layers, MX4 head | 4.25 | 18.44 | 52.0% | 0.6394 |

MX4 costs real accuracy. In SmolLM-135M, the output head (49,152 x 576, shared with the
embedding) is the most sensitive weight. With bf16 layers and an MX4 head, perplexity is
14.02. That is worse than MX4 in all 30 layers with an MX8 head. (The checkpoint is bf16,
so bf16 layers lose nothing. Reproduce with `--fmt bf16 --head-fmt mx4`.) So with
`--fmt mx4`, `velta run` and `load_model` keep the head at MX8. Pass `--head-fmt mx4`
(`head_fmt="mx4"`) to quantize the head to MX4 too.

`velta accuracy` needs `pip install -e '.[torch,hf]'`. On Linux, the default torch wheel
includes CUDA and is several GB. Optional, on Linux, for CPU-only torch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[torch,hf]'
```

This command prints two lines, float32 and MX4. Use `--fmt mx8`, or add `--head-fmt mx4`,
for the other rows:

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --fmt mx4
```

```text
fp32, 519 tokens: perplexity 9.99
mx4 layers, mx8 head, 5.09 bits/weight: perplexity 12.94 | top-1 match 77.1% | KL 0.2275
```

The table comes from `transformers` because it runs the whole text in seconds. `TileSim`
agrees with it. On the first 64 tokens of the text, with MX8 and `RTL_EXACT_CFG`, the mean
cosine similarity of the logits is 0.9999, and the top token matches at 64 of 64
positions. `--check-sim 64` runs those tokens on `TileSim` and adds the `TileSim` line
below. It takes about 40 seconds on a desktop CPU.

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --check-sim 64
```

```text
fp32, 519 tokens: perplexity 9.99
mx8 layers, mx8 head, 8.25 bits/weight: perplexity 10.02 | top-1 match 95.6% | KL 0.0059
TileSim, first 64 tokens: mean logit cosine 0.9999 | same top-1 at 64 of 64 positions
```

`pytest tests/test_runner.py -k simulator_matches_transformers` checks the same tokens.

This table is for Qwen3.5-0.8B on the same text, as 512 Qwen token ids in
`tests/accuracy_text_qwen.json`. The tool and the caveats are the same: one genre of
text, and a top-1 standard error of about 0.6 points for MX8 and 2 points for MX4. The
output head (248,320 x 1,024, shared with the embedding) holds 34% of the linear weights.
The GatedDeltaNet layers keep their small `in_proj_a` and `in_proj_b` weights in bf16,
as `load_model` does. So MX8 comes to 8.26 bits per weight, not 8.25.

| Weights | Bits per weight | Perplexity | Top-1 match | KL |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 9.88 | 100% | 0 |
| MX8 | 8.26 | 9.94 | 98.0% | 0.0009 |
| MX4 layers, MX8 head (the default for MX4) | 5.61 | 11.61 | 80.1% | 0.1239 |
| MX4 layers, MX4 head | 4.26 | 11.97 | 76.2% | 0.1618 |

MX4 costs Qwen3.5-0.8B less than SmolLM-135M, but it still costs accuracy. With MX4 in
the layers and the head, perplexity rises 21% (SmolLM-135M: 85%). With the default MX8
head, it rises 18% (SmolLM-135M: 30%). The top token differs from float32 at 20% to 24%
of positions. Here the head is not the main cost: bf16 layers with an MX4 head give
perplexity 10.21 (`--fmt bf16 --head-fmt mx4`). The MX8 head lowers perplexity from 11.97
to 11.61 and raises top-1 match from 76.2% to 80.1%, for 1.35 more bits per weight.

This needs a `transformers` release with Qwen3.5 (tested with 5.27.1).
The command below prints the MX4 row, then runs the first 16 tokens on `TileSim`. With MX4
layers, an MX8 head, and `RTL_EXACT_CFG`, the mean cosine similarity of the logits is
1.0000 to four places, and the top token matches at 16 of 16 positions. MX8 gives the
same. It takes about 2.5 minutes on a desktop CPU. Without `--check-sim 16`, it takes
about 20 seconds. Use `--fmt mx8`, or add `--head-fmt mx4`, for the other rows.

```bash
velta accuracy Qwen/Qwen3.5-0.8B tests/accuracy_text_qwen.json --fmt mx4 --check-sim 16
```

```text
fp32, 512 tokens: perplexity 9.88
mx4 layers, mx8 head, 5.61 bits/weight: perplexity 11.61 | top-1 match 80.1% | KL 0.1239
TileSim, first 16 tokens: mean logit cosine 1.0000 | same top-1 at 16 of 16 positions
```

This command made `tests/accuracy_text_qwen.json`. It needs `tokenizers` and an installed
velta (`pip install -e .`). Given `HuggingFaceTB/SmolLM-135M`, it rebuilds
`tests/accuracy_text.json` byte for byte.

```bash
python scripts/accuracy_ids.py tests/accuracy_text.json Qwen/Qwen3.5-0.8B > tests/accuracy_text_qwen.json
```

## Compile a PyTorch module

Needs `pip install -e '.[torch]'` (torch 2.9 or newer). For CPU-only torch, see
[Accuracy](#accuracy).

```python
import torch
import torch.nn as nn
import velta

model = nn.Sequential(
    nn.Linear(64, 128, bias=False), nn.SiLU(), nn.Linear(128, 64, bias=False)
).eval()
x = torch.randn(4, 64)
vm = velta.compile(model, x, linear_fmt="mx8")
y = vm(x)
assert vm.bank_proof.verified and vm.last_result.bank_conflicts == 0
assert torch.nn.functional.cosine_similarity(y.flatten(), model(x).flatten(), dim=0) > 0.999
```

The frontend handles common layers (linear, conv2d, norms, softmax, attention, and
elementwise math). Unknown ops, and the unsupported arguments in Known limitations, raise
`NotImplementedError` at compile time. Known limitations also lists the cases we know of
that compile but differ from PyTorch.

For hand-written kernels with `@velta.kernel`, see
[guide section 3](docs/guide.md#3-hand-written-kernels-veltakernel). The
[guide](docs/guide.md) also covers graph IR, stateful modules, multi-tile, and the C++
runtime.

## Simulated performance

Tool: `TileSim`, simulated cycles. No numbers here come from silicon or an FPGA.
Workload: 5 prompt tokens, then 8 generated tokens, batch 1, `--max-ctx 128` (the
default). All 13 positions fit in the 16-slot attention programs, so `--max-ctx` hardly
changes the result. For SmolLM-135M MX8 on `RTL_EXACT_CFG`, it gives 16.92 tok/s at
`--max-ctx 16` and 16.91 at 1024. Longer sequences cost more cycles per token
([guide](docs/guide.md#4-llm-runner-veltaload_model-velta-run)). Host work is not
counted: embedding, RoPE and mask setup, moving activations between per-layer programs,
and argmax.

| Config | Clock | DRAM bandwidth | Timing model | SmolLM-135M MX8 | SmolLM-135M MX4, MX8 head | Qwen3.5-0.8B MX8 | Flag |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `RTL_EXACT_CFG` | 250 MHz | 3.2 GB/s | compute fitted to the RTL | 16.91 tok/s | 24.28 tok/s | 1.39 tok/s | `--cfg rtl` |
| `KINTEX7_480T_CFG` | 200 MHz | 12.8 GB/s | idealized | 81.24 tok/s | 112.39 tok/s | 9.67 tok/s | `--cfg kintex7` |

Commands to reproduce the table. Swap `--fmt` and `--cfg` for other cells, and add
`--max-ctx 16` or `--max-ctx 1024` for the context numbers:

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 \
    --fmt mx8 --cfg rtl
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 \
    --fmt mx8 --cfg rtl
```

How to read this table:

- `RTL_EXACT_CFG` is the only config with compute cycle formulas fitted to the RTL. It
  models the commercial RTL: 128-bit AXI memory bus, 8 vector lanes, and 1 MB SRAM. DMA
  uses the same bandwidth formula as the other config. No fit error is published. You
  cannot check the fit with this repo alone.
- `KINTEX7_480T_CFG` uses an idealized cost model. A GEMM takes 8 + ceil(M·N·K / 128)
  cycles. Every vector instruction takes 4 + ceil(n / 32) cycles whatever the op. For
  example, `exp2` over 1,024 values takes 7,168 cycles on `RTL_EXACT_CFG` and 36 on
  `KINTEX7_480T_CFG` ([how to check](docs/isa.md#4-timing-configs)).
- `KINTEX7_480T_CFG` is also a what-if. It has 32 vector lanes and the idealized timing
  model, while the RTL has 8. It does not predict the RTL on a Kintex-7 board.

## Known limitations

- **Simulated only.** No chip exists. The FPGA and Verilator paths need commercial files.
- **MX4 costs accuracy.** On SmolLM-135M, MX4 layers with an MX8 head raise perplexity
  from 9.99 to 12.94. The top token matches float32 at 77.1% of positions. On
  Qwen3.5-0.8B, they raise it from 9.88 to 11.61, with 80.1% top-1 match. Both use one
  text ([Accuracy](#accuracy) has the commands). Velta rounds each weight to the nearest
  FP4 value at its block's scale. It has no GPTQ or other calibration.
- **Bit-exact to the RTL only with `numerics="rtl"`.** Commercial co-simulation checks
  every output at 0 ULP. You cannot run that check with this repo alone. The RTL
  arithmetic is not IEEE-754: it flushes subnormals, mostly treats NaN as Inf, and rounds
  GEMM products down as it aligns them ([details](docs/isa.md#5-simulator-semantics)).
  This model is slower than NumPy float32. `KINTEX7_480T_CFG` uses NumPy float32
  (`numerics="fast"`), whose last bits can differ across machines. `verify_cosim_bundle`
  checks only that the simulator reproduces its own output.
- **The bank-conflict check is narrow.** It catches DMA and compute instructions that may
  touch the same SRAM bank between `WAIT`s. It does not check two DMAs against each
  other, or check the order of DRAM reads and writes.
- **The simulator does not catch missing `WAIT`s.** It applies each instruction's data
  effect on issue and tracks timing separately.
- **PyTorch frontend gaps.** These raise `NotImplementedError` at compile time: `div`
  with a `rounding_mode` or by a literal 0, `addmm` with `beta` or `alpha` other than 1,
  `layer_norm` or `rms_norm` over more than the last dim, conv with a string `padding`
  such as `"same"`, `repeat_interleave` with a tensor of repeats, `batch_norm` in
  training mode, casts to fp16 or float64, and `dtype=torch.float16` in `sum`, `mean`,
  or `softmax`. The mean and rstd outputs of the native norm ops and the indices from
  `max_pool2d_with_indices` also raise, but only if the graph uses them.
- **PyTorch frontend differences that do not raise.** Float user inputs are rounded to
  bf16, whatever their dtype (fp32, fp16, or float64). `dtype=torch.float64` in `sum`,
  `mean`, or `softmax` computes in fp32. `sqrt(x)` and `pow(x, 0.5)` of a negative `x`
  give a large negative number, not NaN. Exact `gelu` computes erf with the Abramowitz
  and Stegun 7.1.26 polynomial.
- **Multi-tile cycle counts leave out the all-reduce.** `SimMeshBackend` reports
  all-reduce cost in `noc_cycles`, not in `cycles`.

## Tests

```bash
pip install -e '.[dev]'
pytest                # everything your setup can run
pytest -m "not slow"  # skip the tests that take more than about 5 seconds each
ruff check .          # lint; the rules are in pyproject.toml
```

With torch and both models, `pytest` takes about 5 minutes on a 20-core desktop and
`pytest -m "not slow"` about 50 seconds. Pytest skips tests that need PyTorch, cached model
weights, or a C++ compiler when those are missing, and lists them with what to install.
See [guide section 8](docs/guide.md#8-tests).

## Layout

| Path | What it holds |
| :--- | :--- |
| `velta/isa.py` | Instruction set: encode and decode |
| `velta/quant.py` | MX4, MX8, BF16 packing |
| `velta/ir.py` | Graph IR (10 ops) and helpers such as `rmsnorm`, `sdpa`, `conv2d` |
| `velta/compiler.py` | Compiler and bank-conflict check |
| `velta/sim.py` | `TileSim` and the two timing configs |
| `velta/numerics.py` | Bit-exact model of the RTL arithmetic |
| `velta/torch_frontend.py` | PyTorch frontend |
| `velta/dsl.py` | `@velta.kernel` DSL |
| `velta/runner.py` | LLM runner |
| `velta/mesh.py` | Multi-tile compiler and backends |
| `velta/runtime.py`, `velta/native.py` | Backends and the `ctypes` bridge to `libvelta` |
| `velta/weights.py` | safetensors reader, Hugging Face cache lookup |
| `velta/helpers.py` | Small helpers shared by the modules above |
| `velta/csrc/` | `libvelta` C/C++ runtime |
| `velta/__main__.py` | `velta` command line |
| `scripts/sz.py` | Prints the line count of each module; CI fails over a set ceiling |
| `scripts/accuracy_ids.py` | Builds the token id files for `velta accuracy` |
| `tests/` | pytest tests and the accuracy token id files |
| `docs/guide.md` | Guide: IR, kernels, PyTorch, LLM runner, multi-tile, C++ runtime, tests |
| `docs/isa.md` | ISA and memory model |
| `.github/workflows/ci.yml` | CI: lint, line count, and tests |

## License

Velta is dual licensed.

- **AGPL-3.0-or-later** ([LICENSE](LICENSE)). You may use, change, and sell software
  built on Velta, including for commercial work. If you distribute it, or run a modified
  version that people use over a network, you must offer them the complete source code
  under the AGPL.
- **Commercial license.** For use without the AGPL terms, or to license the RTL, FPGA,
  or Verilator models, write to [hello@veltacompute.com](mailto:hello@veltacompute.com).

Contributions are accepted under the [Contributor License Agreement](CLA.md).
