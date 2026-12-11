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

Attention layers run the shortest compiled program that holds the current position,
rather than all `--max-ctx` slots
([guide section 4](docs/guide.md#4-llm-runner-veltaload_model-velta-run)).

Qwen3.5-0.8B also works. It has 18 GatedDeltaNet layers (linear attention with a
fixed-size state) and 6 attention layers, so each token runs 25 programs. The download is
about 1.8 GB. A run takes about 70 seconds on a desktop CPU:

```bash
hf download Qwen/Qwen3.5-0.8B --include "*.json" --include "*.safetensors"
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8
```

These two are the only models tested.

### Accuracy

Tool: float32 Hugging Face `transformers` on a CPU, with each linear weight set to the
value Velta stores after quantizing it. This table is for SmolLM-135M on a 519-token
English text (`tests/accuracy_text.json`). The text is one genre, and top-1 match has a
standard error of about 1 point for MX8 and 2 points for MX4. So this is a regression
check, not a general accuracy claim. See
[guide section 4](docs/guide.md#check-accuracy-against-transformers) for the method,
`TileSim` cross-checks, and how the token-id files are built.

| Weights | Bits per weight | Perplexity | Top-1 match | KL |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 9.99 | 100% | 0 |
| MX8 | 8.25 | 10.02 | 95.6% | 0.0059 |
| MX4 layers, MX8 head (the default for MX4) | 5.09 | 12.94 | 77.1% | 0.2275 |
| MX4 layers, MX4 head | 4.25 | 18.44 | 52.0% | 0.6394 |

MX4 costs real accuracy. With `--fmt mx4`, `velta run` and `load_model` keep the output
head at MX8; pass `--head-fmt mx4` (`head_fmt="mx4"`) to quantize it too. `velta accuracy`
needs `pip install -e '.[torch,hf]'`. This command prints float32 and MX4 (use `--fmt mx8`
or add `--head-fmt mx4` for the other rows):

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --fmt mx4
```

```text
fp32, 519 tokens: perplexity 9.99
mx4 layers, mx8 head, 5.09 bits/weight: perplexity 12.94 | top-1 match 77.1% | KL 0.2275
```

Qwen3.5-0.8B on the same text, as 512 Qwen token ids in `tests/accuracy_text_qwen.json`
(same tool and caveats; top-1 standard error about 0.6 points for MX8 and 2 points for
MX4):

| Weights | Bits per weight | Perplexity | Top-1 match | KL |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 9.88 | 100% | 0 |
| MX8 | 8.26 | 9.94 | 98.0% | 0.0009 |
| MX4 layers, MX8 head (the default for MX4) | 5.61 | 11.61 | 80.1% | 0.1239 |
| MX4 layers, MX4 head | 4.26 | 11.97 | 76.2% | 0.1618 |

MX4 costs Qwen3.5-0.8B less than SmolLM-135M, but perplexity still rises 21% with MX4
everywhere (SmolLM-135M: 85%) and 18% with the default MX8 head (SmolLM-135M: 30%). The
top token differs from float32 at 20% to 24% of positions. Needs a `transformers` release
with Qwen3.5 (tested with 5.27.1). Use `--fmt mx8` or `--head-fmt mx4` for the other
rows, or drop `--check-sim 16` to skip the `TileSim` (`RTL_EXACT_CFG`) cross-check:

```bash
velta accuracy Qwen/Qwen3.5-0.8B tests/accuracy_text_qwen.json --fmt mx4 --check-sim 16
```

```text
fp32, 512 tokens: perplexity 9.88
mx4 layers, mx8 head, 5.61 bits/weight: perplexity 11.61 | top-1 match 80.1% | KL 0.1239
TileSim, first 16 tokens: mean logit cosine 1.0000 | same top-1 at 16 of 16 positions
```

## Compile a PyTorch module

Needs `pip install -e '.[torch]'` (torch 2.9 or newer). For CPU-only torch on Linux, see
[guide section 4](docs/guide.md#check-accuracy-against-transformers).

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
default). `--max-ctx` hardly changes short runs, while longer sequences cost more cycles
per token ([guide section 4](docs/guide.md#4-llm-runner-veltaload_model-velta-run)).
Host work is not counted: embedding, RoPE and mask setup, moving activations between
per-layer programs, and argmax.

| Config | Clock | DRAM bandwidth | Timing model | SmolLM-135M MX8 | SmolLM-135M MX4, MX8 head | Qwen3.5-0.8B MX8 | Flag |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `RTL_EXACT_CFG` | 250 MHz | 3.2 GB/s | compute fitted to the RTL | 16.91 tok/s | 24.28 tok/s | 1.39 tok/s | `--cfg rtl` |
| `KINTEX7_480T_CFG` | 200 MHz | 12.8 GB/s | idealized | 81.24 tok/s | 112.39 tok/s | 9.67 tok/s | `--cfg kintex7` |

Commands to reproduce the table (swap `--fmt` and `--cfg` for other cells):

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 \
    --fmt mx8 --cfg rtl
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 \
    --fmt mx8 --cfg rtl
```

`RTL_EXACT_CFG` is the only config with compute cycles fitted to the commercial RTL, and
you cannot check that fit with this repo alone. `KINTEX7_480T_CFG` is an idealized
what-if (32 vector lanes vs 8 in the RTL) that does not predict the RTL on a Kintex-7
board ([isa.md section 4](docs/isa.md#4-timing-configs)).

## Known limitations

- **Simulated only.** No chip exists. The FPGA and Verilator paths need commercial files.
- **MX4 costs accuracy.** Velta rounds each weight to the nearest FP4 value at its block's
  scale, with no GPTQ or other calibration ([Accuracy](#accuracy)).
- **Bit-exact to the RTL only with `numerics="rtl"`.** You cannot verify that claim with
  this repo alone. `numerics="rtl"` models the non-IEEE-754 RTL math and runs slower than
  `KINTEX7_480T_CFG`'s NumPy float32 (`numerics="fast"`). See
  [isa.md section 5](docs/isa.md#5-simulator-semantics).
- **The bank-conflict check is narrow.** It checks DMA against compute between `WAIT`s,
  not two DMAs or DRAM ordering ([isa.md section 1](docs/isa.md#1-tile)).
- **The simulator does not catch missing `WAIT`s.** It updates data on issue and tracks
  timing separately ([isa.md section 5](docs/isa.md#5-simulator-semantics)).
- **PyTorch frontend gaps.** Some ops and arguments raise `NotImplementedError`, and a
  few cases compile with different numerics from PyTorch (for example, float inputs round
  to bf16). See [guide section 1](docs/guide.md#known-limitations) for the full list.
- **Multi-tile cycle counts leave out the all-reduce.** `SimMeshBackend` reports
  all-reduce cost in `noc_cycles`, not in `cycles`.

## Tests

```bash
pip install -e '.[dev]'
pytest                # everything your setup can run
pytest -m "not slow"  # skip the tests that take more than about 5 seconds each
ruff check .          # lint; the rules are in pyproject.toml
```

Pytest skips tests whose optional pieces are missing and lists what to install. See
[guide section 8](docs/guide.md#8-tests) for markers, runtimes, and CI.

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
