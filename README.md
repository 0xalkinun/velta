# Velta

Velta is a compiler, simulator, and runtime for an AI accelerator that exists only in
simulation. Its hardware design (the RTL) is commercial and not in this repo. It compiles
PyTorch modules, NumPy graphs, and hand-written kernels to an instruction set (ISA) with
8 opcodes and 128-bit instructions, and
runs them on a cycle-level simulator in Python and NumPy.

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

Install from source (needs Python 3.10+ and NumPy 1.24+; Velta is not on PyPI):

```bash
git clone https://github.com/0xalkinun/velta && cd velta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
velta --version
velta verify
```

Expected output:

```text
velta 0.3.0 (ISA v0.2)
verify mlp [sim]: cos=0.999909 bank_proof=True conflicts=0 cycles=32334
```

`velta verify` compiles a SwiGLU MLP (input 2x128, hidden 256, MX8 weights) and runs it on
`TileSim` (`RTL_EXACT_CFG`). `cos` is cosine similarity to a float32 NumPy
reference, `bank_proof=True` means the bank-conflict check passed, and `cycles` is the
simulated count (32,334 cycles, about 129 µs at 250 MHz). The last digits of `cos` can
vary across machines ([guide section 7](docs/guide.md#7-velta-verify)).

Terms used everywhere:

- **MX4 and MX8**: 32-value blocks sharing an 8-bit power-of-two scale, after
  [OCP Microscaling (MX)][ocp-mx] (4.25 and 8.25 bits/value; Velta's own byte layout,
  [isa.md](docs/isa.md#2-number-formats)).
- **Bank conflict**: DMA and compute using the same SRAM bank (of 8) at once; `WAIT` stalls
  until earlier work ends ([isa.md](docs/isa.md#1-tile)).
- **`RTL_EXACT_CFG`**: timing config with compute cycles fitted to the commercial RTL
  (250 MHz). It uses `numerics="rtl"`, which models the RTL arithmetic bit for bit
  ([isa.md](docs/isa.md#4-timing-configs)).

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

Velta compiles each of the 30 layers and the output head into its own program (31 programs
per token on `TileSim`; embedding and argmax run on the host in NumPy). Tokens pass
through one at a time, including the prompt. `tok/s` is clock rate over average simulated
cycles per token; `avg DRAM` is DRAM bytes per second of simulated time. Attention layers
run the shortest program that holds the current position, not all `--max-ctx` slots
([guide section 4](docs/guide.md#4-llm-runner-veltaload_model-velta-run)).

Qwen3.5-0.8B is the only other tested model: 18 GatedDeltaNet linear-attention layers
(fixed-size state) and 6 attention layers, 25 programs per token. The download is about
1.8 GB, and a run takes about 70 seconds on a desktop CPU:

```bash
hf download Qwen/Qwen3.5-0.8B --include "*.json" --include "*.safetensors"
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8
```

### Accuracy

Tool: float32 Hugging Face `transformers` on a CPU with Velta's quantized linear weights.
SmolLM-135M on a 7,494-token public-domain English text (`tests/accuracy_text.txt`: a
story, a government leaflet, a play, recipes and tables, and C code; sources in
`tests/accuracy_text_source.txt`). It is one text, not a general accuracy claim. See
[guide section 4](docs/guide.md#check-accuracy-against-transformers) for method, `TileSim`
cross-checks, and the token-id script.

| Weights | Bits per weight | Perplexity | Top-1 match | KL (nats) |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 12.77 | 100% | 0 |
| MX8 | 8.25 | 12.84 | 96.0% | 0.0048 |
| MX4 layers, MX8 head (the default for MX4) | 5.09 | 16.58 | 74.4% | 0.2683 |
| MX4 layers, MX4 head | 4.25 | 25.16 | 58.1% | 0.7050 |

MX4 costs real accuracy. With `--fmt mx4`, `velta run` and `load_model` keep the output
head at MX8; pass `--head-fmt mx4` (`head_fmt="mx4"`) to quantize it too. `velta accuracy`
needs torch and transformers. On Linux, the first line gets a CPU-only torch; without it,
pip pulls the CUDA build, which is several GB:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[torch,hf]'
```

This command prints float32 and MX4 (use `--fmt mx8` or add `--head-fmt mx4` for the other
rows):

```bash
velta accuracy HuggingFaceTB/SmolLM-135M tests/accuracy_text.json --fmt mx4
```

```text
fp32, 7494 tokens: perplexity 12.77
mx4 layers, mx8 head, 5.09 bits/weight: perplexity 16.58 | top-1 match 74.4% | KL 0.2683
```

Qwen3.5-0.8B on the same text as 7,180 Qwen token ids (`tests/accuracy_text_qwen.json`).
MX8 is 8.26 bits because the small GatedDeltaNet gate weights stay bf16:

| Weights | Bits per weight | Perplexity | Top-1 match | KL (nats) |
| :--- | ---: | ---: | ---: | ---: |
| float32 | 32 | 11.63 | 100% | 0 |
| MX8 | 8.26 | 11.64 | 98.4% | 0.0010 |
| MX4 layers, MX8 head (the default for MX4) | 5.61 | 13.35 | 83.3% | 0.1228 |
| MX4 layers, MX4 head | 4.26 | 13.77 | 80.1% | 0.1515 |

MX4 costs Qwen3.5-0.8B less than SmolLM-135M, but perplexity still rises 18% with MX4
everywhere (SmolLM-135M: 97%) and 15% with the default MX8 head (SmolLM-135M: 30%). The
top token differs from float32 at 17% to 20% of positions. Needs a `transformers` release
with Qwen3.5 (tested with 5.27.1). Use `--fmt mx8`, or add `--head-fmt mx4`, for the other
rows, or drop `--check-sim 16` to skip the `TileSim` (`RTL_EXACT_CFG`) cross-check:

```bash
velta accuracy Qwen/Qwen3.5-0.8B tests/accuracy_text_qwen.json --fmt mx4 --check-sim 16
```

```text
fp32, 7180 tokens: perplexity 11.63
mx4 layers, mx8 head, 5.61 bits/weight: perplexity 13.35 | top-1 match 83.3% | KL 0.1228
TileSim, first 16 tokens: mean logit cosine 1.0000 | same top-1 at 15 of 16 positions
```

#### GPTQ

`velta gptq MODEL CALIB_TEXT OUT_DIR` writes a copy of a model whose layer weights are
MX4 values chosen by GPTQ on a calibration text, instead of rounded to nearest. Run the
copy with `--fmt mx4`; the format and block scales are the same as plain MX4. Same text
and tool as above, MX4 layers with the default MX8 head, against the original float32
model. Gap closed is the share of the MX4-to-MX8 perplexity gap that GPTQ removes:

| Model | MX8 | MX4 | MX4, GPTQ | Gap closed | Top-1 match | KL (nats) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM-135M | 12.84 | 16.58 | 14.67 | 51% | 74.4% to 81.0% | 0.2683 to 0.1510 |
| Qwen3.5-0.8B | 11.64 | 13.35 | 12.46 | 52% | 83.3% to 87.4% | 0.1228 to 0.0652 |

With an MX4 head, GPTQ closes less of the gap, because it leaves the head alone:
perplexity 25.16 to 22.05 on SmolLM-135M (25%) and 13.77 to 12.91 on Qwen3.5-0.8B (40%).
The calibration text was 262,144 tokens of WikiText-2, CNN/DailyMail and UltraChat. It is
not in this repo. A smaller calibration text closed 45% and 46%. See
[guide section 4](docs/guide.md#round-mx4-weights-with-gptq) for the recipe and commands.

## Compile a PyTorch module

Needs `pip install -e '.[torch]'` (torch 2.9 or newer; for CPU-only torch, see
[Accuracy](#accuracy)).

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
elementwise math). See
[guide section 1](docs/guide.md#1-pytorch-frontend-veltacompile-torchcompile) for
supported ops, stateful modules, and [known limitations](docs/guide.md#known-limitations).
The [guide](docs/guide.md) also covers graph IR, `@velta.kernel`, multi-tile, and the C++
runtime.

## Simulated performance

Tool: `TileSim`, simulated cycles. No numbers here come from silicon or an FPGA. Workload:
5 prompt tokens, then 8 generated tokens, batch 1, `--max-ctx 128` (default). `--max-ctx`
hardly changes short runs; longer sequences cost more cycles per token
([guide section 4](docs/guide.md#4-llm-runner-veltaload_model-velta-run)). Host work is
not counted: embedding, RoPE and mask setup, inter-layer moves, and argmax.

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
what-if (32 vector lanes versus 8 in the RTL) that does not predict the RTL on a Kintex-7
board ([isa.md section 4](docs/isa.md#4-timing-configs)).

## Known limitations

- **Simulated only.** No chip exists. The FPGA and Verilator paths need commercial files.
- **MX4 costs accuracy.** Velta rounds each weight to the nearest FP4 value at its block's
  scale. The offline `velta gptq` closes about half of the gap to MX8 on the two tested
  models ([GPTQ](#gptq)).
- **Bit-exact to the RTL only with `numerics="rtl"`.** You cannot verify that with this
  repo alone. `numerics="rtl"` models the non-IEEE-754 RTL math and takes more host CPU
  time than NumPy float32 (`numerics="fast"`, used by `KINTEX7_480T_CFG`). See
  [isa.md section 5](docs/isa.md#5-simulator-semantics).
- **The bank-conflict check is narrow.** It checks DMA against compute between `WAIT`s,
  not two DMAs or DRAM ordering ([isa.md section 1](docs/isa.md#1-tile)).
- **The simulator does not catch missing `WAIT`s.** It updates data on issue and tracks
  timing separately ([isa.md section 5](docs/isa.md#5-simulator-semantics)).
- **PyTorch frontend gaps.** Some ops and arguments raise `NotImplementedError`, and some
  cases differ from PyTorch (for example, float inputs round to bf16;
  [full list](docs/guide.md#known-limitations)).
- **Multi-tile cycle counts leave out the all-reduce.** `SimMeshBackend` reports
  all-reduce cost in `noc_cycles`, not in `cycles`.

## Tests

```bash
pip install -e '.[dev]'
pytest                # everything your setup can run
pytest -m "not slow"  # skip the tests that take more than about 5 seconds each
ruff check .          # lint; the rules are in pyproject.toml
clang-format --dry-run -Werror velta/csrc/*.cpp velta/csrc/*.h  # C++ style; rules in .clang-format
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
| `tests/` | pytest tests, the accuracy text, and its token id files |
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
