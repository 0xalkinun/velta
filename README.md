# Velta

Velta is a compiler, simulator, and small runtime for a simple AI accelerator.
It turns PyTorch modules, NumPy graphs, or hand-written kernels into programs for an
8-instruction, 128-bit instruction set, and runs them on a cycle-level simulator
written in Python and NumPy.

## What is in this repo, and what is not

Open source, in this repo (AGPL-3.0-or-later):

- the compiler: graph IR, SRAM allocator, code generator, and a bank-conflict check
- `TileSim`, the functional and cycle-level simulator, with three timing configs
- a PyTorch frontend (`velta.compile`, built on `torch.export`)
- `@velta.kernel`, a small Python DSL for writing kernels by hand
- an LLM runner for SmolLM-135M and Qwen3.5-0.8B
- a tensor-parallel compiler and simulator for 2 or 4 tiles
- `libvelta`, a C/C++ host runtime, and safetensors/GGUF weight readers

Commercial, not in this repo:

- the accelerator RTL (Verilog)
- FPGA bitstreams and build scripts
- Verilator co-simulation binaries

Some backends need binaries or a bitstream from the commercial package, so they do not
work with this repo alone. These are `VerilatorAXIBackend`, `VerilatorMeshBackend`,
`FPGAMmioBackend`, `NativeBackend(kind="verilator")`, `NativeBackend(kind="mmio")`, and
`velta run --backend verilator` or `--backend fpga`. Everything else runs on a normal
CPU. `NativeBackend(kind="sim")` also needs a C++17 compiler (`g++` or `clang++`). No
Velta chip exists. Every performance number below comes from the simulator.

## Quickstart

Needs Python 3.10 or newer and NumPy 1.24 or newer.

```bash
git clone https://github.com/0xalkinun/velta && cd velta
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
velta --version
velta verify --target mlp
```

Expected output:

```text
velta 0.2.0 (ISA v0.2)
verify mlp [sim]: cos=0.999909 bank_proof=True conflicts=0 cycles=32334
```

`verify mlp` builds a SwiGLU MLP (input 2x128, hidden 256) with MX8 weights, compiles it,
runs it on `TileSim` with `RTL_EXACT_CFG` (250 MHz), and compares the result to a
float32 NumPy reference. `cos` is the cosine similarity to that reference.
`bank_proof=True` means the compiler's bank-conflict check passed. `cycles` is the
simulated cycle count, 32,334 cycles or about 129 µs at 250 MHz. The last digits of
`cos` can vary between machines (see Known limitations).

Two terms used everywhere:

- **MX4 and MX8** follow the idea of [OCP Microscaling (MX)][ocp-mx]: each block of 32
  values shares one 8-bit power-of-two scale. MX4 stores 4-bit floats (FP4 E2M1), 4.25
  bits per value. MX8 stores 8-bit integers in [-127, 127], 8.25 bits per value. The byte
  layout is Velta's own. Do not expect it to match other MX implementations
  ([details](docs/isa.md#2-number-formats)).
- **Bank conflict.** On-chip SRAM is split into 8 banks. Here a bank conflict means the
  DMA engine and a compute engine use the same bank at the same time. The compiler
  checks that this cannot happen between `WAIT` instructions.

[ocp-mx]: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

## Run a real model

Download SmolLM-135M (541 MB) into the Hugging Face cache. The `hf` command comes with
`pip install huggingface_hub`, or with `pip install -e '.[hf]'`.

```bash
hf download HuggingFaceTB/SmolLM-135M --include "*.json" --include "*.safetensors"
```

Run it with token IDs. This needs nothing beyond NumPy:

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8
```

```text
tokens: [504, 3575, 282, 4649, 314] -> [7042, 28, 260, 3575, 282, 4649, 314, 7042]
cfg: RTL_EXACT_CFG 250 MHz 3.2 GB/s
run HuggingFaceTB/SmolLM-135M [sim] (mx8, 30L): 13.16 tok/s simulated | 19,001,670 cyc/tok | 1.87 GB/s | bank_proof=True | bank_conflicts=0
```

To use a text prompt, also install `tokenizers` (`pip install tokenizers`):

```bash
velta run HuggingFaceTB/SmolLM-135M --prompt "The capital of France is" --max-tokens 8
```

```text
The capital of France is Paris, the capital of France is Paris
```

It then prints the same `cfg:` and `run` lines as above.

Each of the 30 layers is compiled to its own Velta program, and so is the output head.
All 31 programs run on `TileSim`. The host does the embedding lookup and the argmax in
NumPy. Tokens go through the model one at a time, prompt included. `tok/s` is the clock
rate divided by the average simulated cycles per token.

Qwen3.5-0.8B also works. It has 18 GatedDeltaNet layers and 6 attention layers, so it
runs as 25 programs. The download is about 1.8 GB. A run takes about a minute on a
desktop CPU:

```bash
hf download Qwen/Qwen3.5-0.8B --include "*.json" --include "*.safetensors"
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8
```

These two are the only models tested.

Accuracy on `TileSim` with `RTL_EXACT_CFG`: on the prompt above, SmolLM-135M with MX8
picks the same top token as Hugging Face `transformers` in float32 at 4 of the 5 prompt
positions. With MX4 it matches at 2 of 5, and the generated text differs from MX8 after
the first token. `tests/test_runner.py` checks MX8 only.
[This code](docs/guide.md#check-accuracy-against-transformers) reproduces both numbers.

## Compile a PyTorch module

Needs `pip install -e '.[torch]'` (torch 2.9 or newer). On Linux the default torch
wheel includes CUDA and is several GB. For a CPU-only torch, install it first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[torch]'
```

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
elementwise math) and raises `NotImplementedError` for ops it does not know. A few ops
are lowered incorrectly without an error; see Known limitations.

To write kernels by hand with `@velta.kernel`, see
[guide section 3](docs/guide.md#3-hand-written-kernels-veltakernel). More examples
(graph IR, stateful modules, multi-tile, C++ runtime) are in the [guide](docs/guide.md).

## Simulated performance

Tool: `TileSim`, simulated cycles. No numbers here come from silicon or an FPGA.
Workload: 5 prompt tokens, then 8 generated tokens, batch 1, `--max-ctx 128` (the
default). Attention reads every cache slot up to max-ctx on each step, so cycles per
token grow with `--max-ctx` (SmolLM-135M MX8 on `RTL_EXACT_CFG`: 16.92 tok/s at 16,
2.97 at 1024). Host work (embedding, RoPE and mask setup, moving activations between
the per-layer programs, argmax) is not counted.

| Config | Clock | DRAM bandwidth | Timing model | SmolLM-135M MX8 | SmolLM-135M MX4 | Qwen3.5-0.8B MX8 | Flag |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `RTL_EXACT_CFG` | 250 MHz | 3.2 GB/s | compute fitted to the RTL | 13.16 tok/s | 18.65 tok/s | 1.37 tok/s | `--cfg rtl` |
| `KINTEX7_480T_CFG` | 200 MHz | 12.8 GB/s | idealized | 75.10 tok/s | 113.72 tok/s | 9.44 tok/s | `--cfg kintex7` |
| `EDGE_LPDDR5X_CFG`, hypothetical | 1 GHz | 68 GB/s | idealized | 354.62 tok/s | 456.67 tok/s | 60.95 tok/s | `--cfg edge` |

Commands (swap `--fmt` and `--cfg` for the other cells, and add `--max-ctx 16` or
`--max-ctx 1024` for the context numbers; the 1024 run takes a few minutes):

```bash
velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314 --max-tokens 8 \
    --fmt mx8 --cfg rtl
velta run Qwen/Qwen3.5-0.8B --token-ids 760,6511,314,9338,369 --max-tokens 8 \
    --fmt mx8 --cfg rtl
```

How to read this table:

- `RTL_EXACT_CFG` is the only config whose compute cycle formulas were fitted to the
  RTL. DMA uses the same bandwidth formula as the other configs. No fit error is
  published. It models the commercial RTL: 128-bit AXI memory bus, 8 vector lanes,
  1 MB SRAM. You cannot check the fit with this repo alone.
- `KINTEX7_480T_CFG` and `EDGE_LPDDR5X_CFG` use an idealized cost model: a GEMM takes
  8 + ceil(M·N·K / 128) cycles, and every vector instruction takes 4 + ceil(n / 32)
  cycles whatever the operation. For example, an `exp2` over 1,024 values takes 7,168
  cycles on `RTL_EXACT_CFG` and 36 on the idealized configs
  ([how to check](docs/isa.md#4-timing-configs)).
- `KINTEX7_480T_CFG` is also a what-if: it has 32 vector lanes and the idealized timing
  model, while the RTL has 8. It does not predict the RTL on a Kintex-7 board.
- `EDGE_LPDDR5X_CFG` describes a chip that does not exist: 1 GHz, LPDDR5X memory,
  4 MB SRAM, 32 vector lanes. No RTL implements it. Treat its row as a what-if.

## Known limitations

- **Mixing configs is silent.** A program compiled for `RTL_EXACT_CFG` and run on a
  default `SimBackend()` gets EDGE timing (9.3x fewer cycles in
  [one example](docs/guide.md#use-the-same-config-everywhere)). Pass the same `cfg=` to
  both. `SimBackend()`, `TileSim()`, `NativeBackend(kind="sim")`, and
  `velta.load_model()` default to the hypothetical `EDGE_LPDDR5X_CFG`. `velta.compile`,
  `compile_graph`, `@velta.kernel`, `compile_mesh`, and `velta run` default to
  `RTL_EXACT_CFG`.
- **Simulated only.** No chip exists. The FPGA and Verilator paths need commercial files.
- **Numerics are close, not bit-exact.** The simulator computes GEMM with NumPy float32
  matrix multiply on dequantized weights, and `REDUCE SUM` with `np.sum`. Summation order
  depends on the BLAS library, so results can differ in the last bits between machines.
  The commercial RTL co-simulation compares against the simulator within a small ULP
  tolerance. `verify_cosim_bundle` only checks that the simulator reproduces its own
  output on the same machine.
- **The bank-conflict check is narrow.** It finds DMA and compute instructions that may
  touch the same SRAM bank between `WAIT`s. It does not check two DMAs against each
  other, and it does not check the order of DRAM reads and writes.
- **The simulator does not catch missing `WAIT`s.** It applies each instruction's data
  effect when the instruction issues. Timing is tracked separately.
- **PyTorch frontend gaps.** These ops are lowered wrongly without an error:
  `div` ignores `rounding_mode`; `gelu` always uses the tanh approximation (the
  `nn.GELU()` default is exact erf); `rms_norm` with `eps=None` uses 1e-6 instead of
  PyTorch's default; the extra mean and rstd outputs of `native_layer_norm`,
  `native_group_norm`, and `_native_batch_norm_legit_no_training` are wrong; the indices
  from `max_pool2d_with_indices` are wrong.
- **Multi-tile cycle counts leave out the all-reduce.** `SimMeshBackend` reports
  all-reduce cost in `noc_cycles`, not in `cycles`.
- **Energy figures are placeholders.** `energy_mj` uses per-byte and per-op constants
  that are not calibrated to any hardware.
- **GGUF reader is untested.** `velta.GGUFStore` has no tests, and `velta.load_model`
  only reads safetensors.

## Tests

```bash
pip install -e '.[dev]'
pytest                # everything your setup can run
pytest -m "not slow"  # skip the tests that take more than about 5 seconds each
```

Tests that need PyTorch, cached model weights, or a C++ compiler are skipped when those
are missing. The end of the output lists each skipped test and what to install or
download. See [guide section 8](docs/guide.md#8-tests).

## Layout

| Path | What it holds |
| :--- | :--- |
| `velta/isa.py` | Instruction set: encode and decode |
| `velta/quant.py` | MX4, MX8, BF16 packing |
| `velta/ir.py` | Graph IR (10 ops) and helpers such as `rmsnorm`, `sdpa`, `conv2d` |
| `velta/compiler.py` | Compiler and bank-conflict check |
| `velta/sim.py` | `TileSim` and the three timing configs |
| `velta/torch_frontend.py` | PyTorch frontend |
| `velta/kernel.py` | `@velta.kernel` DSL |
| `velta/runner.py` | LLM runner |
| `velta/mesh.py` | Multi-tile compiler and backends |
| `velta/runtime.py`, `velta/native.py` | Backends and the `ctypes` bridge to `libvelta` |
| `velta/weights.py` | safetensors and GGUF readers, HF cache lookup |
| `velta/csrc/` | `libvelta` C/C++ runtime |
| `velta/__main__.py` | `velta` command line |

## Docs

- [Guide](docs/guide.md): IR, kernels, PyTorch, LLM runner, multi-tile, C++ runtime, tests
- [ISA and memory model](docs/isa.md)

## License

Velta is dual licensed.

- **AGPL-3.0-or-later** ([LICENSE](LICENSE)). You may use, change, and sell software
  built on Velta, including for commercial work. If you distribute it, or run a modified
  version that people use over a network, you must offer them the complete source code
  under the AGPL.
- **Commercial license.** For use without the AGPL terms, or to license the RTL, FPGA,
  or Verilator models, write to [hello@veltacompute.com](mailto:hello@veltacompute.com).

Contributions are accepted under the [Contributor License Agreement](CLA.md).
