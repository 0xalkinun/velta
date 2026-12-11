"""Velta: 8-opcode ISA, 10-op algebraic IR, 3-pass compiler, eDSL, and runtime."""

from typing import Any

# velta.kernel is the decorator; the module that defines it is velta.dsl.
from velta import compiler, dsl, ir, isa, mesh, native, quant, runner, runtime, sim, weights
from velta.compiler import BankProof, CompiledGraph, compile_graph, verify_zero_bank_conflicts
from velta.dsl import CompiledKernel, DramArg, KernelBuilder, SramBuf, kernel
from velta.ir import CANONICAL_OPS, IRGraph, IRNode, TensorSpec
from velta.isa import (
    ISA_VERSION,
    AluOp,
    Bcast,
    DmaOp,
    GemmFlag,
    GemmFmt,
    Inst,
    Op,
    ReduceOp,
    SfuOp,
    VecFlag,
    WaitFlag,
    decode_program,
    encode_program,
)
from velta.mesh import CompiledMesh, MeshStage, SimMeshBackend, VerilatorMeshBackend, compile_mesh
from velta.native import NativeBackend, ensure_libvelta
from velta.quant import QuantTensor, dequantize, pack_blocks, quantize, unpack_blocks
from velta.runner import VeltaModel, load_model
from velta.runtime import ExecResult, FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sim import (
    EDGE_LPDDR5X_CFG,
    KINTEX7_480T_CFG,
    RTL_EXACT_CFG,
    SimStats,
    TileConfig,
    TileSim,
    TraceEvent,
    export_cosim_bundle,
    verify_cosim_bundle,
)
from velta.weights import GGUFStore, SafetensorsStore, resolve_model_path

__version__ = "0.2.0"


def compile(*args: Any, **kwargs: Any) -> Any:
    """Export a PyTorch nn.Module with torch.export and compile it into a VeltaModule."""
    from velta.torch_frontend import compile as _compile
    return _compile(*args, **kwargs)


def torch_backend(*args: Any, **kwargs: Any) -> Any:
    """Return a torch.compile(..., backend=...) compiler targeting Velta."""
    from velta.torch_frontend import torch_backend as _torch_backend
    return _torch_backend(*args, **kwargs)


__all__ = [
    "__version__", "ISA_VERSION", "CANONICAL_OPS", "isa", "ir", "compiler", "dsl",
    "quant", "sim", "weights", "runtime", "native", "Op", "DmaOp", "GemmFmt", "GemmFlag",
    "AluOp", "SfuOp", "ReduceOp", "VecFlag", "Bcast", "WaitFlag", "Inst", "encode_program",
    "decode_program", "TensorSpec", "IRNode", "IRGraph", "BankProof", "CompiledGraph",
    "compile_graph", "verify_zero_bank_conflicts", "DramArg", "SramBuf", "KernelBuilder",
    "CompiledKernel", "kernel", "compile", "torch_backend", "QuantTensor", "quantize",
    "dequantize", "pack_blocks", "unpack_blocks", "TileConfig", "TileSim", "SimStats",
    "TraceEvent", "KINTEX7_480T_CFG", "EDGE_LPDDR5X_CFG", "RTL_EXACT_CFG",
    "export_cosim_bundle", "verify_cosim_bundle", "ExecResult", "VeltaBackend", "SimBackend",
    "VerilatorAXIBackend", "FPGAMmioBackend", "NativeBackend", "ensure_libvelta",
    "mesh", "MeshStage", "CompiledMesh", "SimMeshBackend", "VerilatorMeshBackend", "compile_mesh",
    "runner", "VeltaModel", "load_model", "SafetensorsStore", "GGUFStore", "resolve_model_path",
]
