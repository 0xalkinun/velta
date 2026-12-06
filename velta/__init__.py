"""Velta: compiler-first on-device AI accelerator software stack."""

from velta.compiler import (
    BankConflictProof,
    CompiledGraph,
    compile_graph,
    pass_allocate_sram,
    pass_fuse_and_quantize,
    verify_program_zero_bank_conflicts,
)
from velta.ir import CANONICAL_OPS, FUSED_OPS, IRGraph, IRNode, TensorSpec
from velta.kernel import CompiledKernel, DramBuf, KernelCtx, SramBuf, kernel
from velta.native import NativeBackend, ensure_libvelta

__version__ = "0.1.0"


def compile(*args, **kwargs):
    """Lazily load PyTorch frontend and compile an nn.Module to a verified VeltaModule."""
    from velta.torch_frontend import compile as _compile

    return _compile(*args, **kwargs)


def torch_backend(*args, **kwargs):
    """Lazily load PyTorch frontend and return a `torch.compile` backend."""
    from velta.torch_frontend import torch_backend as _torch_backend

    return _torch_backend(*args, **kwargs)


__all__ = [
    "__version__",
    "CANONICAL_OPS",
    "FUSED_OPS",
    "IRGraph",
    "IRNode",
    "TensorSpec",
    "BankConflictProof",
    "CompiledGraph",
    "CompiledKernel",
    "DramBuf",
    "KernelCtx",
    "NativeBackend",
    "SramBuf",
    "compile",
    "compile_graph",
    "ensure_libvelta",
    "kernel",
    "pass_allocate_sram",
    "pass_fuse_and_quantize",
    "torch_backend",
    "verify_program_zero_bank_conflicts",
]
