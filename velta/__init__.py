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
from velta.profiler import ProfileOpSummary, ProfileReport, profile_compiled, profile_program
from velta.sanitizer import (
    DynamicSanitizer,
    SanitizerFinding,
    SanitizerReport,
    sanitize_program,
    sanitize_static,
)
from velta.sim import TraceEvent
from velta.verify import BUILTIN_TARGETS, VerifyReport, verify_target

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
    "BUILTIN_TARGETS",
    "CANONICAL_OPS",
    "FUSED_OPS",
    "IRGraph",
    "IRNode",
    "TensorSpec",
    "BankConflictProof",
    "CompiledGraph",
    "CompiledKernel",
    "DramBuf",
    "DynamicSanitizer",
    "KernelCtx",
    "NativeBackend",
    "ProfileOpSummary",
    "ProfileReport",
    "SanitizerFinding",
    "SanitizerReport",
    "SramBuf",
    "TraceEvent",
    "VerifyReport",
    "compile",
    "compile_graph",
    "ensure_libvelta",
    "kernel",
    "pass_allocate_sram",
    "pass_fuse_and_quantize",
    "profile_compiled",
    "profile_program",
    "sanitize_program",
    "sanitize_static",
    "torch_backend",
    "verify_program_zero_bank_conflicts",
    "verify_target",
]
