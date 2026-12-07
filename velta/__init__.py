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
from velta.quant import QuantTensor, dequantize, quantize
from velta.runtime import ExecResult, FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sanitizer import (
    DynamicSanitizer,
    SanitizerFinding,
    SanitizerReport,
    sanitize_compiled,
    sanitize_program,
    sanitize_static,
)
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, RTL_EXACT_CFG, TileConfig, TraceEvent
from velta.verify import BUILTIN_TARGETS, VerifyReport, verify_kernel, verify_target
from velta.weights import GGUFStore, SafetensorsStore, resolve_model_path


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
    "compile",
    "torch_backend",
    "kernel",
    "KernelCtx",
    "CompiledKernel",
    "DramBuf",
    "SramBuf",
    "ExecResult",
    "VeltaBackend",
    "SimBackend",
    "NativeBackend",
    "VerilatorAXIBackend",
    "FPGAMmioBackend",
    "QuantTensor",
    "quantize",
    "dequantize",
    "TileConfig",
    "TraceEvent",
    "EDGE_LPDDR5X_CFG",
    "FPGA_DDR4_CFG",
    "RTL_EXACT_CFG",
    "CANONICAL_OPS",
    "FUSED_OPS",
    "IRGraph",
    "IRNode",
    "TensorSpec",
    "BankConflictProof",
    "CompiledGraph",
    "compile_graph",
    "pass_allocate_sram",
    "pass_fuse_and_quantize",
    "verify_program_zero_bank_conflicts",
    "profile_compiled",
    "profile_program",
    "ProfileOpSummary",
    "ProfileReport",
    "DynamicSanitizer",
    "SanitizerFinding",
    "SanitizerReport",
    "sanitize_compiled",
    "sanitize_program",
    "sanitize_static",
    "BUILTIN_TARGETS",
    "verify_kernel",
    "verify_target",
    "VerifyReport",
    "ensure_libvelta",
    "SafetensorsStore",
    "GGUFStore",
    "resolve_model_path",
]
