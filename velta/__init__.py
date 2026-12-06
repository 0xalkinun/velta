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

__version__ = "0.1.0"

__all__ = [
    "__version__",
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
]
