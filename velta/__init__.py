"""Velta v0.2: minimal 8-opcode ISA, MX4/MX8/BF16 quantizer, simulator, and runtime."""

from velta import isa, native, quant, runtime, sim, weights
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
from velta.native import NativeBackend, ensure_libvelta
from velta.quant import QuantTensor, dequantize, pack_blocks, quantize, unpack_blocks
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

__all__ = [
    "__version__",
    "ISA_VERSION",
    "isa",
    "quant",
    "sim",
    "weights",
    "runtime",
    "native",
    "Op",
    "DmaOp",
    "GemmFmt",
    "GemmFlag",
    "AluOp",
    "SfuOp",
    "ReduceOp",
    "VecFlag",
    "Bcast",
    "WaitFlag",
    "Inst",
    "encode_program",
    "decode_program",
    "QuantTensor",
    "quantize",
    "dequantize",
    "pack_blocks",
    "unpack_blocks",
    "TileConfig",
    "TileSim",
    "SimStats",
    "TraceEvent",
    "KINTEX7_480T_CFG",
    "EDGE_LPDDR5X_CFG",
    "RTL_EXACT_CFG",
    "export_cosim_bundle",
    "verify_cosim_bundle",
    "ExecResult",
    "VeltaBackend",
    "SimBackend",
    "VerilatorAXIBackend",
    "FPGAMmioBackend",
    "NativeBackend",
    "ensure_libvelta",
    "SafetensorsStore",
    "GGUFStore",
    "resolve_model_path",
]
