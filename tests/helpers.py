"""Small helpers shared by the test modules."""

from __future__ import annotations

import numpy as np

from velta.isa import VecFlag

SMOLLM = "HuggingFaceTB/SmolLM-135M"
QWEN35 = "Qwen/Qwen3.5-0.8B"

TORCH_HINT = "PyTorch not installed; run: pip install -e '.[torch]'"

# Vector flags: all operands FP32, or src0 and the output FP32.
ALL_FP32 = VecFlag.SRC0_FP32 | VecFlag.SRC1_FP32 | VecFlag.OUT_FP32
FP32_IN_OUT = VecFlag.SRC0_FP32 | VecFlag.OUT_FP32


def align64(n: int) -> int:
    """Round n up to a multiple of 64 bytes."""
    return (n + 63) // 64 * 64


def swiglu(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    """NumPy reference for a SwiGLU MLP: (silu(x @ wg.T) * (x @ wu.T)) @ wd.T."""
    gate = x @ wg.T
    return ((gate / (1.0 + np.exp(-gate))) * (x @ wu.T)) @ wd.T


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two arrays, computed in float64.

    Two all-zero arrays count as identical (1.0). One all-zero array against a
    non-zero one gives 0.0, so a similarity check on it fails.
    """
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    norm_a = float(np.linalg.norm(af))
    norm_b = float(np.linalg.norm(bf))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (norm_a * norm_b))
