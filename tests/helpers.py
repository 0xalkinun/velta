"""Small helpers shared by the test modules."""

from __future__ import annotations

import numpy as np

SMOLLM = "HuggingFaceTB/SmolLM-135M"
QWEN35 = "Qwen/Qwen3.5-0.8B"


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
