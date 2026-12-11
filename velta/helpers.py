"""Small helpers shared by Velta modules."""

from __future__ import annotations

from collections.abc import Sequence


def align(n: int, to: int = 64) -> int:
    """Round n up to a multiple of `to`. DRAM and SRAM addresses use 64-byte alignment."""
    return (n + to - 1) // to * to


def is_int(v: object) -> bool:
    """True for an int, False for a bool (which is an int subclass)."""
    return isinstance(v, int) and not isinstance(v, bool)


def check_shape(shape: Sequence[int], label: str) -> tuple[int, ...]:
    """Return `shape` as a tuple of ints. Raise ValueError if it is empty or has a dim <= 0."""
    dims = tuple(int(d) for d in shape)
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"{label} shape must be non-empty positive ints, got {shape}")
    return dims
