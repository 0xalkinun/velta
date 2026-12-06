"""Backwards-compatible re-export shim for `CompiledHybridModel` (moved to `velta.models`)."""

from __future__ import annotations

from velta.models import CompiledHybridModel, _FullAttnAddr, _LinearAttnAddr

__all__ = [
    "CompiledHybridModel",
    "_FullAttnAddr",
    "_LinearAttnAddr",
]
