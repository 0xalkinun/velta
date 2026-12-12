"""Zero-dependency safetensors weight loader for Velta.

Reads Hugging Face `.safetensors` (single or sharded, including native BF16) using only Python stdlib + NumPy,
with lazy per-tensor loading so inspecting a single layer of a 4B+ model takes ms.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from velta.quant import bf16_u16_to_f32


@overload
def resolve_model_path(path_or_repo: str | Path, *, missing_ok: Literal[False] = False) -> Path: ...


@overload
def resolve_model_path(path_or_repo: str | Path, *, missing_ok: Literal[True]) -> Path | None: ...


def resolve_model_path(path_or_repo: str | Path, *, missing_ok: bool = False) -> Path | None:
    """Resolve a local model path or cached Hugging Face Hub snapshot directory."""
    raw = str(path_or_repo)
    p = Path(raw).expanduser()
    if p.exists():
        return p
    slug = "models--" + raw.replace("/", "--")
    if os.environ.get("HF_HUB_CACHE"):
        hub_root = Path(os.environ["HF_HUB_CACHE"]).expanduser()
    elif os.environ.get("HF_HOME"):
        hub_root = Path(os.environ["HF_HOME"]).expanduser() / "hub"
    else:
        hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap = _cached_snapshot(hub_root / slug)
    if snap is not None or missing_ok:
        return snap
    if raw.startswith((".", "/", "~")):
        raise FileNotFoundError(f"{raw}: no such directory")
    fix = f'hf download {raw} --include "*.json" --include "*.safetensors"'
    raise FileNotFoundError(f"{raw} is not a local path or in the Hugging Face cache. Run: {fix}")


def _cached_snapshot(repo_dir: Path) -> Path | None:
    """Return the snapshot that refs/main names, else the newest snapshot, else None."""
    snaps = repo_dir / "snapshots"
    ref = repo_dir / "refs" / "main"
    if ref.is_file():
        name = ref.read_text(encoding="utf-8").strip()
        if name and (snaps / name).is_dir():
            return snaps / name
    if not snaps.is_dir():
        return None
    dirs = [d for d in snaps.iterdir() if d.is_dir()]
    return max(dirs, key=lambda d: d.stat().st_mtime, default=None)


# ---------------------------------------------------------------------------
# Pure stdlib + NumPy Safetensors loader (lazy per-tensor, native BF16)
# ---------------------------------------------------------------------------

_ST_DTYPE = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("<i1"), 1),
    "U8": (np.dtype("<u1"), 1),
}


class SafetensorsStore:
    """Lazy reader over one or more Hugging Face `.safetensors` files."""

    def __init__(self, root: Path, config: dict[str, Any], index: dict[str, tuple[Path, dict[str, Any], int]]):
        self.root = root
        self.config = config
        self._index = index

    @classmethod
    def open(cls, path: str | Path) -> SafetensorsStore:
        p = Path(path)
        if p.is_file():
            files = [p]
            root = p.parent
        else:
            root = p
            idx_file = root / "model.safetensors.index.json"
            if idx_file.exists():
                wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
                files = [root / fn for fn in sorted(set(wm.values()))]
            else:
                files = sorted(root.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found under {path}")

        cfg_path = root / "config.json"
        config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        index: dict[str, tuple[Path, dict[str, Any], int]] = {}
        for fpath in files:
            with fpath.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
                data_start = 8 + hdr_len
                for name, meta in hdr.items():
                    if name == "__metadata__":
                        continue
                    index[name] = (fpath, meta, data_start)
        return cls(root, config, index)

    def keys(self) -> list[str]:
        return list(self._index.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def load(self, name: str, *, as_fp32: bool = True) -> np.ndarray:
        fpath, meta, data_start = self._index[name]
        dtype_name = meta["dtype"]
        if dtype_name not in _ST_DTYPE:
            raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {name}")
        np_dt, _ = _ST_DTYPE[dtype_name]
        start, end = meta["data_offsets"]
        if start < 0 or end < start:
            raise ValueError(f"Invalid safetensors data_offsets for {name!r}: [{start}, {end}]")
        expected = end - start
        with fpath.open("rb") as f:
            f.seek(data_start + start)
            raw = f.read(expected)
        if len(raw) != expected:
            raise EOFError(f"Truncated safetensors tensor {name!r}: expected {expected} bytes, got {len(raw)}")
        arr = np.frombuffer(raw, dtype=np_dt).reshape(tuple(meta["shape"])).copy()
        if dtype_name == "BF16":
            return bf16_u16_to_f32(arr) if as_fp32 else arr
        return arr.astype(np.float32) if as_fp32 else arr
