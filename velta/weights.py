"""Zero-dependency safetensors and GGUF weight loaders for Velta.

Reads HuggingFace `.safetensors` (single or sharded, including native BF16) and
`.gguf` (v2/v3, including F32/F16/BF16/Q4_0/Q8_0) using only Python stdlib + NumPy,
with lazy per-tensor loading so inspecting a single layer of a 4B+ model takes ms.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, BinaryIO, Literal, overload

import numpy as np

from velta.helpers import align
from velta.quant import bf16_u16_to_f32


@overload
def resolve_model_path(path_or_repo: str | Path, *, missing_ok: Literal[False] = False) -> Path: ...


@overload
def resolve_model_path(path_or_repo: str | Path, *, missing_ok: Literal[True]) -> Path | None: ...


def resolve_model_path(path_or_repo: str | Path, *, missing_ok: bool = False) -> Path | None:
    """Resolve a local model path or cached HuggingFace Hub snapshot directory."""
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
    fix = f'hf download {raw} --include "*.json" --include "*.safetensors"'
    raise FileNotFoundError(f"{raw} is not a local path or in the HF cache. Run: {fix}")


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
    """Lazy reader over one or more HuggingFace `.safetensors` files."""

    def __init__(
        self, root: Path, config: dict[str, Any],
        index: dict[str, tuple[Path, dict[str, Any], int]],
    ):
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
            raise EOFError(
                f"Truncated safetensors tensor {name!r}: expected {expected} bytes, got {len(raw)}"
            )
        arr = np.frombuffer(raw, dtype=np_dt).reshape(tuple(meta["shape"])).copy()
        if dtype_name == "BF16":
            return bf16_u16_to_f32(arr) if as_fp32 else arr
        return arr.astype(np.float32) if as_fp32 else arr


# ---------------------------------------------------------------------------
# Pure stdlib + NumPy GGUF v2/v3 loader (F32, F16, BF16, Q4_0, Q8_0)
# ---------------------------------------------------------------------------

_GGUF_TYPE_F32 = 0
_GGUF_TYPE_F16 = 1
_GGUF_TYPE_Q4_0 = 2
_GGUF_TYPE_Q8_0 = 8
_GGUF_TYPE_BF16 = 30

_GGUF_SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def _gguf_read_str(f: BinaryIO) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f: BinaryIO, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR:
        fmt = _GGUF_SCALAR[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _gguf_read_str(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_gguf_read_val(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _gguf_nbytes(ggml_type: int, numel: int) -> int:
    if ggml_type == _GGUF_TYPE_F32:
        return numel * 4
    if ggml_type in (_GGUF_TYPE_F16, _GGUF_TYPE_BF16):
        return numel * 2
    if ggml_type == _GGUF_TYPE_Q4_0:
        if numel % 32 != 0:
            raise ValueError(f"GGUF Q4_0 numel ({numel}) must be divisible by 32")
        return (numel // 32) * 18
    if ggml_type == _GGUF_TYPE_Q8_0:
        if numel % 32 != 0:
            raise ValueError(f"GGUF Q8_0 numel ({numel}) must be divisible by 32")
        return (numel // 32) * 34
    raise ValueError(f"Unsupported GGUF tensor type: {ggml_type}")


class GGUFStore:
    """Lazy reader for GGUF v2/v3 model files (F32, F16, BF16, Q4_0, Q8_0)."""

    def __init__(
        self, path: Path, metadata: dict[str, Any],
        tensors: dict[str, tuple[tuple[int, ...], int, int]], data_offset: int,
    ):
        self.path = path
        self.metadata = metadata
        self._tensors = tensors
        self._data_offset = data_offset

    @classmethod
    def open(cls, path: str | Path) -> GGUFStore:
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {p}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {version}")
            metadata: dict[str, Any] = {}
            for _ in range(n_kv):
                k = _gguf_read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                metadata[k] = _gguf_read_val(f, vtype)
            tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
            for _ in range(n_tensors):
                name = _gguf_read_str(f)
                ndim = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
                # GGUF stores dimensions inner-most first (reversed vs PyTorch/NumPy row-major).
                shape = tuple(reversed(dims))
                ggml_type, offset = struct.unpack("<IQ", f.read(12))
                tensors[name] = (shape, ggml_type, offset)
            alignment = int(metadata.get("general.alignment", 32))
            if alignment <= 0:
                raise ValueError(f"Invalid GGUF general.alignment: {alignment} (must be > 0)")
            data_offset = align(f.tell(), alignment)
        return cls(p, metadata, tensors, data_offset)

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def load(self, name: str) -> np.ndarray:
        """Load and dequantize tensor to float32."""
        shape, ggml_type, offset = self._tensors[name]
        numel = int(np.prod(shape))
        nbytes = _gguf_nbytes(ggml_type, numel)
        with self.path.open("rb") as f:
            f.seek(self._data_offset + offset)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise EOFError(
                f"Truncated GGUF tensor {name!r}: expected {nbytes} bytes, got {len(raw)}"
            )

        if ggml_type == _GGUF_TYPE_F32:
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if ggml_type == _GGUF_TYPE_F16:
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        if ggml_type == _GGUF_TYPE_BF16:
            return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(shape))
        if ggml_type == _GGUF_TYPE_Q4_0:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
            scales = np.ascontiguousarray(blocks[:, :2]).view("<f2").astype(np.float32)
            qs = blocks[:, 2:]
            lo = (qs & np.uint8(0x0F)).astype(np.int8) - 8
            hi = ((qs >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - 8
            # GGUF Q4_0 packs elements [0..15] in low nibbles, [16..31] in high nibbles.
            vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * scales
            return vals.reshape(shape)
        if ggml_type == _GGUF_TYPE_Q8_0:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scales = np.ascontiguousarray(blocks[:, :2]).view("<f2").astype(np.float32)
            vals = blocks[:, 2:].view(np.int8).astype(np.float32) * scales
            return vals.reshape(shape)
        raise ValueError(f"Unsupported GGUF tensor type: {ggml_type}")
