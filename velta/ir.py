"""Minimal tensor graph IR and zero-dependency safetensors / GGUF weight loaders.

Reads HuggingFace `.safetensors` (single or sharded, including native BF16) and
`.gguf` (v2/v3, including F32/F16/BF16/Q4_0/Q8_0) using only Python stdlib + NumPy,
with lazy per-tensor loading so inspecting a single layer of a 4B+ model takes ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any, BinaryIO
import numpy as np

from velta.quant import GROUP_SIZE, QuantTensor, bf16_bits_to_fp32, quantize


@dataclass(frozen=True)
class Node:
    """Single graph op in Velta's minimal tensor IR."""

    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    """Minimal tensor graph with named config, weights, and ordered ops."""

    name: str
    config: dict[str, Any]
    weights: dict[str, np.ndarray | QuantTensor]
    nodes: list[Node] = field(default_factory=list)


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
        with fpath.open("rb") as f:
            f.seek(data_start + start)
            raw = f.read(end - start)
        arr = np.frombuffer(raw, dtype=np_dt).reshape(tuple(meta["shape"])).copy()
        if dtype_name == "BF16":
            return bf16_bits_to_fp32(arr) if as_fp32 else arr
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
        return (numel // 32) * 18
    if ggml_type == _GGUF_TYPE_Q8_0:
        return (numel // 32) * 34
    raise ValueError(f"Unsupported GGUF tensor type: {ggml_type}")


class GGUFStore:
    """Lazy reader for GGUF v2/v3 model files (F32, F16, BF16, Q4_0, Q8_0)."""

    def __init__(self, path: Path, metadata: dict[str, Any], tensors: dict[str, tuple[tuple[int, ...], int, int]], data_offset: int):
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
            align = int(metadata.get("general.alignment", 32))
            pos = f.tell()
            data_offset = ((pos + align - 1) // align) * align
        return cls(p, metadata, tensors, data_offset)

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def load(self, name: str) -> np.ndarray:
        """Load and dequantize tensor to float32."""
        shape, ggml_type, offset = self._tensors[name]
        numel = int(np.prod(shape))
        nbytes = _gguf_nbytes(ggml_type, numel)
        with self.path.open("rb") as f:
            f.seek(self._data_offset + offset)
            raw = f.read(nbytes)

        if ggml_type == _GGUF_TYPE_F32:
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        if ggml_type == _GGUF_TYPE_F16:
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        if ggml_type == _GGUF_TYPE_BF16:
            return bf16_bits_to_fp32(np.frombuffer(raw, dtype="<u2").reshape(shape))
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


# ---------------------------------------------------------------------------
# Graph builders for real Transformer (Qwen3/SmolLM/Llama) & Hybrid SSM layers
# ---------------------------------------------------------------------------

def default_weight_fmt(name: str, shape: tuple[int, ...], linear_fmt: str = "mx4") -> str:
    """Apply Velta's locked Phase-1 precision map: MX4 linears, MX8 sensitive ops."""
    if shape[-1] % GROUP_SIZE != 0:
        return "bf16"
    if name.endswith("lm_head") or min(shape) <= 64:
        return "mx8"
    return linear_fmt


def build_transformer_layer_graph(
    store: SafetensorsStore,
    layer_idx: int = 0,
    *,
    linear_fmt: str = "mx4",
) -> Graph:
    """Build a Velta Graph for a standard GQA + RoPE + SwiGLU Transformer layer."""
    cfg = store.config
    pfx = f"model.layers.{layer_idx}"
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 10000.0))

    weights: dict[str, np.ndarray | QuantTensor] = {}
    for norm_name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        weights[norm_name] = store.load(f"{pfx}.{norm_name}")

    proj_map = {
        "q_proj": f"{pfx}.self_attn.q_proj.weight",
        "k_proj": f"{pfx}.self_attn.k_proj.weight",
        "v_proj": f"{pfx}.self_attn.v_proj.weight",
        "o_proj": f"{pfx}.self_attn.o_proj.weight",
        "gate_proj": f"{pfx}.mlp.gate_proj.weight",
        "up_proj": f"{pfx}.mlp.up_proj.weight",
        "down_proj": f"{pfx}.mlp.down_proj.weight",
    }
    fmts: dict[str, str] = {}
    for short, full in proj_map.items():
        w = store.load(full)
        fmt = default_weight_fmt(short, w.shape, linear_fmt=linear_fmt)
        fmts[short] = fmt
        weights[short] = quantize(w, fmt)

    # Optional Qwen3 QK-norm weights
    has_qk_norm = f"{pfx}.self_attn.q_norm.weight" in store
    if has_qk_norm:
        weights["q_norm.weight"] = store.load(f"{pfx}.self_attn.q_norm.weight")
        weights["k_norm.weight"] = store.load(f"{pfx}.self_attn.k_norm.weight")

    nodes = [
        Node("rmsnorm", ("x", "input_layernorm.weight"), ("h_norm",), {"eps": eps}),
        Node("linear", ("h_norm", "q_proj"), ("q",), {"fmt": fmts["q_proj"]}),
        Node("linear", ("h_norm", "k_proj"), ("k",), {"fmt": fmts["k_proj"]}),
        Node("linear", ("h_norm", "v_proj"), ("v",), {"fmt": fmts["v_proj"]}),
    ]
    if has_qk_norm:
        nodes.append(Node("rmsnorm", ("q", "q_norm.weight"), ("q",), {"eps": eps, "head_dim": head_dim}))
        nodes.append(Node("rmsnorm", ("k", "k_norm.weight"), ("k",), {"eps": eps, "head_dim": head_dim}))
    nodes.extend([
        Node("rope", ("q",), ("q_rot",), {"head_dim": head_dim, "theta": rope_theta}),
        Node("rope", ("k",), ("k_rot",), {"head_dim": head_dim, "theta": rope_theta}),
        Node("gqa_attn", ("q_rot", "k_rot", "v"), ("attn_out",), {"n_heads": n_heads, "n_kv_heads": n_kv_heads, "head_dim": head_dim}),
        Node("linear", ("attn_out", "o_proj"), ("o_out",), {"fmt": fmts["o_proj"]}),
        Node("elemwise", ("x", "o_out"), ("x1",), {"subop": "add"}),
        Node("rmsnorm", ("x1", "post_attention_layernorm.weight"), ("h2",), {"eps": eps}),
        Node("linear", ("h2", "gate_proj"), ("gate",), {"fmt": fmts["gate_proj"]}),
        Node("linear", ("h2", "up_proj"), ("up",), {"fmt": fmts["up_proj"]}),
        Node("elemwise", ("gate",), ("gate_act",), {"subop": "silu"}),
        Node("elemwise", ("gate_act", "up"), ("mlp_mid",), {"subop": "mul"}),
        Node("linear", ("mlp_mid", "down_proj"), ("mlp_out",), {"fmt": fmts["down_proj"]}),
        Node("elemwise", ("x1", "mlp_out"), ("y",), {"subop": "add"}),
    ])

    layer_cfg = {
        "hidden_size": hidden,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": eps,
        "rope_theta": rope_theta,
    }
    return Graph(name=f"transformer_layer_{layer_idx}", config=layer_cfg, weights=weights, nodes=nodes)
