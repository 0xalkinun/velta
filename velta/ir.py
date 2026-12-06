"""Minimal tensor graph IR and zero-dependency safetensors / GGUF weight loaders.

Reads HuggingFace `.safetensors` (single or sharded, including native BF16) and
`.gguf` (v2/v3, including F32/F16/BF16/Q4_0/Q8_0) using only Python stdlib + NumPy,
with lazy per-tensor loading so inspecting a single layer of a 4B+ model takes ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
from typing import Any, BinaryIO
import numpy as np

from velta.quant import BLOCK_NBYTES, GROUP_SIZE, QuantTensor, bf16_bits_to_fp32, quantize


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
    if linear_fmt == "bf16" or shape[-1] % GROUP_SIZE != 0:
        return "bf16"
    if linear_fmt in ("mx4", "int4") and (name.endswith("lm_head") or min(shape) <= 64):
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


# ---------------------------------------------------------------------------
# Canonical 25-Op SSA Tile IR (for 3-pass deterministic Velta compiler)
# ---------------------------------------------------------------------------

CANONICAL_OPS: frozenset[str] = frozenset({
    # Dense / Projection (4)
    "linear", "matmul", "conv2d", "gather_linear",
    # Elementwise (10)
    "add", "sub", "mul", "scale", "silu", "gelu", "relu", "sigmoid", "exp", "copy",
    # Reduction / Norm (5)
    "rmsnorm", "softmax", "sum", "max", "mean",
    # Sequence / Attention / State (5)
    "rope", "conv_step", "ssm_step", "flash_attn", "paged_attn",
    # Spatial (1)
    "pool",
})

FUSED_OPS: frozenset[str] = frozenset({
    "fused_linear_act",
    "fused_swiglu",
    "fused_rmsnorm_linear",
})

_VALID_DTYPES: frozenset[str] = frozenset({"bf16", "fp32", "u32", "mx4", "int4", "mx8", "int8"})
_VALID_ROLES: frozenset[str] = frozenset({"input", "output", "weight", "const", "state", "act"})
_QUANT_FMTS: frozenset[str] = frozenset({"mx4", "int4", "mx8", "int8"})


@dataclass(frozen=True)
class TensorSpec:
    """Typed static tensor descriptor in Velta's SSA Tile IR."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    role: str = "act"
    fmt: str | None = None

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 0

    @property
    def nbytes(self) -> int:
        eff = self.fmt if self.fmt is not None else self.dtype
        if eff in _QUANT_FMTS:
            if not self.shape or self.shape[-1] % GROUP_SIZE != 0:
                raise ValueError(
                    f"Quantized tensor {self.name!r} last dim must be divisible by {GROUP_SIZE} (got {self.shape})"
                )
            return (self.numel // GROUP_SIZE) * BLOCK_NBYTES[eff]
        if eff == "bf16":
            return self.numel * 2
        if eff in ("fp32", "u32"):
            return self.numel * 4
        raise ValueError(f"Unsupported dtype/fmt for {self.name!r}: dtype={self.dtype!r}, fmt={self.fmt!r}")



def _resolve_broadcast(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], dict[str, Any]]:
    """Resolve broadcast between two shapes into scalar / last_dim / row_scalar."""
    na, nb = int(math.prod(a)), int(math.prod(b))
    nd = max(len(a), len(b))
    pa = (1,) * (nd - len(a)) + a
    pb = (1,) * (nd - len(b)) + b
    if nb == 1:
        return pa, {"kind": "scalar", "swap": False}
    if na == 1:
        return pb, {"kind": "scalar", "swap": True}
    compat = all(da == db or da == 1 or db == 1 for da, db in zip(pa, pb))
    if compat:
        out = tuple(max(da, db) for da, db in zip(pa, pb))
        out_n = int(math.prod(out))
        for big_p, small_p, swap in ((pa, pb, False), (pb, pa, True)):
            if int(math.prod(big_p)) != out_n:
                continue
            bcast_dims = [i for i in range(nd) if small_p[i] == 1 and big_p[i] > 1]
            if not bcast_dims:
                return out, {}
            lo, hi = bcast_dims[0], bcast_dims[-1]
            if all(small_p[i] == 1 for i in range(lo, hi + 1)):
                if hi == nd - 1 and lo > 0:
                    return out, {"kind": "row_scalar", "m": int(math.prod(out[:lo])), "n": int(math.prod(out[lo:])), "swap": swap}
                return out, {
                    "kind": "last_dim",
                    "outer": int(math.prod(out[:lo])),
                    "m": int(math.prod(out[lo : hi + 1])),
                    "n": int(math.prod(out[hi + 1 :])),
                    "swap": swap,
                }
    else:
        if len(a) == len(b) + 1 and a[:-1] == b:
            return a, {"kind": "row_scalar", "m": nb, "n": a[-1], "swap": False}
        if len(b) == len(a) + 1 and b[:-1] == a:
            return b, {"kind": "row_scalar", "m": na, "n": b[-1], "swap": True}
    raise ValueError(f"Unsupported broadcast shapes: {a} vs {b}")


@dataclass(frozen=True)
class IRNode:
    """Single SSA operation node in Velta's canonical Tile IR."""

    op: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class IRGraph:
    """Strict-SSA tensor graph with typed specs, explicit states, and fluent builders."""

    name: str
    tensors: dict[str, TensorSpec] = field(default_factory=dict)
    nodes: list[IRNode] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    states: dict[str, str] = field(default_factory=dict)
    state_updates: dict[str, str] = field(default_factory=dict)
    data: dict[str, np.ndarray | QuantTensor] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    _counter: int = field(default=0, repr=False, compare=False)

    def _fresh(self, prefix: str, out_name: str | None) -> str:
        if out_name is not None:
            if out_name in self.tensors:
                raise ValueError(f"SSA violation: tensor {out_name!r} is already defined")
            return out_name
        while True:
            cand = f"%{prefix}_{self._counter}"
            self._counter += 1
            if cand not in self.tensors:
                return cand

    def _reg(self, spec: TensorSpec) -> str:
        if spec.name in self.tensors:
            raise ValueError(f"SSA violation: tensor {spec.name!r} is already defined")
        self.tensors[spec.name] = spec
        return spec.name

    def _spec(self, name: str) -> TensorSpec:
        if name not in self.tensors:
            raise KeyError(f"Undefined IR tensor: {name!r}")
        return self.tensors[name]

    def _emit(self, op: str, inputs: tuple[str, ...], shape: tuple[int, ...], *, dtype: str = "bf16",
              attrs: dict[str, Any] | None = None, out_name: str | None = None, prefix: str | None = None) -> str:
        for inp in inputs:
            self._spec(inp)
        out = self._fresh(prefix or op, out_name)
        self._reg(TensorSpec(out, tuple(int(d) for d in shape), dtype=dtype, role="act"))
        self.nodes.append(IRNode(op=op, inputs=inputs, outputs=(out,), attrs=dict(attrs or {})))
        return out

    # --- Graph Value Declarations ---

    def input(self, name: str, shape: tuple[int, ...], dtype: str = "bf16") -> str:
        self._reg(TensorSpec(name, tuple(int(d) for d in shape), dtype=dtype, role="input"))
        self.inputs.append(name)
        return name

    def weight(self, name: str, value: np.ndarray | QuantTensor | tuple[int, ...],
               *, dtype: str = "bf16", fmt: str | None = None) -> str:
        if isinstance(value, QuantTensor):
            self.data[name] = value
            return self._reg(TensorSpec(name, tuple(int(d) for d in value.shape), dtype=value.fmt, role="weight", fmt=value.fmt))
        if isinstance(value, np.ndarray):
            self.data[name] = value
            eff_dtype = fmt if fmt in _QUANT_FMTS else dtype
            return self._reg(TensorSpec(name, tuple(int(d) for d in value.shape), dtype=eff_dtype, role="weight", fmt=fmt))
        return self._reg(TensorSpec(name, tuple(int(d) for d in value), dtype=dtype, role="weight", fmt=fmt))

    def const(self, name: str, value: np.ndarray, *, dtype: str = "bf16") -> str:
        arr = np.asarray(value)
        self.data[name] = arr
        return self._reg(TensorSpec(name, tuple(int(d) for d in arr.shape), dtype=dtype, role="const"))

    def state(self, name: str, shape: tuple[int, ...], *, dtype: str = "fp32",
              init: np.ndarray | None = None, layout: str = "sram") -> str:
        shp = tuple(int(d) for d in shape)
        self.states[name] = layout
        if init is not None:
            self.data[name] = np.asarray(init)
        else:
            np_dt = np.uint32 if dtype == "u32" else np.float32
            self.data[name] = np.zeros(shp, dtype=np_dt)
        return self._reg(TensorSpec(name, shp, dtype=dtype, role="state"))

    def mark_output(self, name: str) -> str:
        self._spec(name)
        if name not in self.outputs:
            self.outputs.append(name)
        return name

    def update_state(self, state_name: str, new_ssa_name: str) -> str:
        if state_name not in self.states:
            raise KeyError(f"Unknown graph state: {state_name!r}")
        st_sp, new_sp = self._spec(state_name), self._spec(new_ssa_name)
        if st_sp.numel != new_sp.numel or st_sp.dtype != new_sp.dtype:
            raise ValueError(
                f"update_state mismatch for {state_name!r}: state={st_sp.shape}/{st_sp.dtype} "
                f"vs new={new_sp.shape}/{new_sp.dtype}"
            )
        self.state_updates[state_name] = new_ssa_name
        return new_ssa_name

    # --- Dense / Projection (4) ---

    def linear(self, x: str, w: str, *, fmt: str | None = None, out_name: str | None = None) -> str:
        xs, ws = self._spec(x), self._spec(w)
        if len(ws.shape) != 2 or xs.shape[-1] != ws.shape[1]:
            raise ValueError(f"linear shape mismatch: x={xs.shape}, w={ws.shape}")
        out_shape = (*xs.shape[:-1], ws.shape[0])
        attrs = {"fmt": fmt} if fmt is not None else {}
        return self._emit("linear", (x, w), out_shape, dtype="bf16", attrs=attrs, out_name=out_name)

    def matmul(self, a: str, b: str, *, transpose_b: bool = False, src1_fp32: bool = False,
               out_fp32: bool = False, out_name: str | None = None) -> str:
        as_, bs = self._spec(a), self._spec(b)
        if len(as_.shape) != 2 or len(bs.shape) != 2:
            raise ValueError(f"matmul requires 2D tensors: a={as_.shape}, b={bs.shape}")
        m, k = as_.shape
        if transpose_b:
            if bs.shape[0] != k:
                raise ValueError(f"matmul(transpose_b=True) K mismatch: a={as_.shape}, b={bs.shape}")
            n = bs.shape[1]
        else:
            if bs.shape[1] != k:
                raise ValueError(f"matmul K mismatch: a={as_.shape}, b={bs.shape}")
            n = bs.shape[0]
        eff_src1_fp32 = src1_fp32 or bs.dtype == "fp32"
        attrs = {"transpose_b": transpose_b, "src1_fp32": eff_src1_fp32, "out_fp32": out_fp32}
        return self._emit("matmul", (a, b), (m, n), dtype="fp32" if out_fp32 else "bf16", attrs=attrs, out_name=out_name)

    def conv2d(
        self, x: str, w: str, *, stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = (0, 0), fmt: str | None = None, out_name: str | None = None,
    ) -> str:
        xs, ws = self._spec(x), self._spec(w)
        if len(xs.shape) != 3 or len(ws.shape) != 4:
            raise ValueError(f"conv2d expects x=[H,W,Cin], w=[Cout,Kh,Kw,Cin]: got x={xs.shape}, w={ws.shape}")
        h, w_in, cin = xs.shape
        cout, kh, kw, w_cin = ws.shape
        sh, sw = (stride, stride) if isinstance(stride, int) else (int(stride[0]), int(stride[1]))
        ph, pw = (padding, padding) if isinstance(padding, int) else (int(padding[0]), int(padding[1]))
        if cin != w_cin or sh <= 0 or sw <= 0 or ph < 0 or pw < 0:
            raise ValueError(f"conv2d invalid channels/stride/padding: cin={cin}, w_cin={w_cin}, stride={(sh, sw)}, padding={(ph, pw)}")
        oh = (h + 2 * ph - kh) // sh + 1
        ow = (w_in + 2 * pw - kw) // sw + 1
        if oh <= 0 or ow <= 0:
            raise ValueError(f"conv2d output shape non-positive: ({oh}, {ow})")
        attrs: dict[str, Any] = {
            "stride": sh, "stride_h": sh, "stride_w": sw, "pad_h": ph, "pad_w": pw,
            "kh": kh, "kw": kw, "cin": cin, "cout": cout, "h": h, "w": w_in,
        }
        if fmt is not None:
            attrs["fmt"] = fmt
        return self._emit("conv2d", (x, w), (oh, ow, cout), dtype="bf16", attrs=attrs, out_name=out_name)

    def gather_linear(self, x: str, w_table: str, indices: str, *, fmt: str | None = None,
                      n_out: int | None = None, out_name: str | None = None) -> str:
        xs, ws, idx_s = self._spec(x), self._spec(w_table), self._spec(indices)
        if len(ws.shape) != 2 or xs.shape[-1] != ws.shape[1] or len(idx_s.shape) != 1:
            raise ValueError(f"gather_linear shape mismatch: x={xs.shape}, w={ws.shape}, idx={idx_s.shape}")
        nout = idx_s.shape[0] if n_out is None else n_out
        attrs: dict[str, Any] = {"n_out": nout}
        if fmt is not None:
            attrs["fmt"] = fmt
        return self._emit("gather_linear", (x, w_table, indices), (*xs.shape[:-1], nout), dtype="bf16", attrs=attrs, out_name=out_name)

    # --- Elementwise (10) ---

    def _bin_ew(self, op: str, x: str, y: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        xs, ys = self._spec(x), self._spec(y)
        dt = out_dtype or ("fp32" if (xs.dtype == "fp32" and ys.dtype == "fp32") else "bf16")
        nd = max(len(xs.shape), len(ys.shape))
        pa = (1,) * (nd - len(xs.shape)) + xs.shape
        pb = (1,) * (nd - len(ys.shape)) + ys.shape
        if pa == pb:
            return self._emit(op, (x, y), pa, dtype=dt, out_name=out_name)
        out_shape, bcast = _resolve_broadcast(xs.shape, ys.shape)
        attrs = {"bcast": bcast} if bcast else {}
        return self._emit(op, (x, y), out_shape, dtype=dt, attrs=attrs, out_name=out_name)

    def _un_ew(self, op: str, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        xs = self._spec(x)
        return self._emit(op, (x,), xs.shape, dtype=out_dtype or xs.dtype, out_name=out_name)

    def add(self, x: str, y: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._bin_ew("add", x, y, out_dtype=out_dtype, out_name=out_name)

    def sub(self, x: str, y: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._bin_ew("sub", x, y, out_dtype=out_dtype, out_name=out_name)

    def mul(self, x: str, y: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._bin_ew("mul", x, y, out_dtype=out_dtype, out_name=out_name)

    def scale(self, x: str, scalar: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        xs, ss = self._spec(x), self._spec(scalar)
        if ss.numel != 1:
            raise ValueError(f"scale expects 1-element scalar tensor, got {ss.shape}")
        return self._emit("scale", (x, scalar), xs.shape, dtype=out_dtype or xs.dtype, out_name=out_name)

    def silu(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("silu", x, out_dtype=out_dtype, out_name=out_name)

    def gelu(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("gelu", x, out_dtype=out_dtype, out_name=out_name)

    def relu(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("relu", x, out_dtype=out_dtype, out_name=out_name)

    def sigmoid(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("sigmoid", x, out_dtype=out_dtype, out_name=out_name)

    def exp(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("exp", x, out_dtype=out_dtype, out_name=out_name)

    def copy(self, x: str, *, out_dtype: str | None = None, out_name: str | None = None) -> str:
        return self._un_ew("copy", x, out_dtype=out_dtype, out_name=out_name)

    def view(self, x: str, shape: tuple[int, ...], *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        shp = tuple(int(d) for d in shape)
        if not shp or any(d <= 0 for d in shp) or int(math.prod(shp)) != xs.numel:
            raise ValueError(f"view numel mismatch: {xs.shape} -> {shp}")
        return self._emit("copy", (x,), shp, dtype=xs.dtype, attrs={"mode": "view"}, out_name=out_name, prefix="view")

    def slice(self, x: str, dim: int, start: int, end: int, *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        nd = len(xs.shape)
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise ValueError(f"slice dim {dim} out of range for shape {xs.shape}")
        dl = xs.shape[d]
        st = max(0, min(dl, start + dl if start < 0 else start))
        en = max(0, min(dl, end + dl if end < 0 else end))
        if not (0 <= st < en <= dl):
            raise ValueError(f"slice invalid range [{start}:{end}] for dim {d} of size {dl}")
        out_shape = xs.shape[:d] + (en - st,) + xs.shape[d + 1 :]
        return self._emit(
            "copy", (x,), out_shape, dtype=xs.dtype,
            attrs={"mode": "slice", "dim": d, "start": st, "end": en}, out_name=out_name, prefix="slice",
        )

    def cat(self, xs: list[str] | tuple[str, ...], dim: int = 0, *, out_name: str | None = None) -> str:
        if not xs:
            raise ValueError("cat requires at least one input tensor")
        specs = [self._spec(t) for t in xs]
        nd = len(specs[0].shape)
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise ValueError(f"cat dim {dim} out of range for shape {specs[0].shape}")
        for sp in specs[1:]:
            if len(sp.shape) != nd or sp.dtype != specs[0].dtype:
                raise ValueError(f"cat rank/dtype mismatch: {specs[0]} vs {sp}")
            if sp.shape[:d] != specs[0].shape[:d] or sp.shape[d + 1 :] != specs[0].shape[d + 1 :]:
                raise ValueError(f"cat non-concat shape mismatch on dim {d}: {specs[0].shape} vs {sp.shape}")
        out_dim = sum(sp.shape[d] for sp in specs)
        out_shape = specs[0].shape[:d] + (out_dim,) + specs[0].shape[d + 1 :]
        return self._emit(
            "copy", tuple(xs), out_shape, dtype=specs[0].dtype,
            attrs={"mode": "cat", "dim": d}, out_name=out_name, prefix="cat",
        )

    def permute(self, x: str, perm: tuple[int, ...] | list[int], *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        nd = len(xs.shape)
        pm = tuple(int(p) + nd if int(p) < 0 else int(p) for p in perm)
        if len(pm) != nd or sorted(pm) != list(range(nd)):
            raise ValueError(f"Invalid permute dims {perm} for shape {xs.shape}")
        out_shape = tuple(xs.shape[p] for p in pm)
        return self._emit(
            "copy", (x,), out_shape, dtype=xs.dtype,
            attrs={"mode": "transpose", "perm": pm}, out_name=out_name, prefix="transpose",
        )

    def transpose(self, x: str, dim0: int, dim1: int, *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        nd = len(xs.shape)
        d0 = dim0 + nd if dim0 < 0 else dim0
        d1 = dim1 + nd if dim1 < 0 else dim1
        if not (0 <= d0 < nd and 0 <= d1 < nd):
            raise ValueError(f"transpose dims ({dim0}, {dim1}) out of range for shape {xs.shape}")
        pm = list(range(nd))
        pm[d0], pm[d1] = pm[d1], pm[d0]
        return self.permute(x, tuple(pm), out_name=out_name)

    # --- Reduction / Norm (5) ---

    def rmsnorm(self, x: str, weight: str, *, eps: float = 1e-5, out_name: str | None = None) -> str:
        xs, ws = self._spec(x), self._spec(weight)
        if len(ws.shape) != 1 or xs.shape[-1] != ws.shape[0]:
            raise ValueError(f"rmsnorm shape mismatch: x={xs.shape}, weight={ws.shape}")
        return self._emit("rmsnorm", (x, weight), xs.shape, dtype="bf16", attrs={"eps": float(eps)}, out_name=out_name)

    def softmax(self, x: str, *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        return self._emit("softmax", (x,), xs.shape, dtype="bf16", out_name=out_name)

    def reduce(self, op: str, x: str, *, keepdim: bool = False, out_name: str | None = None) -> str:
        if op not in ("sum", "max", "mean"):
            raise ValueError(f"reduce op must be 'sum', 'max', or 'mean' (got {op!r})")
        xs = self._spec(x)
        out_shape = (*xs.shape[:-1], 1) if keepdim else ((1,) if len(xs.shape) == 1 else xs.shape[:-1])
        return self._emit(op, (x,), out_shape, dtype="bf16", out_name=out_name)

    # --- Sequence / Attention / State (5) ---

    def rope(self, x: str, cos_sin: str, *, out_name: str | None = None) -> str:
        xs, cs = self._spec(x), self._spec(cos_sin)
        if len(xs.shape) != 2 or cs.shape != (2, xs.shape[1] // 2):
            raise ValueError(f"rope shape mismatch: x={xs.shape}, cos_sin={cs.shape}")
        return self._emit("rope", (x, cos_sin), xs.shape, dtype="bf16", out_name=out_name)

    def conv_step(self, x: str, weight_and_state: str, *, k: int | None = None, out_name: str | None = None) -> str:
        xs, ws = self._spec(x), self._spec(weight_and_state)
        c = xs.shape[-1]
        if len(ws.shape) != 2 or ws.shape[0] != c:
            raise ValueError(f"conv_step shape mismatch: x={xs.shape}, weight_and_state={ws.shape}")
        kk = ((ws.shape[1] + 1) // 2) if k is None else k
        if ws.shape[1] != 2 * kk - 1:
            raise ValueError(f"conv_step expects weight_and_state cols={2 * kk - 1}, got {ws.shape[1]}")
        return self._emit("conv_step", (x, weight_and_state), xs.shape, dtype="bf16", attrs={"c": c, "k": kk}, out_name=out_name)

    def ssm_step(self, params: str, state: str, *, out_name: str | None = None) -> str:
        ps, ss = self._spec(params), self._spec(state)
        if len(ps.shape) != 2 or ps.shape[0] != 4 or ss.shape != (ps.shape[1],) or ss.dtype != "fp32":
            raise ValueError(f"ssm_step expects params=[4,D] bf16 and state=[D] fp32: got {ps}, {ss}")
        return self._emit("ssm_step", (params, state), (ps.shape[1],), dtype="bf16", attrs={"d": ps.shape[1]}, out_name=out_name)

    def flash_attn(
        self, q: str, k_new: str, v_new: str, k_cache: str, v_cache: str, *,
        n_heads: int, n_kv_heads: int, head_dim: int, pos: int, max_ctx: int,
        scale: float | None = None, store_kv: bool = True, out_name: str | None = None,
    ) -> str:
        qs = self._spec(q)
        if qs.shape != (n_heads, head_dim):
            raise ValueError(f"flash_attn q shape {qs.shape} != ({n_heads}, {head_dim})")
        attrs = {
            "n_heads": n_heads, "n_kv_heads": n_kv_heads, "head_dim": head_dim,
            "pos": pos, "max_ctx": max_ctx,
            "scale": (1.0 / math.sqrt(head_dim)) if scale is None else float(scale),
            "store_kv": store_kv,
        }
        return self._emit("flash_attn", (q, k_new, v_new, k_cache, v_cache), (n_heads, head_dim),
                          dtype="bf16", attrs=attrs, out_name=out_name)

    def paged_attn(
        self, q: str, k_pool: str, v_pool: str, page_indices: str, *,
        scale: float | None = None, out_name: str | None = None,
    ) -> str:
        qs, idx_s = self._spec(q), self._spec(page_indices)
        if len(qs.shape) != 2 or qs.shape[0] != 1 or len(idx_s.shape) != 1:
            raise ValueError(f"paged_attn expects q=[1,hd], page_indices=[seq]: got {qs.shape}, {idx_s.shape}")
        hd = qs.shape[1]
        attrs = {"hd": hd, "seq_len": idx_s.shape[0], "scale": (1.0 / math.sqrt(hd)) if scale is None else float(scale)}
        return self._emit("paged_attn", (q, k_pool, v_pool, page_indices), (1, hd),
                          dtype="bf16", attrs=attrs, out_name=out_name)

    # --- Spatial (1) ---

    def pool(self, x: str, *, mode: str = "avgpool", k: int = 2, out_name: str | None = None) -> str:
        if mode not in ("maxpool", "avgpool", "bilinear") or k <= 0:
            raise ValueError(f"pool invalid mode={mode!r} or k={k}")
        xs = self._spec(x)
        if len(xs.shape) != 2:
            raise ValueError(f"pool expects 2D [H, W] tensor, got {xs.shape}")
        h, w = xs.shape
        out_shape = (h * k, w * k) if mode == "bilinear" else (h // k, w // k)
        return self._emit("pool", (x,), out_shape, dtype="bf16", attrs={"mode": mode, "k": k}, out_name=out_name)

    # --- Strict SSA Validator ---

    def validate_ssa(self) -> None:
        """Verify strict SSA form, valid canonical/fused ops, and valid tensor specs."""
        allowed_ops = CANONICAL_OPS | FUSED_OPS
        for name, spec in self.tensors.items():
            if spec.name != name:
                raise ValueError(f"TensorSpec key/name mismatch: {name!r} vs {spec.name!r}")
            if not spec.shape or any(d <= 0 for d in spec.shape):
                raise ValueError(f"Invalid shape for tensor {name!r}: {spec.shape}")
            if spec.dtype not in _VALID_DTYPES:
                raise ValueError(f"Invalid dtype for tensor {name!r}: {spec.dtype!r}")
            if spec.role not in _VALID_ROLES:
                raise ValueError(f"Invalid role for tensor {name!r}: {spec.role!r}")
            if spec.fmt is not None and spec.fmt not in _VALID_DTYPES:
                raise ValueError(f"Invalid fmt for tensor {name!r}: {spec.fmt!r}")

        defined: set[str] = set()
        for name, spec in self.tensors.items():
            if spec.role in ("input", "weight", "const", "state"):
                defined.add(name)
        for inp in self.inputs:
            if inp not in self.tensors:
                raise ValueError(f"Graph input {inp!r} missing from tensors")
            defined.add(inp)
        for st in self.states:
            if st not in self.tensors:
                raise ValueError(f"Graph state {st!r} missing from tensors")
            defined.add(st)

        for idx, node in enumerate(self.nodes):
            if node.op not in allowed_ops:
                raise ValueError(f"Node {idx}: unknown op {node.op!r}")
            for inp in node.inputs:
                if inp not in defined:
                    raise ValueError(f"Node {idx} ({node.op}): input {inp!r} used before definition")
            for out in node.outputs:
                if out not in self.tensors:
                    raise ValueError(f"Node {idx} ({node.op}): output {out!r} missing from tensors")
                if out in defined:
                    raise ValueError(f"Node {idx} ({node.op}): SSA violation — {out!r} defined more than once")
                defined.add(out)

        for out in self.outputs:
            if out not in defined:
                raise ValueError(f"Graph output {out!r} is not defined")
        for st, new_t in self.state_updates.items():
            if st not in self.states:
                raise ValueError(f"state_updates references unknown state {st!r}")
            if new_t not in defined:
                raise ValueError(f"state_updates for {st!r} references undefined tensor {new_t!r}")
            if self.tensors[st].numel != self.tensors[new_t].numel or self.tensors[st].dtype != self.tensors[new_t].dtype:
                raise ValueError(f"state_updates mismatch for {st!r}: {self.tensors[st]} vs {self.tensors[new_t]}")
