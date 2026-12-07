"""Minimal canonical 27-op SSA tensor graph IR for the Velta compiler."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np

from velta.quant import BLOCK_NBYTES, GROUP_SIZE, QuantTensor


# ---------------------------------------------------------------------------
# Phase-1 precision policy
# ---------------------------------------------------------------------------

def default_weight_fmt(name: str, shape: tuple[int, ...], linear_fmt: str = "mx4") -> str:
    """Apply Velta's locked Phase-1 precision map: MX4 linears, MX8 sensitive ops."""
    if linear_fmt == "bf16" or shape[-1] % GROUP_SIZE != 0:
        return "bf16"
    if linear_fmt in ("mx4", "int4") and (name.endswith("lm_head") or min(shape) <= 64):
        return "mx8"
    return linear_fmt


# ---------------------------------------------------------------------------
# Canonical 27-Op SSA Tile IR (for 3-pass deterministic Velta compiler)
# ---------------------------------------------------------------------------

CANONICAL_OPS: frozenset[str] = frozenset({
    # Dense / Projection / Gather (5)
    "linear", "matmul", "conv2d", "gather_linear", "gather",
    # Elementwise (10)
    "add", "sub", "mul", "scale", "silu", "gelu", "relu", "sigmoid", "exp", "copy",
    # Reduction / Norm (5)
    "rmsnorm", "softmax", "sum", "max", "mean",
    # Sequence / Attention / State (5)
    "rope", "conv_step", "ssm_step", "flash_attn", "paged_attn",
    # Spatial / Custom (2)
    "pool", "custom_kernel",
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
              init: np.ndarray | None = None, layout: str = "sram", external: bool = False) -> str:
        shp = tuple(int(d) for d in shape)
        self.states[name] = layout
        if init is not None:
            self.data[name] = np.asarray(init)
        elif not external:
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

    # --- Dense / Projection / Gather (5) ---

    def linear(self, x: str, w: str, *, fmt: str | None = None, stream_dram: bool = False, out_name: str | None = None) -> str:
        xs, ws = self._spec(x), self._spec(w)
        if xs.dtype != "bf16":
            raise ValueError(f"linear requires bf16 input x (got {xs.dtype!r})")
        if len(ws.shape) != 2 or xs.shape[-1] != ws.shape[1]:
            raise ValueError(f"linear shape mismatch: x={xs.shape}, w={ws.shape}")
        out_shape = (*xs.shape[:-1], ws.shape[0])
        attrs: dict[str, Any] = {"fmt": fmt} if fmt is not None else {}
        if stream_dram:
            attrs["stream_dram"] = True
        return self._emit("linear", (x, w), out_shape, dtype="bf16", attrs=attrs, out_name=out_name)

    def matmul(self, a: str, b: str, *, transpose_b: bool = False, src1_fp32: bool = False,
               out_fp32: bool = False, stream_dram: bool = False, out_name: str | None = None) -> str:
        as_, bs = self._spec(a), self._spec(b)
        if as_.dtype != "bf16" or bs.dtype not in ("bf16", "fp32"):
            raise ValueError(f"matmul requires bf16 a and bf16/fp32 b (got a={as_.dtype!r}, b={bs.dtype!r})")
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
        attrs: dict[str, Any] = {"transpose_b": transpose_b, "src1_fp32": eff_src1_fp32, "out_fp32": out_fp32}
        if stream_dram:
            attrs["stream_dram"] = True
        return self._emit("matmul", (a, b), (m, n), dtype="fp32" if out_fp32 else "bf16", attrs=attrs, out_name=out_name)

    def conv2d(
        self, x: str, w: str, *, stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = (0, 0), fmt: str | None = None,
        stream_dram: bool = False, out_name: str | None = None,
    ) -> str:
        xs, ws = self._spec(x), self._spec(w)
        if xs.dtype != "bf16":
            raise ValueError(f"conv2d requires bf16 input x (got {xs.dtype!r})")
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
        if stream_dram:
            attrs["stream_dram"] = True
        return self._emit("conv2d", (x, w), (oh, ow, cout), dtype="bf16", attrs=attrs, out_name=out_name)

    def gather_linear(self, x: str, w_table: str, indices: str, *, fmt: str | None = None,
                      n_out: int | None = None, out_name: str | None = None) -> str:
        xs, ws, idx_s = self._spec(x), self._spec(w_table), self._spec(indices)
        if len(ws.shape) != 2 or xs.shape[-1] != ws.shape[1] or len(idx_s.shape) != 1:
            raise ValueError(f"gather_linear shape mismatch: x={xs.shape}, w={ws.shape}, idx={idx_s.shape}")
        if idx_s.dtype != "u32":
            raise ValueError(f"gather_linear requires u32 indices, got {idx_s.dtype!r}")
        nout = idx_s.shape[0] if n_out is None else n_out
        if nout <= 0 or nout > idx_s.shape[0]:
            raise ValueError(f"gather_linear requires 0 < n_out <= idx.shape[0] ({idx_s.shape[0]}), got n_out={nout}")
        attrs: dict[str, Any] = {"n_out": nout}
        if fmt is not None:
            attrs["fmt"] = fmt
        return self._emit("gather_linear", (x, w_table, indices), (*xs.shape[:-1], nout), dtype="bf16", attrs=attrs, out_name=out_name)

    def gather(
        self, table: str, indices: str, *, name: str | None = None,
        out_name: str | None = None, stream_dram: bool = False,
    ) -> str:
        ts, idx_s = self._spec(table), self._spec(indices)
        if len(ts.shape) != 2 or ts.shape[0] <= 0 or ts.shape[1] <= 0 or ts.dtype not in ("bf16", "fp32"):
            raise ValueError(f"gather expects 2D bf16/fp32 table [V, D] with V, D > 0, got {ts.shape}/{ts.dtype}")
        if len(idx_s.shape) != 1 or idx_s.shape[0] <= 0 or idx_s.dtype != "u32":
            raise ValueError(f"gather expects 1D u32 indices [N] with N > 0, got {idx_s.shape}/{idx_s.dtype}")
        attrs: dict[str, Any] = {"stream_dram": True} if stream_dram else {}
        out_n = name if name is not None else out_name
        return self._emit("gather", (table, indices), (idx_s.shape[0], ts.shape[1]), dtype=ts.dtype, attrs=attrs, out_name=out_n)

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
        if xs.dtype != "bf16" or ws.dtype != "bf16":
            raise ValueError(f"rmsnorm requires bf16 x and weight (got x={xs.dtype!r}, weight={ws.dtype!r})")
        return self._emit("rmsnorm", (x, weight), xs.shape, dtype="bf16", attrs={"eps": float(eps)}, out_name=out_name)

    def softmax(self, x: str, *, out_name: str | None = None) -> str:
        xs = self._spec(x)
        if xs.dtype != "bf16":
            raise ValueError(f"softmax requires bf16 input (got {xs.dtype!r})")
        return self._emit("softmax", (x,), xs.shape, dtype="bf16", out_name=out_name)

    def reduce(self, op: str, x: str, *, keepdim: bool = False, out_name: str | None = None) -> str:
        if op not in ("sum", "max", "mean"):
            raise ValueError(f"reduce op must be 'sum', 'max', or 'mean' (got {op!r})")
        xs = self._spec(x)
        if xs.dtype != "bf16":
            raise ValueError(f"reduce({op}) requires bf16 input (got {xs.dtype!r})")
        out_shape = (*xs.shape[:-1], 1) if keepdim else ((1,) if len(xs.shape) == 1 else xs.shape[:-1])
        return self._emit(op, (x,), out_shape, dtype="bf16", out_name=out_name)

    # --- Sequence / Attention / State (5) ---

    def rope(self, x: str, cos_sin: str, *, out_name: str | None = None) -> str:
        xs, cs = self._spec(x), self._spec(cos_sin)
        if xs.dtype != "bf16" or cs.dtype != "bf16":
            raise ValueError(f"rope requires bf16 x and cos_sin (got x={xs.dtype!r}, cos_sin={cs.dtype!r})")
        if len(xs.shape) != 2 or xs.shape[1] % 2 != 0 or cs.shape != (2, xs.shape[1] // 2):
            raise ValueError(f"rope requires 2D x with even head_dim and cos_sin=[2, hd//2]: x={xs.shape}, cos_sin={cs.shape}")
        return self._emit("rope", (x, cos_sin), xs.shape, dtype="bf16", out_name=out_name)

    def conv_step(self, x: str, weight_and_state: str, *, k: int | None = None, out_name: str | None = None) -> str:
        xs, ws = self._spec(x), self._spec(weight_and_state)
        c = xs.shape[-1]
        if xs.numel != c:
            raise ValueError(f"conv_step expects single-step x with numel==C ({c}), got shape={xs.shape}")
        if xs.dtype != "bf16" or ws.dtype != "bf16":
            raise ValueError(f"conv_step requires bf16 x and weight_and_state (got x={xs.dtype!r}, weight_and_state={ws.dtype!r})")
        if len(ws.shape) != 2 or ws.shape[0] != c:
            raise ValueError(f"conv_step shape mismatch: x={xs.shape}, weight_and_state={ws.shape}")
        kk = ((ws.shape[1] + 1) // 2) if k is None else k
        if ws.shape[1] != 2 * kk - 1:
            raise ValueError(f"conv_step expects weight_and_state cols={2 * kk - 1}, got {ws.shape[1]}")
        return self._emit("conv_step", (x, weight_and_state), xs.shape, dtype="bf16", attrs={"c": c, "k": kk}, out_name=out_name)

    def ssm_step(self, params: str, state: str, *, out_name: str | None = None) -> str:
        ps, ss = self._spec(params), self._spec(state)
        if len(ps.shape) != 2 or ps.shape[0] != 4 or ps.dtype != "bf16" or ss.shape != (ps.shape[1],) or ss.dtype != "fp32":
            raise ValueError(f"ssm_step expects params=[4,D] bf16 and state=[D] fp32: got {ps}, {ss}")
        return self._emit("ssm_step", (params, state), (ps.shape[1],), dtype="bf16", attrs={"d": ps.shape[1]}, out_name=out_name)

    def flash_attn(
        self, q: str, k_new: str, v_new: str, k_cache: str, v_cache: str, *,
        n_heads: int, n_kv_heads: int, head_dim: int, pos: int, max_ctx: int,
        scale: float | None = None, store_kv: bool = True, out_name: str | None = None,
    ) -> str:
        qs, kns, vns = self._spec(q), self._spec(k_new), self._spec(v_new)
        kcs, vcs = self._spec(k_cache), self._spec(v_cache)
        if n_heads <= 0 or n_kv_heads <= 0 or n_heads % n_kv_heads != 0 or head_dim <= 0:
            raise ValueError(
                f"flash_attn invalid head geometry: n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
            )
        if max_ctx <= 0 or not (0 <= pos < max_ctx):
            raise ValueError(f"flash_attn pos={pos} out of range [0, {max_ctx})")
        if qs.shape != (n_heads, head_dim):
            raise ValueError(f"flash_attn q shape {qs.shape} != ({n_heads}, {head_dim})")
        if kns.shape != (n_kv_heads, head_dim) or vns.shape != (n_kv_heads, head_dim):
            raise ValueError(
                f"flash_attn k_new/v_new shapes ({kns.shape}, {vns.shape}) != ({n_kv_heads}, {head_dim})"
            )
        if kcs.shape != (n_kv_heads, max_ctx, head_dim) or vcs.shape not in (
            (n_kv_heads, max_ctx, head_dim), (n_kv_heads, head_dim, max_ctx)
        ):
            raise ValueError(
                f"flash_attn cache shapes ({kcs.shape}, {vcs.shape}) incompatible with ({n_kv_heads}, {max_ctx}, {head_dim})"
            )
        if any(s.dtype != "bf16" for s in (qs, kns, vns, kcs, vcs)):
            raise ValueError(
                f"flash_attn requires bf16 tensors (got {qs.dtype}, {kns.dtype}, {vns.dtype}, {kcs.dtype}, {vcs.dtype})"
            )
        attrs = {
            "n_heads": n_heads, "n_kv_heads": n_kv_heads, "head_dim": head_dim,
            "pos": pos, "max_ctx": max_ctx,
            "scale": (1.0 / math.sqrt(head_dim)) if scale is None else float(scale),
            "store_kv": store_kv,
        }
        return self._emit("flash_attn", (q, k_new, v_new, k_cache, v_cache), (n_heads, head_dim),
                          dtype="bf16", attrs=attrs, out_name=out_name)

    def flash_attn_prefill(
        self, q: str, k: str, v: str, *,
        n_heads: int, n_kv_heads: int, head_dim: int,
        causal: bool = True, scale: float | None = None, out_name: str | None = None,
    ) -> str:
        qs, ks, vs = self._spec(q), self._spec(k), self._spec(v)
        if n_kv_heads <= 0 or n_heads <= 0 or n_heads % n_kv_heads != 0 or head_dim <= 0:
            raise ValueError(f"Invalid flash_attn_prefill heads/dim: n_heads={n_heads}, n_kv_heads={n_kv_heads}, head_dim={head_dim}")
        if len(qs.shape) != 3 or qs.shape[0] != n_heads or qs.shape[2] != head_dim or qs.shape[1] < 1:
            raise ValueError(f"flash_attn_prefill q shape {qs.shape} != ({n_heads}, Sq>=1, {head_dim})")
        if len(ks.shape) != 3 or ks.shape[0] != n_kv_heads or ks.shape[2] != head_dim or ks.shape[1] < 1:
            raise ValueError(f"flash_attn_prefill k shape {ks.shape} != ({n_kv_heads}, Sk>=1, {head_dim})")
        if vs.shape != ks.shape:
            raise ValueError(f"flash_attn_prefill v shape {vs.shape} != k shape {ks.shape}")
        if qs.dtype != "bf16" or ks.dtype != "bf16" or vs.dtype != "bf16":
            raise ValueError(f"flash_attn_prefill requires bf16 Q/K/V (got {qs.dtype}, {ks.dtype}, {vs.dtype})")
        sq, sk = qs.shape[1], ks.shape[1]
        attrs = {
            "prefill": True,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "sq": sq,
            "sk": sk,
            "causal": bool(causal),
            "scale": (1.0 / math.sqrt(head_dim)) if scale is None else float(scale),
        }
        return self._emit("flash_attn", (q, k, v), (n_heads, sq, head_dim), dtype="bf16", attrs=attrs, out_name=out_name)

    def paged_attn(
        self, q: str, k_pool: str, v_pool: str, page_indices: str, *,
        scale: float | None = None, out_name: str | None = None,
    ) -> str:
        qs, kps, vps, idx_s = self._spec(q), self._spec(k_pool), self._spec(v_pool), self._spec(page_indices)
        if len(qs.shape) != 2 or qs.shape[0] != 1 or len(idx_s.shape) != 1:
            raise ValueError(f"paged_attn expects q=[1,hd], page_indices=[seq]: got {qs.shape}, {idx_s.shape}")
        if len(kps.shape) != 2 or kps.shape != vps.shape or kps.shape[1] != qs.shape[1]:
            raise ValueError(f"paged_attn expects k_pool/v_pool=[pages,{qs.shape[1]}]: got {kps.shape}, {vps.shape}")
        if idx_s.dtype != "u32":
            raise ValueError(f"paged_attn requires u32 page_indices, got {idx_s.dtype!r}")
        if qs.dtype != "bf16" or kps.dtype != "bf16" or vps.dtype != "bf16":
            raise ValueError(f"paged_attn requires bf16 q/k_pool/v_pool (got {qs.dtype}, {kps.dtype}, {vps.dtype})")
        hd = qs.shape[1]
        attrs = {"hd": hd, "seq_len": idx_s.shape[0], "scale": (1.0 / math.sqrt(hd)) if scale is None else float(scale)}
        return self._emit("paged_attn", (q, k_pool, v_pool, page_indices), (1, hd),
                          dtype="bf16", attrs=attrs, out_name=out_name)

    # --- Spatial (1) ---

    def pool(self, x: str, *, mode: str = "avgpool", k: int = 2, out_name: str | None = None) -> str:
        if mode not in ("maxpool", "avgpool", "bilinear") or k <= 0:
            raise ValueError(f"pool invalid mode={mode!r} or k={k}")
        xs = self._spec(x)
        if xs.dtype != "bf16":
            raise ValueError(f"pool requires bf16 input x (got {xs.dtype!r})")
        if len(xs.shape) != 2:
            raise ValueError(f"pool expects 2D [H, W] tensor, got {xs.shape}")
        h, w = xs.shape
        if mode != "bilinear" and (h < k or w < k):
            raise ValueError(f"pool({mode}) requires h >= k and w >= k (got shape={xs.shape}, k={k})")
        out_shape = (h * k, w * k) if mode == "bilinear" else (h // k, w // k)
        return self._emit("pool", (x,), out_shape, dtype="bf16", attrs={"mode": mode, "k": k}, out_name=out_name)

    # --- Custom Kernel (1) ---

    def custom_kernel(
        self,
        kernel: Any,
        inputs: Sequence[str],
        *,
        outputs: Sequence[tuple[str, tuple[int, ...], str]] | None = None,
        compile_kwargs: dict[str, Any] | None = None,
        out_names: Sequence[str] | None = None,
    ) -> str | tuple[str, ...]:
        """Compose a `@velta.kernel` (KernelDef or CompiledKernel) inside an SSA IRGraph."""
        from velta.kernel import CompiledKernel, KernelDef

        in_tuple = tuple(inputs)
        for inp in in_tuple:
            self._spec(inp)

        compiled_kernel: CompiledKernel | None = None
        kernel_def: KernelDef | None = None
        ckw: dict[str, Any] = dict(compile_kwargs or {})

        if isinstance(kernel, CompiledKernel):
            if ckw:
                raise ValueError("compile_kwargs is only valid for @velta.kernel KernelDef, not CompiledKernel")
            compiled_kernel = kernel
            k_name = kernel.name
        elif isinstance(kernel, KernelDef):
            kernel_def = kernel
            k_name = kernel.name
            if outputs is None:
                compiled_kernel = kernel_def.compile(**ckw)
        else:
            raise TypeError(f"custom_kernel expects CompiledKernel or KernelDef, got {type(kernel).__name__}")

        if compiled_kernel is not None:
            in_arg_names = compiled_kernel._inputs
            out_arg_names = compiled_kernel.outputs
            if len(in_tuple) != len(in_arg_names):
                raise ValueError(
                    f"custom_kernel {k_name!r} expects {len(in_arg_names)} input(s) {list(in_arg_names)}, "
                    f"got {len(in_tuple)}"
                )
            for inp_ir, arg_nm in zip(in_tuple, in_arg_names):
                sp = self._spec(inp_ir)
                buf = compiled_kernel.args[arg_nm]
                sp_dt = sp.fmt if sp.fmt is not None else sp.dtype
                if sp.shape != buf.shape or sp_dt != buf.dtype:
                    raise ValueError(
                        f"custom_kernel {k_name!r} input {arg_nm!r} expects ({buf.shape}, {buf.dtype}), "
                        f"got IR tensor {inp_ir!r} ({sp.shape}, {sp_dt})"
                    )
            if outputs is None:
                out_specs = [
                    (nm, compiled_kernel.args[nm].shape, compiled_kernel.args[nm].dtype)
                    for nm in out_arg_names
                ]
            else:
                out_specs = [(str(nm), tuple(int(d) for d in sh), str(dt)) for nm, sh, dt in outputs]
                if len(out_specs) != len(out_arg_names):
                    raise ValueError(
                        f"custom_kernel {k_name!r} produces {len(out_arg_names)} output(s) {list(out_arg_names)}, "
                        f"got {len(out_specs)}"
                    )
                for (nm, sh, dt), exp_nm in zip(out_specs, out_arg_names):
                    ebuf = compiled_kernel.args[exp_nm]
                    if nm != exp_nm or sh != ebuf.shape or dt != ebuf.dtype:
                        raise ValueError(
                            f"custom_kernel {k_name!r} output spec ({nm!r}, {sh}, {dt}) "
                            f"does not match kernel arg ({exp_nm!r}, {ebuf.shape}, {ebuf.dtype})"
                        )
        else:
            assert outputs is not None
            out_specs = [(str(nm), tuple(int(d) for d in sh), str(dt)) for nm, sh, dt in outputs]

        if not out_specs:
            raise ValueError(f"custom_kernel {k_name!r} must declare at least one output argument")

        if out_names is not None:
            req_names: tuple[str | None, ...] = tuple(out_names)
            if len(req_names) != len(out_specs):
                raise ValueError(
                    f"custom_kernel {k_name!r} expected {len(out_specs)} out_names, got {len(req_names)}"
                )
        else:
            req_names = (None,) * len(out_specs)

        ir_outs: list[str] = []
        for (arg_nm, sh, dt), req_nm in zip(out_specs, req_names):
            if not sh or any(d <= 0 for d in sh):
                raise ValueError(f"custom_kernel {k_name!r} invalid output shape for {arg_nm!r}: {sh}")
            if dt not in _VALID_DTYPES:
                raise ValueError(f"custom_kernel {k_name!r} invalid output dtype for {arg_nm!r}: {dt!r}")
            out_ir = self._fresh(f"{k_name}_{arg_nm}", req_nm)
            fmt_val = dt if dt in _QUANT_FMTS else None
            self._reg(TensorSpec(out_ir, sh, dtype=dt, role="act", fmt=fmt_val))
            ir_outs.append(out_ir)

        attrs: dict[str, Any] = {
            "name": k_name,
            "kernel": compiled_kernel,
            "kernel_def": kernel_def,
            "compile_kwargs": ckw,
            "out_arg_names": tuple(nm for nm, _, _ in out_specs),
        }
        self.nodes.append(IRNode(op="custom_kernel", inputs=in_tuple, outputs=tuple(ir_outs), attrs=attrs))
        return ir_outs[0] if len(ir_outs) == 1 else tuple(ir_outs)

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
