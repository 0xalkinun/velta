"""Velta v0.2 minimal 10-op algebraic IR and composable neural-net helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any
import numpy as np

from velta.quant import FORMATS

CANONICAL_OPS = ("linear", "gemm", "alu", "sfu", "reduce", "gather", "view", "slice", "permute", "cat")
DTYPES = ("bf16", "fp32", "u32")
FLOAT_DTYPES = ("bf16", "fp32")
ROLES = ("input", "weight", "state", "const", "act")
ALU_UNARY = ("neg", "abs", "copy", "cast")
ALU_BINARY = ("add", "sub", "mul", "max", "min")
SFU_OPS = ("exp2", "recip", "rsqrt")
REDUCE_OPS = ("sum", "max")
_LOG2E = 1.0 / math.log(2.0)


def _check_shape(shape: tuple[int, ...], label: str) -> tuple[int, ...]:
    s = tuple(int(d) for d in shape)
    if not s or any(d <= 0 for d in s):
        raise ValueError(f"{label} shape must be non-empty positive ints, got {shape}")
    return s


def _check_float_dt(dt: str, op: str) -> str:
    if dt not in FLOAT_DTYPES:
        raise ValueError(f"{op} requires float out_dtype in {FLOAT_DTYPES}, got {dt!r}")
    return dt


def _broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    out = []
    for da, db in zip((1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b):
        if da != db and da != 1 and db != 1:
            raise ValueError(f"Shapes {a} and {b} are not broadcastable")
        out.append(max(da, db))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    role: str = "act"
    fmt: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", _check_shape(self.shape, f"Tensor {self.name!r}"))
        if self.dtype not in DTYPES or self.role not in ROLES or (self.fmt is not None and self.fmt not in FORMATS):
            raise ValueError(f"Invalid TensorSpec({self.name!r}, dtype={self.dtype!r}, role={self.role!r}, fmt={self.fmt!r})")

    @property
    def ndim(self) -> int: return len(self.shape)
    @property
    def numel(self) -> int: return int(math.prod(self.shape))
    @property
    def elem_bytes(self) -> int: return 2 if self.dtype == "bf16" else 4
    @property
    def nbytes(self) -> int: return self.numel * self.elem_bytes


@dataclass(frozen=True, slots=True)
class IRNode:
    op: str
    inputs: tuple[str, ...]
    output: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.op not in CANONICAL_OPS:
            raise ValueError(f"Unknown IR op {self.op!r} (expected one of {CANONICAL_OPS})")


class IRGraph:
    """SSA graph built strictly from Velta's 10 canonical algebraic primitives."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self.tensors: dict[str, TensorSpec] = {}
        self.nodes: list[IRNode] = []
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.weights: dict[str, np.ndarray] = {}
        self.consts: dict[str, np.ndarray] = {}
        self.states: dict[str, np.ndarray] = {}
        self.state_updates: dict[str, str] = {}
        self.state_row_writes: list[tuple[str, str, int, int]] = []
        self._next_id = 0
        self._scalar_cache: dict[tuple[str, float | int], str] = {}

    def _fresh(self, prefix: str) -> str:
        while (cand := f"{prefix}_{self._next_id}") in self.tensors:
            self._next_id += 1
        self._next_id += 1
        return cand

    def _add(self, spec: TensorSpec) -> str:
        if spec.name in self.tensors:
            raise ValueError(f"Duplicate tensor name: {spec.name!r}")
        self.tensors[spec.name] = spec
        return spec.name

    def spec(self, name: str) -> TensorSpec:
        if name not in self.tensors:
            raise KeyError(f"Unknown tensor {name!r} in graph {self.name!r}")
        return self.tensors[name]

    def _emit(self, op: str, inputs: tuple[str, ...], shape: tuple[int, ...], dtype: str, attrs: dict[str, Any], name: str | None, prefix: str) -> str:
        out = self._add(TensorSpec(name or self._fresh(prefix), shape, dtype=dtype))
        self.nodes.append(IRNode(op, inputs, out, attrs))
        return out

    def _store_data(self, name: str, data: Any, role: str, dtype: str, store: dict[str, np.ndarray], fmt: str | None = None) -> str:
        arr = np.ascontiguousarray(data, dtype=np.uint32 if dtype == "u32" else np.float32)
        arr = arr.reshape(1) if arr.ndim == 0 else arr
        self._add(TensorSpec(name, arr.shape, dtype=dtype, role=role, fmt=fmt))
        store[name] = arr
        return name

    def input(self, name: str, shape: tuple[int, ...], dtype: str = "bf16") -> str:
        self._add(TensorSpec(name, shape, dtype=dtype, role="input"))
        self.inputs.append(name)
        return name

    def weight(self, name: str, data: np.ndarray, fmt: str = "mx4", dtype: str = "bf16") -> str:
        return self._store_data(name, data, "weight", dtype, self.weights, fmt=fmt)

    def const(self, name: str, data: np.ndarray | float | int, dtype: str = "bf16") -> str:
        return self._store_data(name, data, "const", dtype, self.consts)

    def state(self, name: str, init_data: np.ndarray, dtype: str = "fp32") -> str:
        return self._store_data(name, init_data, "state", dtype, self.states)

    def scalar(self, value: float | int, dtype: str = "bf16", name: str | None = None) -> str:
        key = (dtype, int(value) if dtype == "u32" else float(value))
        if name is None and key in self._scalar_cache:
            return self._scalar_cache[key]
        nm = self.const(name or self._fresh("c"), np.array([key[1]], dtype=np.uint32 if dtype == "u32" else np.float32), dtype=dtype)
        if name is None:
            self._scalar_cache[key] = nm
        return nm

    def mark_output(self, *names: str) -> None:
        for n in names:
            self.spec(n)
            if n not in self.outputs:
                self.outputs.append(n)

    def update_state(self, state_name: str, src_name: str) -> None:
        st, src = self.spec(state_name), self.spec(src_name)
        if st.role != "state" or st.shape != src.shape:
            raise ValueError(f"Invalid update_state({state_name!r}, {src_name!r}): {st} vs {src}")
        self.state_updates[state_name] = src_name if st.dtype == src.dtype else self.alu("cast", src_name, out_dtype=st.dtype)

    def write_state_row(self, state_name: str, src_name: str, *, axis: int = 0) -> None:
        """Write a single slice into a persistent state tensor at dynamic runtime pos along `axis`."""
        st, src = self.spec(state_name), self.spec(src_name)
        ax = axis if axis >= 0 else st.ndim + axis
        if st.role != "state" or not (0 <= ax < st.ndim):
            raise ValueError(f"Invalid write_state_row({state_name!r}, axis={axis}): {st}")
        exp1 = (*st.shape[:ax], 1, *st.shape[ax + 1 :])
        exp0 = (*st.shape[:ax], *st.shape[ax + 1 :])
        if src.shape != exp1 and src.shape != exp0:
            raise ValueError(f"write_state_row shape mismatch for {state_name!r} axis={ax}: expected {exp1} or {exp0}, got {src.shape}")
        val = src_name if st.dtype == src.dtype else self.alu("cast", src_name, out_dtype=st.dtype)
        self.state_row_writes.append((state_name, val, ax, len(self.nodes)))

    # --- 10 Canonical Algebraic Primitives ---

    def linear(self, x: str, w: str, bias: str | None = None, *, fmt: str | None = None, out_dtype: str = "bf16", name: str | None = None) -> str:
        _check_float_dt(out_dtype, "linear")
        xs, ws = self.spec(x), self.spec(w)
        if xs.dtype == "u32" or ws.dtype == "u32" or ws.ndim != 2 or xs.shape[-1] != ws.shape[1]:
            raise ValueError(f"Invalid linear operands: x={xs}, w={ws}")
        out = self._emit("linear", (x, w), (*xs.shape[:-1], ws.shape[0]), out_dtype, {"fmt": fmt or ws.fmt or "bf16"}, name if bias is None else None, "lin")
        if bias is not None:
            if self.spec(bias).shape not in ((ws.shape[0],), (1, ws.shape[0])):
                raise ValueError(f"linear bias shape {self.spec(bias).shape} incompatible with N={ws.shape[0]}")
            return self.alu("add", out, bias, out_dtype=out_dtype, name=name)
        return out

    def gemm(self, a: str, b: str, *, transpose_b: bool = False, out_dtype: str = "bf16", name: str | None = None) -> str:
        _check_float_dt(out_dtype, "gemm")
        sa, sb = self.spec(a), self.spec(b)
        if sa.dtype == "u32" or sb.dtype == "u32" or sa.ndim < 2 or sb.ndim < 2:
            raise ValueError(f"Invalid gemm operands: a={sa}, b={sb}")
        m, k = sa.shape[-2], sa.shape[-1]
        k2, n = (sb.shape[-1], sb.shape[-2]) if transpose_b else (sb.shape[-2], sb.shape[-1])
        if k != k2:
            raise ValueError(f"gemm K mismatch: a={sa.shape}, b={sb.shape}, transpose_b={transpose_b}")
        batch = _broadcast_shapes(sa.shape[:-2], sb.shape[:-2]) if (sa.ndim > 2 or sb.ndim > 2) else ()
        return self._emit("gemm", (a, b), (*batch, m, n), out_dtype, {"transpose_b": bool(transpose_b)}, name, "gemm")

    def alu(self, op: str, x: str, y: str | None = None, *, out_dtype: str | None = None, name: str | None = None) -> str:
        sx = self.spec(x)
        if sx.dtype == "u32":
            raise ValueError(f"alu({op!r}) does not support u32 tensor {x!r}")
        if op in ALU_UNARY and y is None:
            dt = _check_float_dt(out_dtype or sx.dtype, f"alu({op!r})")
            return self._emit("alu", (x,), sx.shape, dt, {"op": op}, name, op)
        if op in ALU_BINARY and y is not None and self.spec(y).dtype != "u32":
            sy = self.spec(y)
            dt = _check_float_dt(out_dtype or ("fp32" if (sx.dtype == "fp32" or sy.dtype == "fp32") else "bf16"), f"alu({op!r})")
            return self._emit("alu", (x, y), _broadcast_shapes(sx.shape, sy.shape), dt, {"op": op}, name, op)
        raise ValueError(f"Invalid alu({op!r}, {x!r}, {y!r})")

    def sfu(self, op: str, x: str, *, out_dtype: str | None = None, name: str | None = None) -> str:
        sx = self.spec(x)
        if op not in SFU_OPS or sx.dtype == "u32":
            raise ValueError(f"Invalid sfu({op!r}) on {sx}")
        dt = _check_float_dt(out_dtype or sx.dtype, f"sfu({op!r})")
        return self._emit("sfu", (x,), sx.shape, dt, {"op": op}, name, op)

    def reduce(self, op: str, x: str, *, axis: int = -1, keepdim: bool = True, out_dtype: str | None = None, name: str | None = None) -> str:
        sx = self.spec(x)
        ax = axis if axis >= 0 else sx.ndim + axis
        if op not in REDUCE_OPS or sx.dtype == "u32" or not (0 <= ax < sx.ndim):
            raise ValueError(f"Invalid reduce({op!r}, axis={axis}) on {sx}")
        dt = _check_float_dt(out_dtype or sx.dtype, f"reduce({op!r})")
        sh = (*sx.shape[:ax], 1, *sx.shape[ax + 1 :]) if keepdim else ((*sx.shape[:ax], *sx.shape[ax + 1 :]) or (1,))
        return self._emit("reduce", (x,), sh, dt, {"op": op, "axis": ax, "keepdim": bool(keepdim)}, name, f"red_{op}")

    def gather(self, table: str, indices: str, *, name: str | None = None) -> str:
        st, si = self.spec(table), self.spec(indices)
        if st.ndim != 2 or si.dtype != "u32":
            raise ValueError(f"Invalid gather(table={st}, indices={si})")
        return self._emit("gather", (table, indices), (*si.shape, st.shape[1]), st.dtype, {}, name, "gather")

    def view(self, x: str, shape: tuple[int, ...], *, name: str | None = None) -> str:
        sx, dims = self.spec(x), [int(d) for d in shape]
        neg = [i for i, d in enumerate(dims) if d == -1]
        if len(neg) > 1:
            raise ValueError(f"view allows at most one -1 dim, got {shape}")
        if neg:
            known = math.prod(d for d in dims if d != -1)
            if known <= 0 or sx.numel % known != 0:
                raise ValueError(f"Cannot view {sx.shape} as {shape}")
            dims[neg[0]] = sx.numel // known
        out_shape = _check_shape(tuple(dims), "view")
        if math.prod(out_shape) != sx.numel:
            raise ValueError(f"view numel mismatch: {sx.shape} vs {out_shape}")
        return self._emit("view", (x,), out_shape, sx.dtype, {"shape": out_shape}, name, "view")

    def slice(self, x: str, axis: int, start: int, end: int, *, step: int = 1, name: str | None = None) -> str:
        sx = self.spec(x)
        ax = axis if axis >= 0 else sx.ndim + axis
        if not (0 <= ax < sx.ndim) or step < 1:
            raise ValueError(f"Invalid slice(axis={axis}, step={step}) on {sx.shape}")
        d = sx.shape[ax]
        s0, s1 = max(0, min(d, start if start >= 0 else d + start)), max(0, min(d, end if end >= 0 else d + end))
        length = (s1 - s0 + step - 1) // step if s1 > s0 else 0
        if length <= 0:
            raise ValueError(f"Empty slice [{start}:{end}:{step}] on axis {ax} of {sx.shape}")
        return self._emit("slice", (x,), (*sx.shape[:ax], length, *sx.shape[ax + 1 :]), sx.dtype, {"axis": ax, "start": s0, "end": s1, "step": int(step)}, name, "slice")

    def permute(self, x: str, dims: tuple[int, ...], *, name: str | None = None) -> str:
        sx = self.spec(x)
        raw = [int(d) for d in dims]
        if any(not (-sx.ndim <= d < sx.ndim) for d in raw):
            raise ValueError(f"permute dims {dims} out of range for rank {sx.ndim}")
        perm = tuple(d if d >= 0 else sx.ndim + d for d in raw)
        if sorted(perm) != list(range(sx.ndim)):
            raise ValueError(f"Invalid permute dims {dims} for rank {sx.ndim}")
        return self._emit("permute", (x,), tuple(sx.shape[d] for d in perm), sx.dtype, {"dims": perm}, name, "perm")

    def cat(self, tensors: list[str] | tuple[str, ...], *, axis: int = -1, name: str | None = None) -> str:
        if not tensors:
            raise ValueError("cat requires at least one tensor")
        specs = [self.spec(t) for t in tensors]
        s0, ax = specs[0], axis if axis >= 0 else specs[0].ndim + axis
        if not (0 <= ax < s0.ndim) or any(s.ndim != s0.ndim or s.dtype != s0.dtype or s.shape[:ax] != s0.shape[:ax] or s.shape[ax + 1 :] != s0.shape[ax + 1 :] for s in specs[1:]):
            raise ValueError(f"Invalid cat along axis {axis}: {[s.shape for s in specs]}")
        return self._emit("cat", tuple(tensors), (*s0.shape[:ax], sum(s.shape[ax] for s in specs), *s0.shape[ax + 1 :]), s0.dtype, {"axis": ax}, name, "cat")

    # --- Composable Helpers (strictly out of the 10 primitives) ---

    def exp(self, x: str, *, out_dtype: str | None = None) -> str:
        z = self.alu("mul", x, self.scalar(_LOG2E, "fp32"), out_dtype="fp32")
        z = self.alu("min", self.alu("max", z, self.scalar(-126.0, "fp32"), out_dtype="fp32"), self.scalar(126.0, "fp32"), out_dtype="fp32")
        return self.sfu("exp2", z, out_dtype=out_dtype or self.spec(x).dtype)

    def sigmoid(self, x: str, *, out_dtype: str | None = None) -> str:
        return self.sfu("recip", self.alu("add", self.exp(self.alu("neg", x, out_dtype="fp32"), out_dtype="fp32"), self.scalar(1.0, "fp32"), out_dtype="fp32"), out_dtype=out_dtype or self.spec(x).dtype)

    def silu(self, x: str, *, out_dtype: str | None = None) -> str:
        return self.alu("mul", x, self.sigmoid(x, out_dtype="fp32"), out_dtype=out_dtype or self.spec(x).dtype)

    def softplus(self, x: str, *, out_dtype: str | None = None) -> str:
        t = self.exp(self.alu("neg", self.alu("abs", x, out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")
        s = self.alu("mul", t, self.sfu("recip", self.alu("add", t, self.scalar(2.0, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")
        s2, p = self.alu("mul", s, s, out_dtype="fp32"), self.scalar(1.0 / 9.0, "fp32")
        for c in (1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0):
            p = self.alu("add", self.alu("mul", p, s2, out_dtype="fp32"), self.scalar(c, "fp32"), out_dtype="fp32")
        y = self.alu("add", self.alu("max", x, self.scalar(0.0, "fp32"), out_dtype="fp32"), self.alu("mul", self.alu("mul", s, self.scalar(2.0, "fp32"), out_dtype="fp32"), p, out_dtype="fp32"), out_dtype="fp32")
        dt = out_dtype or self.spec(x).dtype
        return y if dt == "fp32" else self.alu("cast", y, out_dtype=dt)

    def tanh(self, x: str, *, out_dtype: str | None = None) -> str:
        s = self.sigmoid(self.alu("mul", x, self.scalar(2.0, "fp32"), out_dtype="fp32"), out_dtype="fp32")
        return self.alu("sub", self.alu("mul", s, self.scalar(2.0, "fp32"), out_dtype="fp32"), self.scalar(1.0, "fp32"), out_dtype=out_dtype or self.spec(x).dtype)

    def gelu(self, x: str, *, out_dtype: str | None = None) -> str:
        x3 = self.alu("mul", self.alu("mul", x, x, out_dtype="fp32"), x, out_dtype="fp32")
        t = self.tanh(self.alu("mul", self.alu("add", x, self.alu("mul", x3, self.scalar(0.044715, "fp32"), out_dtype="fp32"), out_dtype="fp32"), self.scalar(math.sqrt(2.0 / math.pi), "fp32"), out_dtype="fp32"), out_dtype="fp32")
        return self.alu("mul", self.alu("mul", x, self.scalar(0.5, "fp32"), out_dtype="fp32"), self.alu("add", t, self.scalar(1.0, "fp32"), out_dtype="fp32"), out_dtype=out_dtype or self.spec(x).dtype)

    def rmsnorm(self, x: str, weight: str | None = None, *, eps: float = 1e-5, out_dtype: str | None = None) -> str:
        sx, dt = self.spec(x), out_dtype or self.spec(x).dtype
        ms = self.alu("mul", self.reduce("sum", self.alu("mul", x, x, out_dtype="fp32"), axis=-1, keepdim=True, out_dtype="fp32"), self.scalar(1.0 / sx.shape[-1], "fp32"), out_dtype="fp32")
        y = self.alu("mul", x, self.sfu("rsqrt", self.alu("add", ms, self.scalar(eps, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32" if weight is not None else dt)
        return self.alu("mul", y, weight, out_dtype=dt) if weight is not None else y

    def layernorm(self, x: str, weight: str | None = None, bias: str | None = None, *, eps: float = 1e-5, out_dtype: str | None = None) -> str:
        dt, inv_d = out_dtype or self.spec(x).dtype, self.scalar(1.0 / self.spec(x).shape[-1], "fp32")
        xc = self.alu("sub", x, self.alu("mul", self.reduce("sum", x, axis=-1, keepdim=True, out_dtype="fp32"), inv_d, out_dtype="fp32"), out_dtype="fp32")
        var = self.alu("mul", self.reduce("sum", self.alu("mul", xc, xc, out_dtype="fp32"), axis=-1, keepdim=True, out_dtype="fp32"), inv_d, out_dtype="fp32")
        y = self.alu("mul", xc, self.sfu("rsqrt", self.alu("add", var, self.scalar(eps, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")
        if weight is not None:
            y = self.alu("mul", y, weight, out_dtype="fp32")
        if bias is not None:
            y = self.alu("add", y, bias, out_dtype="fp32")
        return y if dt == "fp32" else self.alu("cast", y, out_dtype=dt)

    def softmax(self, x: str, *, axis: int = -1, out_dtype: str | None = None) -> str:
        ex = self.exp(self.alu("sub", x, self.reduce("max", x, axis=axis, keepdim=True, out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")
        return self.alu("mul", ex, self.sfu("recip", self.reduce("sum", ex, axis=axis, keepdim=True, out_dtype="fp32"), out_dtype="fp32"), out_dtype=out_dtype or self.spec(x).dtype)

    def rope(self, x: str, cos: str, sin: str, *, out_dtype: str | None = None) -> str:
        sx, d = self.spec(x), self.spec(x).shape[-1]
        if d % 2 != 0:
            raise ValueError(f"rope requires even head dim, got {d}")
        half, dt = d // 2, out_dtype or sx.dtype
        x0, x1 = self.slice(x, -1, 0, half), self.slice(x, -1, half, d)
        c0 = self.slice(cos, -1, 0, half) if self.spec(cos).shape[-1] == d else cos
        s0 = self.slice(sin, -1, 0, half) if self.spec(sin).shape[-1] == d else sin
        return self.cat([self.alu("sub", self.alu("mul", x0, c0, out_dtype="fp32"), self.alu("mul", x1, s0, out_dtype="fp32"), out_dtype=dt), self.alu("add", self.alu("mul", x1, c0, out_dtype="fp32"), self.alu("mul", x0, s0, out_dtype="fp32"), out_dtype=dt)], axis=-1)

    def swiglu(self, x: str, w_gate: str, w_up: str, w_down: str, *, fmt: str | None = None, out_dtype: str = "bf16") -> str:
        return self.linear(self.alu("mul", self.silu(self.linear(x, w_gate, fmt=fmt, out_dtype="bf16"), out_dtype="bf16"), self.linear(x, w_up, fmt=fmt, out_dtype="bf16"), out_dtype="bf16"), w_down, fmt=fmt, out_dtype=out_dtype)

    def sdpa(
        self, q: str, k: str, v: str, *, scale: float | None = None, attn_mask: str | None = None,
        is_causal: bool = False, align_right: bool = False, out_dtype: str | None = None,
    ) -> str:
        sq, sk, sv = self.spec(q), self.spec(k), self.spec(v)
        if sq.ndim < 3 or sk.ndim != sq.ndim or sv.ndim != sq.ndim:
            raise ValueError(f"sdpa requires >= 3D q/k/v with matching rank, got {sq.shape}, {sk.shape}, {sv.shape}")
        hq, sq_len, hd, hkv, sk_len = sq.shape[-3], sq.shape[-2], sq.shape[-1], sk.shape[-3], sk.shape[-2]
        if hq != hkv:
            if hq % hkv != 0:
                raise ValueError(f"sdpa head mismatch: hq={hq}, hkv={hkv}")
            rep = hq // hkv
            k = self.view(self.cat([self.view(k, (*sk.shape[:-3], hkv, 1, sk_len, hd))] * rep, axis=-3), (*sk.shape[:-3], hq, sk_len, hd))
            v = self.view(self.cat([self.view(v, (*sv.shape[:-3], hkv, 1, sk_len, sv.shape[-1]))] * rep, axis=-3), (*sv.shape[:-3], hq, sk_len, sv.shape[-1]))
        scores = self.alu("mul", self.gemm(q, k, transpose_b=True, out_dtype="fp32"), self.scalar(float(1.0 / math.sqrt(hd) if scale is None else scale), "fp32"), out_dtype="fp32")
        k_diag = (1 + sk_len - sq_len) if align_right else 1
        if is_causal and k_diag < sk_len:
            mshape = (1,) * (sq.ndim - 2) + (sq_len, sk_len)
            scores = self.alu("add", scores, self.const(self._fresh("causal"), np.triu(np.full(mshape, -1e9, dtype=np.float32), k=k_diag), dtype="fp32"), out_dtype="fp32")
        if attn_mask is not None:
            scores = self.alu("add", scores, attn_mask, out_dtype="fp32")
        return self.gemm(self.softmax(scores, axis=-1, out_dtype="bf16"), v, transpose_b=False, out_dtype=out_dtype or sq.dtype)

    def conv2d(
        self, x: str, w_data: np.ndarray, bias: str | None = None, *, stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0), dilation: tuple[int, int] = (1, 1), groups: int = 1, fmt: str | None = None, out_dtype: str = "bf16",
    ) -> str:
        _check_float_dt(out_dtype, "conv2d")
        sx, w = self.spec(x), np.ascontiguousarray(w_data, dtype=np.float32)
        if sx.ndim != 4 or w.ndim != 4:
            raise ValueError(f"conv2d expects 4D x and w, got {sx.shape} and {w.shape}")
        b, cin, h, wi, (cout, cin_g, kh, kw) = *sx.shape, w.shape
        sh, sw, ph, pw, dh, dw = int(stride[0]), int(stride[1]), int(padding[0]), int(padding[1]), int(dilation[0]), int(dilation[1])
        if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0 or groups <= 0 or ph < 0 or pw < 0:
            raise ValueError(f"Invalid conv2d params: stride={stride}, padding={padding}, dilation={dilation}, groups={groups}")
        hout, wout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (wi + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if cin != cin_g * groups or cout % groups != 0 or hout <= 0 or wout <= 0:
            raise ValueError(f"Invalid conv2d x={sx.shape}, w={w.shape}, groups={groups}")
        xp = x
        if ph > 0:
            z = self.const(self._fresh("padh"), np.zeros((b, cin, ph, wi), dtype=np.float32), dtype=sx.dtype)
            xp = self.cat([z, xp, z], axis=2)
        if pw > 0:
            z = self.const(self._fresh("padw"), np.zeros((b, cin, h + 2 * ph, pw), dtype=np.float32), dtype=sx.dtype)
            xp = self.cat([z, xp, z], axis=3)
        patches = [self.slice(self.slice(xp, 2, ky * dh, ky * dh + (hout - 1) * sh + 1, step=sh), 3, kx * dw, kx * dw + (wout - 1) * sw + 1, step=sw) for ky in range(kh) for kx in range(kw)]
        if groups == cin == cout:
            acc: str | None = None
            for idx, patch in enumerate(patches):
                term = self.alu("mul", patch, self.const(self._fresh("dw"), w[:, 0, idx // kw, idx % kw].reshape(1, cout, 1, 1), dtype="fp32"), out_dtype="fp32")
                acc = term if acc is None else self.alu("add", acc, term, out_dtype="fp32")
            assert acc is not None
            out = acc if out_dtype == "fp32" else self.alu("cast", acc, out_dtype=out_dtype)
        else:
            cg_out, outs = cout // groups, []
            for gi in range(groups):
                gp = patches if groups == 1 else [self.slice(p, 1, gi * cin_g, (gi + 1) * cin_g) for p in patches]
                col = self.permute(gp[0] if len(gp) == 1 else self.cat(gp, axis=1), (0, 2, 3, 1))
                wn = self.weight(self._fresh("convw"), w[gi * cg_out : (gi + 1) * cg_out].transpose(0, 2, 3, 1).reshape(cg_out, cin_g * kh * kw), fmt=fmt or "bf16")
                outs.append(self.permute(self.linear(col, wn, fmt=fmt or "bf16", out_dtype=out_dtype), (0, 3, 1, 2)))
            out = outs[0] if groups == 1 else self.cat(outs, axis=1)
        return self.alu("add", out, self.view(bias, (1, cout, 1, 1)), out_dtype=out_dtype) if bias is not None else out
