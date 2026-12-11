"""Velta's graph IR: 10 ops, and layer helpers (rmsnorm, sdpa, conv2d, ...) built from them."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from velta.helpers import check_shape
from velta.quant import FORMATS

CANONICAL_OPS = (
    "linear", "gemm", "alu", "sfu", "reduce", "gather", "view", "slice", "permute", "cat",
)
DTYPES = ("bf16", "fp32", "u32")
FLOAT_DTYPES = ("bf16", "fp32")
ROLES = ("input", "weight", "state", "const", "act")
ALU_UNARY = ("neg", "abs", "copy", "cast")
ALU_BINARY = ("add", "sub", "mul", "max", "min")
SFU_OPS = ("exp2", "recip", "rsqrt")
REDUCE_OPS = ("sum", "max")
_LOG2E = 1.0 / math.log(2.0)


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


def _axis(axis: int, ndim: int) -> int:
    """`axis` counted from the front: -1 is the last axis."""
    return axis if axis >= 0 else ndim + axis


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "bf16"
    role: str = "act"
    fmt: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", check_shape(self.shape, f"Tensor {self.name!r}"))
        bad_fmt = self.fmt is not None and self.fmt not in FORMATS
        if self.dtype not in DTYPES or self.role not in ROLES or bad_fmt:
            raise ValueError(
                f"Invalid TensorSpec({self.name!r}, dtype={self.dtype!r}, role={self.role!r}, "
                f"fmt={self.fmt!r})"
            )

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape))

    @property
    def elem_bytes(self) -> int:
        return 2 if self.dtype == "bf16" else 4

    @property
    def nbytes(self) -> int:
        return self.numel * self.elem_bytes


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
        # (state, source, axis, number of nodes when added) per write_state_row call.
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

    def _emit(
        self, op: str, inputs: tuple[str, ...], shape: tuple[int, ...], dtype: str,
        attrs: dict[str, Any], name: str | None, prefix: str,
    ) -> str:
        out = self._add(TensorSpec(name or self._fresh(prefix), shape, dtype=dtype))
        self.nodes.append(IRNode(op, inputs, out, attrs))
        return out

    def _store_data(
        self, name: str, data: Any, role: str, dtype: str, store: dict[str, np.ndarray],
        fmt: str | None = None,
    ) -> str:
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
        """A weight. Linears quantize it to `fmt` unless they ask for another format."""
        return self._store_data(name, data, "weight", dtype, self.weights, fmt=fmt)

    def const(self, name: str, data: np.ndarray | float | int, dtype: str = "bf16") -> str:
        return self._store_data(name, data, "const", dtype, self.consts)

    def state(self, name: str, init_data: np.ndarray, dtype: str = "fp32") -> str:
        """A tensor that keeps its value in DRAM from one execute() to the next."""
        return self._store_data(name, init_data, "state", dtype, self.states)

    def scalar(self, value: float | int, dtype: str = "bf16", name: str | None = None) -> str:
        """A one-element const. Unnamed scalars with the same value are shared."""
        key = (dtype, int(value) if dtype == "u32" else float(value))
        if name is None and key in self._scalar_cache:
            return self._scalar_cache[key]
        data = np.array([key[1]], dtype=np.uint32 if dtype == "u32" else np.float32)
        nm = self.const(name or self._fresh("c"), data, dtype=dtype)
        if name is None:
            self._scalar_cache[key] = nm
        return nm

    def mark_output(self, *names: str) -> None:
        for n in names:
            self.spec(n)
            if n not in self.outputs:
                self.outputs.append(n)

    def update_state(self, state_name: str, src_name: str) -> None:
        """Make `src_name` the new value of the state after each execute()."""
        st, src = self.spec(state_name), self.spec(src_name)
        if st.role != "state" or st.shape != src.shape:
            raise ValueError(f"Invalid update_state({state_name!r}, {src_name!r}): {st} vs {src}")
        if st.dtype != src.dtype:
            src_name = self.alu("cast", src_name, out_dtype=st.dtype)
        self.state_updates[state_name] = src_name

    def write_state_row(self, state_name: str, src_name: str, *, axis: int = 0) -> None:
        """Write `src_name` into the state at the position set at run time, along `axis`.

        CompiledGraph.set_pos picks the position, as for a KV cache.
        """
        st, src = self.spec(state_name), self.spec(src_name)
        ax = _axis(axis, st.ndim)
        if st.role != "state" or not (0 <= ax < st.ndim):
            raise ValueError(f"Invalid write_state_row({state_name!r}, axis={axis}): {st}")
        with_axis = (*st.shape[:ax], 1, *st.shape[ax + 1 :])
        without_axis = (*st.shape[:ax], *st.shape[ax + 1 :])
        if src.shape != with_axis and src.shape != without_axis:
            raise ValueError(
                f"write_state_row shape mismatch for {state_name!r} axis={ax}: "
                f"expected {with_axis} or {without_axis}, got {src.shape}"
            )
        if st.dtype != src.dtype:
            src_name = self.alu("cast", src_name, out_dtype=st.dtype)
        self.state_row_writes.append((state_name, src_name, ax, len(self.nodes)))

    # --- The 10 ops ---

    def linear(
        self, x: str, w: str, bias: str | None = None, *, fmt: str | None = None,
        out_dtype: str = "bf16", name: str | None = None,
    ) -> str:
        """x @ w.T (+ bias). w is a weight, streamed from DRAM in format fmt (default:
        the weight's own)."""
        _check_float_dt(out_dtype, "linear")
        xs, ws = self.spec(x), self.spec(w)
        if xs.dtype == "u32" or ws.dtype == "u32" or ws.ndim != 2 or xs.shape[-1] != ws.shape[1]:
            raise ValueError(f"Invalid linear operands: x={xs}, w={ws}")
        shape = (*xs.shape[:-1], ws.shape[0])
        attrs = {"fmt": fmt or ws.fmt or "bf16"}
        out_name = name if bias is None else None
        out = self._emit("linear", (x, w), shape, out_dtype, attrs, out_name, "lin")
        if bias is None:
            return out
        if self.spec(bias).shape not in ((ws.shape[0],), (1, ws.shape[0])):
            raise ValueError(
                f"linear bias shape {self.spec(bias).shape} incompatible with N={ws.shape[0]}"
            )
        return self.alu("add", out, bias, out_dtype=out_dtype, name=name)

    def gemm(
        self, a: str, b: str, *, transpose_b: bool = False, out_dtype: str = "bf16",
        name: str | None = None,
    ) -> str:
        """a @ b, or a @ b.T with transpose_b. Leading dims broadcast as batch dims."""
        _check_float_dt(out_dtype, "gemm")
        sa, sb = self.spec(a), self.spec(b)
        if sa.dtype == "u32" or sb.dtype == "u32" or sa.ndim < 2 or sb.ndim < 2:
            raise ValueError(f"Invalid gemm operands: a={sa}, b={sb}")
        m, k = sa.shape[-2], sa.shape[-1]
        if transpose_b:
            k2, n = sb.shape[-1], sb.shape[-2]
        else:
            k2, n = sb.shape[-2], sb.shape[-1]
        if k != k2:
            raise ValueError(
                f"gemm K mismatch: a={sa.shape}, b={sb.shape}, transpose_b={transpose_b}"
            )
        batch: tuple[int, ...] = ()
        if sa.ndim > 2 or sb.ndim > 2:
            batch = _broadcast_shapes(sa.shape[:-2], sb.shape[:-2])
        attrs = {"transpose_b": bool(transpose_b)}
        return self._emit("gemm", (a, b), (*batch, m, n), out_dtype, attrs, name, "gemm")

    def alu(
        self, op: str, x: str, y: str | None = None, *, out_dtype: str | None = None,
        name: str | None = None,
    ) -> str:
        """An elementwise op: neg, abs, copy, or cast on x, or add, sub, mul, max, or min of
        x and y with broadcasting. The output is fp32 if an input is, unless out_dtype says."""
        sx = self.spec(x)
        if sx.dtype == "u32":
            raise ValueError(f"alu({op!r}) does not support u32 tensor {x!r}")
        if op in ALU_UNARY and y is None:
            dt = _check_float_dt(out_dtype or sx.dtype, f"alu({op!r})")
            return self._emit("alu", (x,), sx.shape, dt, {"op": op}, name, op)
        if op in ALU_BINARY and y is not None and self.spec(y).dtype != "u32":
            sy = self.spec(y)
            default_dt = "fp32" if (sx.dtype == "fp32" or sy.dtype == "fp32") else "bf16"
            dt = _check_float_dt(out_dtype or default_dt, f"alu({op!r})")
            shape = _broadcast_shapes(sx.shape, sy.shape)
            return self._emit("alu", (x, y), shape, dt, {"op": op}, name, op)
        raise ValueError(f"Invalid alu({op!r}, {x!r}, {y!r})")

    def sfu(self, op: str, x: str, *, out_dtype: str | None = None, name: str | None = None) -> str:
        """exp2, recip, or rsqrt, elementwise."""
        sx = self.spec(x)
        if op not in SFU_OPS or sx.dtype == "u32":
            raise ValueError(f"Invalid sfu({op!r}) on {sx}")
        dt = _check_float_dt(out_dtype or sx.dtype, f"sfu({op!r})")
        return self._emit("sfu", (x,), sx.shape, dt, {"op": op}, name, op)

    def reduce(
        self, op: str, x: str, *, axis: int = -1, keepdim: bool = True,
        out_dtype: str | None = None, name: str | None = None,
    ) -> str:
        """sum or max over one axis."""
        sx = self.spec(x)
        ax = _axis(axis, sx.ndim)
        if op not in REDUCE_OPS or sx.dtype == "u32" or not (0 <= ax < sx.ndim):
            raise ValueError(f"Invalid reduce({op!r}, axis={axis}) on {sx}")
        dt = _check_float_dt(out_dtype or sx.dtype, f"reduce({op!r})")
        if keepdim:
            shape = (*sx.shape[:ax], 1, *sx.shape[ax + 1 :])
        else:
            shape = (*sx.shape[:ax], *sx.shape[ax + 1 :]) or (1,)
        attrs = {"op": op, "axis": ax, "keepdim": bool(keepdim)}
        return self._emit("reduce", (x,), shape, dt, attrs, name, f"red_{op}")

    def gather(self, table: str, indices: str, *, name: str | None = None) -> str:
        """Rows of a 2-D table at u32 indices, one DMA per row."""
        st, si = self.spec(table), self.spec(indices)
        if st.ndim != 2 or si.dtype != "u32":
            raise ValueError(f"Invalid gather(table={st}, indices={si})")
        shape = (*si.shape, st.shape[1])
        return self._emit("gather", (table, indices), shape, st.dtype, {}, name, "gather")

    def view(self, x: str, shape: tuple[int, ...], *, name: str | None = None) -> str:
        """A reshape. One dim may be -1. A view moves no data."""
        sx, dims = self.spec(x), [int(d) for d in shape]
        neg = [i for i, d in enumerate(dims) if d == -1]
        if len(neg) > 1:
            raise ValueError(f"view allows at most one -1 dim, got {shape}")
        if neg:
            known = math.prod(d for d in dims if d != -1)
            if known <= 0 or sx.numel % known != 0:
                raise ValueError(f"Cannot view {sx.shape} as {shape}")
            dims[neg[0]] = sx.numel // known
        out_shape = check_shape(tuple(dims), "view")
        if math.prod(out_shape) != sx.numel:
            raise ValueError(f"view numel mismatch: {sx.shape} vs {out_shape}")
        return self._emit("view", (x,), out_shape, sx.dtype, {"shape": out_shape}, name, "view")

    def slice(
        self, x: str, axis: int, start: int, end: int, *, step: int = 1, name: str | None = None
    ) -> str:
        """x[start:end:step] along `axis`, with Python's clamping of start and end."""
        sx = self.spec(x)
        ax = _axis(axis, sx.ndim)
        if not (0 <= ax < sx.ndim) or step < 1:
            raise ValueError(f"Invalid slice(axis={axis}, step={step}) on {sx.shape}")
        d = sx.shape[ax]
        s0 = max(0, min(d, start if start >= 0 else d + start))
        s1 = max(0, min(d, end if end >= 0 else d + end))
        length = (s1 - s0 + step - 1) // step if s1 > s0 else 0
        if length <= 0:
            raise ValueError(f"Empty slice [{start}:{end}:{step}] on axis {ax} of {sx.shape}")
        shape = (*sx.shape[:ax], length, *sx.shape[ax + 1 :])
        attrs = {"axis": ax, "start": s0, "end": s1, "step": int(step)}
        return self._emit("slice", (x,), shape, sx.dtype, attrs, name, "slice")

    def permute(self, x: str, dims: tuple[int, ...], *, name: str | None = None) -> str:
        sx = self.spec(x)
        raw = [int(d) for d in dims]
        if any(not (-sx.ndim <= d < sx.ndim) for d in raw):
            raise ValueError(f"permute dims {dims} out of range for rank {sx.ndim}")
        perm = tuple(_axis(d, sx.ndim) for d in raw)
        if sorted(perm) != list(range(sx.ndim)):
            raise ValueError(f"Invalid permute dims {dims} for rank {sx.ndim}")
        shape = tuple(sx.shape[d] for d in perm)
        return self._emit("permute", (x,), shape, sx.dtype, {"dims": perm}, name, "perm")

    def cat(
        self, tensors: list[str] | tuple[str, ...], *, axis: int = -1, name: str | None = None
    ) -> str:
        if not tensors:
            raise ValueError("cat requires at least one tensor")
        specs = [self.spec(t) for t in tensors]
        s0 = specs[0]
        ax = _axis(axis, s0.ndim)
        mismatch = any(
            s.ndim != s0.ndim or s.dtype != s0.dtype
            or s.shape[:ax] != s0.shape[:ax] or s.shape[ax + 1 :] != s0.shape[ax + 1 :]
            for s in specs[1:]
        )
        if not (0 <= ax < s0.ndim) or mismatch:
            raise ValueError(f"Invalid cat along axis {axis}: {[s.shape for s in specs]}")
        shape = (*s0.shape[:ax], sum(s.shape[ax] for s in specs), *s0.shape[ax + 1 :])
        return self._emit("cat", tuple(tensors), shape, s0.dtype, {"axis": ax}, name, "cat")

    # --- Layer helpers, built only from the 10 ops ---

    def exp(self, x: str, *, out_dtype: str | None = None) -> str:
        """e^x as exp2(x * log2(e)), clamped to [-126, 126] so exp2 stays a normal float."""
        z = self.alu("mul", x, self.scalar(_LOG2E, "fp32"), out_dtype="fp32")
        z = self.alu("max", z, self.scalar(-126.0, "fp32"), out_dtype="fp32")
        z = self.alu("min", z, self.scalar(126.0, "fp32"), out_dtype="fp32")
        return self.sfu("exp2", z, out_dtype=out_dtype or self.spec(x).dtype)

    def sigmoid(self, x: str, *, out_dtype: str | None = None) -> str:
        """1 / (1 + e^-x)."""
        neg_x = self.alu("neg", x, out_dtype="fp32")
        e = self.exp(neg_x, out_dtype="fp32")
        denom = self.alu("add", e, self.scalar(1.0, "fp32"), out_dtype="fp32")
        return self.sfu("recip", denom, out_dtype=out_dtype or self.spec(x).dtype)

    def silu(self, x: str, *, out_dtype: str | None = None) -> str:
        gate = self.sigmoid(x, out_dtype="fp32")
        return self.alu("mul", x, gate, out_dtype=out_dtype or self.spec(x).dtype)

    def softplus(self, x: str, *, out_dtype: str | None = None) -> str:
        """log(1 + e^x) = max(x, 0) + log1p(t) with t = e^-|x|.

        log1p(t) = 2 * atanh(s) with s = t / (t + 2), summed as 2s(1 + s^2/3 + ... + s^8/9).
        """
        abs_x = self.alu("abs", x, out_dtype="fp32")
        t = self.exp(self.alu("neg", abs_x, out_dtype="fp32"), out_dtype="fp32")
        t_plus_2 = self.alu("add", t, self.scalar(2.0, "fp32"), out_dtype="fp32")
        s = self.alu("mul", t, self.sfu("recip", t_plus_2, out_dtype="fp32"), out_dtype="fp32")
        s2 = self.alu("mul", s, s, out_dtype="fp32")
        p = self.scalar(1.0 / 9.0, "fp32")
        for c in (1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0):
            p = self.alu("mul", p, s2, out_dtype="fp32")
            p = self.alu("add", p, self.scalar(c, "fp32"), out_dtype="fp32")
        relu = self.alu("max", x, self.scalar(0.0, "fp32"), out_dtype="fp32")
        two_s = self.alu("mul", s, self.scalar(2.0, "fp32"), out_dtype="fp32")
        y = self.alu("add", relu, self.alu("mul", two_s, p, out_dtype="fp32"), out_dtype="fp32")
        dt = out_dtype or self.spec(x).dtype
        return y if dt == "fp32" else self.alu("cast", y, out_dtype=dt)

    def tanh(self, x: str, *, out_dtype: str | None = None) -> str:
        """2 * sigmoid(2x) - 1."""
        two_x = self.alu("mul", x, self.scalar(2.0, "fp32"), out_dtype="fp32")
        s = self.sigmoid(two_x, out_dtype="fp32")
        two_s = self.alu("mul", s, self.scalar(2.0, "fp32"), out_dtype="fp32")
        dt = out_dtype or self.spec(x).dtype
        return self.alu("sub", two_s, self.scalar(1.0, "fp32"), out_dtype=dt)

    def gelu(self, x: str, *, out_dtype: str | None = None) -> str:
        """The tanh form: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
        x2 = self.alu("mul", x, x, out_dtype="fp32")
        x3 = self.alu("mul", x2, x, out_dtype="fp32")
        cubic = self.alu("mul", x3, self.scalar(0.044715, "fp32"), out_dtype="fp32")
        inner = self.alu("add", x, cubic, out_dtype="fp32")
        scale = self.scalar(math.sqrt(2.0 / math.pi), "fp32")
        t = self.tanh(self.alu("mul", inner, scale, out_dtype="fp32"), out_dtype="fp32")
        half_x = self.alu("mul", x, self.scalar(0.5, "fp32"), out_dtype="fp32")
        one_plus_t = self.alu("add", t, self.scalar(1.0, "fp32"), out_dtype="fp32")
        return self.alu("mul", half_x, one_plus_t, out_dtype=out_dtype or self.spec(x).dtype)

    def rmsnorm(
        self, x: str, weight: str | None = None, *, eps: float = 1e-5,
        out_dtype: str | None = None,
    ) -> str:
        """x / sqrt(mean(x^2) + eps), times weight, over the last dim."""
        sx = self.spec(x)
        dt = out_dtype or sx.dtype
        sq = self.alu("mul", x, x, out_dtype="fp32")
        sum_sq = self.reduce("sum", sq, axis=-1, keepdim=True, out_dtype="fp32")
        mean_sq = self.alu("mul", sum_sq, self.scalar(1.0 / sx.shape[-1], "fp32"), out_dtype="fp32")
        var_eps = self.alu("add", mean_sq, self.scalar(eps, "fp32"), out_dtype="fp32")
        rstd = self.sfu("rsqrt", var_eps, out_dtype="fp32")
        y = self.alu("mul", x, rstd, out_dtype="fp32" if weight is not None else dt)
        return self.alu("mul", y, weight, out_dtype=dt) if weight is not None else y

    def layernorm(
        self, x: str, weight: str | None = None, bias: str | None = None, *,
        eps: float = 1e-5, out_dtype: str | None = None,
    ) -> str:
        """(x - mean) / sqrt(var + eps), times weight, plus bias, over the last dim."""
        dt = out_dtype or self.spec(x).dtype
        inv_d = self.scalar(1.0 / self.spec(x).shape[-1], "fp32")
        total = self.reduce("sum", x, axis=-1, keepdim=True, out_dtype="fp32")
        mean = self.alu("mul", total, inv_d, out_dtype="fp32")
        xc = self.alu("sub", x, mean, out_dtype="fp32")
        sq = self.alu("mul", xc, xc, out_dtype="fp32")
        sum_sq = self.reduce("sum", sq, axis=-1, keepdim=True, out_dtype="fp32")
        var = self.alu("mul", sum_sq, inv_d, out_dtype="fp32")
        var_eps = self.alu("add", var, self.scalar(eps, "fp32"), out_dtype="fp32")
        y = self.alu("mul", xc, self.sfu("rsqrt", var_eps, out_dtype="fp32"), out_dtype="fp32")
        if weight is not None:
            y = self.alu("mul", y, weight, out_dtype="fp32")
        if bias is not None:
            y = self.alu("add", y, bias, out_dtype="fp32")
        return y if dt == "fp32" else self.alu("cast", y, out_dtype=dt)

    def softmax(self, x: str, *, axis: int = -1, out_dtype: str | None = None) -> str:
        """e^(x - max) / sum(e^(x - max)) along `axis`."""
        peak = self.reduce("max", x, axis=axis, keepdim=True, out_dtype="fp32")
        ex = self.exp(self.alu("sub", x, peak, out_dtype="fp32"), out_dtype="fp32")
        total = self.reduce("sum", ex, axis=axis, keepdim=True, out_dtype="fp32")
        inv = self.sfu("recip", total, out_dtype="fp32")
        return self.alu("mul", ex, inv, out_dtype=out_dtype or self.spec(x).dtype)

    def rope(self, x: str, cos: str, sin: str, *, out_dtype: str | None = None) -> str:
        """Rotary embedding in the split-halves form: [x0*c - x1*s, x1*c + x0*s]."""
        sx, d = self.spec(x), self.spec(x).shape[-1]
        if d % 2 != 0:
            raise ValueError(f"rope requires even head dim, got {d}")
        half, dt = d // 2, out_dtype or sx.dtype
        x0, x1 = self.slice(x, -1, 0, half), self.slice(x, -1, half, d)
        c0 = self.slice(cos, -1, 0, half) if self.spec(cos).shape[-1] == d else cos
        s0 = self.slice(sin, -1, 0, half) if self.spec(sin).shape[-1] == d else sin
        x0c = self.alu("mul", x0, c0, out_dtype="fp32")
        x1s = self.alu("mul", x1, s0, out_dtype="fp32")
        first = self.alu("sub", x0c, x1s, out_dtype=dt)
        x1c = self.alu("mul", x1, c0, out_dtype="fp32")
        x0s = self.alu("mul", x0, s0, out_dtype="fp32")
        second = self.alu("add", x1c, x0s, out_dtype=dt)
        return self.cat([first, second], axis=-1)

    def swiglu(
        self, x: str, w_gate: str, w_up: str, w_down: str, *, fmt: str | None = None,
        out_dtype: str = "bf16",
    ) -> str:
        """(silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T."""
        gate = self.linear(x, w_gate, fmt=fmt, out_dtype="bf16")
        gate = self.silu(gate, out_dtype="bf16")
        up = self.linear(x, w_up, fmt=fmt, out_dtype="bf16")
        hidden = self.alu("mul", gate, up, out_dtype="bf16")
        return self.linear(hidden, w_down, fmt=fmt, out_dtype=out_dtype)

    def sdpa(
        self, q: str, k: str, v: str, *, scale: float | None = None, attn_mask: str | None = None,
        is_causal: bool = False, align_right: bool = False, out_dtype: str | None = None,
    ) -> str:
        """softmax(q @ k.T * scale + mask) @ v, over [..., heads, seq, head_dim] inputs.

        With fewer k/v heads than q heads, each k/v head serves a group of q heads.
        """
        sq, sk, sv = self.spec(q), self.spec(k), self.spec(v)
        if sq.ndim < 3 or sk.ndim != sq.ndim or sv.ndim != sq.ndim:
            raise ValueError(
                f"sdpa requires >= 3D q/k/v with matching rank, got {sq.shape}, {sk.shape}, "
                f"{sv.shape}"
            )
        hq, sq_len, hd = sq.shape[-3], sq.shape[-2], sq.shape[-1]
        hkv, sk_len = sk.shape[-3], sk.shape[-2]
        if hq != hkv:
            if hq % hkv != 0:
                raise ValueError(f"sdpa head mismatch: hq={hq}, hkv={hkv}")
            k = self._repeat_heads(k, hq // hkv)
            v = self._repeat_heads(v, hq // hkv)
        qk = self.gemm(q, k, transpose_b=True, out_dtype="fp32")
        scale_c = self.scalar(float(1.0 / math.sqrt(hd) if scale is None else scale), "fp32")
        scores = self.alu("mul", qk, scale_c, out_dtype="fp32")
        # With align_right, query i sits at key position i + (sk_len - sq_len).
        k_diag = (1 + sk_len - sq_len) if align_right else 1
        if is_causal and k_diag < sk_len:
            shape = (1,) * (sq.ndim - 2) + (sq_len, sk_len)
            mask = np.triu(np.full(shape, -1e9, dtype=np.float32), k=k_diag)
            causal = self.const(self._fresh("causal"), mask, dtype="fp32")
            scores = self.alu("add", scores, causal, out_dtype="fp32")
        if attn_mask is not None:
            scores = self.alu("add", scores, attn_mask, out_dtype="fp32")
        probs = self.softmax(scores, axis=-1, out_dtype="bf16")
        return self.gemm(probs, v, transpose_b=False, out_dtype=out_dtype or sq.dtype)

    def _repeat_heads(self, x: str, rep: int) -> str:
        """[..., h, s, d] -> [..., h * rep, s, d], each head repeated rep times in a row."""
        sx = self.spec(x)
        *lead, h, s, d = sx.shape
        grouped = self.view(x, (*lead, h, 1, s, d))
        return self.view(self.cat([grouped] * rep, axis=-3), (*lead, h * rep, s, d))

    def conv2d(
        self, x: str, w_data: np.ndarray, bias: str | None = None, *,
        stride: tuple[int, int] = (1, 1), padding: tuple[int, int] = (0, 0),
        dilation: tuple[int, int] = (1, 1), groups: int = 1, fmt: str | None = None,
        out_dtype: str = "bf16",
    ) -> str:
        """2-D convolution on NCHW x, as sliced patches.

        Depthwise convs multiply each patch by a per-channel const. Other convs gather the
        patches into columns and run one linear per group.
        """
        _check_float_dt(out_dtype, "conv2d")
        sx, w = self.spec(x), np.ascontiguousarray(w_data, dtype=np.float32)
        if sx.ndim != 4 or w.ndim != 4:
            raise ValueError(f"conv2d expects 4D x and w, got {sx.shape} and {w.shape}")
        b, cin, h, wi = sx.shape
        cout, cin_g, kh, kw = w.shape
        sh, sw = int(stride[0]), int(stride[1])
        ph, pw = int(padding[0]), int(padding[1])
        dh, dw = int(dilation[0]), int(dilation[1])
        if sh <= 0 or sw <= 0 or dh <= 0 or dw <= 0 or groups <= 0 or ph < 0 or pw < 0:
            raise ValueError(
                f"Invalid conv2d params: stride={stride}, padding={padding}, "
                f"dilation={dilation}, groups={groups}"
            )
        hout = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        wout = (wi + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if cin != cin_g * groups or cout % groups != 0 or hout <= 0 or wout <= 0:
            raise ValueError(f"Invalid conv2d x={sx.shape}, w={w.shape}, groups={groups}")
        xp = x
        if ph > 0:
            zeros = np.zeros((b, cin, ph, wi), dtype=np.float32)
            z = self.const(self._fresh("padh"), zeros, dtype=sx.dtype)
            xp = self.cat([z, xp, z], axis=2)
        if pw > 0:
            zeros = np.zeros((b, cin, h + 2 * ph, pw), dtype=np.float32)
            z = self.const(self._fresh("padw"), zeros, dtype=sx.dtype)
            xp = self.cat([z, xp, z], axis=3)
        # One [b, cin, hout, wout] patch per kernel position.
        patches = []
        for ky in range(kh):
            for kx in range(kw):
                rows = self.slice(xp, 2, ky * dh, ky * dh + (hout - 1) * sh + 1, step=sh)
                patches.append(self.slice(rows, 3, kx * dw, kx * dw + (wout - 1) * sw + 1, step=sw))
        if groups == cin == cout:
            out = self._depthwise(patches, w, kw, out_dtype)
        else:
            cg_out, outs = cout // groups, []
            for gi in range(groups):
                if groups == 1:
                    group = patches
                else:
                    group = [self.slice(p, 1, gi * cin_g, (gi + 1) * cin_g) for p in patches]
                cols = group[0] if len(group) == 1 else self.cat(group, axis=1)
                col = self.permute(cols, (0, 2, 3, 1))
                w_group = w[gi * cg_out : (gi + 1) * cg_out].transpose(0, 2, 3, 1)
                w_group = w_group.reshape(cg_out, cin_g * kh * kw)
                wn = self.weight(self._fresh("convw"), w_group, fmt=fmt or "bf16")
                y = self.linear(col, wn, fmt=fmt or "bf16", out_dtype=out_dtype)
                outs.append(self.permute(y, (0, 3, 1, 2)))
            out = outs[0] if groups == 1 else self.cat(outs, axis=1)
        if bias is None:
            return out
        return self.alu("add", out, self.view(bias, (1, cout, 1, 1)), out_dtype=out_dtype)

    def _depthwise(self, patches: list[str], w: np.ndarray, kw: int, out_dtype: str) -> str:
        """Sum of patch * w[:, 0, ky, kx] over kernel positions, for a depthwise conv."""
        cout = w.shape[0]
        acc: str | None = None
        for idx, patch in enumerate(patches):
            w_pos = w[:, 0, idx // kw, idx % kw].reshape(1, cout, 1, 1)
            w_const = self.const(self._fresh("dw"), w_pos, dtype="fp32")
            term = self.alu("mul", patch, w_const, out_dtype="fp32")
            acc = term if acc is None else self.alu("add", acc, term, out_dtype="fp32")
        assert acc is not None
        return acc if out_dtype == "fp32" else self.alu("cast", acc, out_dtype=out_dtype)
