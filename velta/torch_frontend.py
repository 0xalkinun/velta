"""Zero-rewrite PyTorch frontend (`velta.compile` & `velta.torch_backend`).

Captures standard PyTorch / HuggingFace `nn.Module`s via `torch.export` into
Velta's canonical 27-op SSA Tile IR, runs all 3 deterministic compiler passes
(fusion + auto G=32 quantization, liveness SRAM allocation, double-buffered ISA
emission + compile-time 0-bank-conflict proof), and executes on any VeltaBackend.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Callable
import warnings
import weakref
import numpy as np
import torch
import torch.nn as nn
from torch.export.graph_signature import OutputKind
from torch.utils import _pytree as pytree

from velta.compiler import BankConflictProof, CompiledGraph, _decode_typed, _elem_bytes, compile_graph
from velta.ir import IRGraph
from velta.runtime import SimBackend, VeltaBackend
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig

aten = torch.ops.aten
_LAZY = object()

_NOOP_OPS = {aten.contiguous.default, aten.detach.default, aten.detach_.default, aten.clone.default, aten.alias.default}
_CAST_OPS = {aten.to.dtype, aten.to.dtype_layout, aten._to_copy.default}
_VIEW_OPS = {
    aten.view.default, aten.reshape.default, aten._unsafe_view.default, aten.squeeze.default,
    aten.squeeze.dim, aten.squeeze.dims, aten.unsqueeze.default, aten.flatten.using_ints,
}
_UNARY_EW = {aten.silu.default: "silu", aten.gelu.default: "gelu", aten.relu.default: "relu", aten.sigmoid.default: "sigmoid", aten.exp.default: "exp"}
_RED_OPS = {aten.sum.dim_IntList: "sum", aten.amax.default: "max", aten.mean.dim: "mean", aten.sum.default: "sum", aten.mean.default: "mean"}
_FULL_RED_OPS = {aten.sum.default, aten.mean.default}
_ADD_OPS = {aten.add.Tensor, aten.add.Scalar}
_SUB_OPS = {aten.sub.Tensor, aten.sub.Scalar}
_MUL_OPS = {aten.mul.Tensor, aten.mul.Scalar}
_DIV_OPS = {aten.div.Tensor, aten.div.Scalar, aten.true_divide.Tensor, aten.true_divide.Scalar}
_BIN_MAP = {
    **{op: ("add", False) for op in _ADD_OPS}, **{op: ("sub", False) for op in _SUB_OPS},
    **{op: ("sub", True) for op in (aten.rsub.Scalar, aten.rsub.Tensor)}, **{op: ("mul", False) for op in _MUL_OPS},
}


def _ir_dtype(dt: torch.dtype) -> str:
    if dt.is_floating_point:
        return "bf16"
    if dt.is_complex:
        raise NotImplementedError(f"Complex dtype {dt} is not supported on Velta")
    return "u32"


def _to_np(t: torch.Tensor, ir_dt: str) -> np.ndarray:
    a = t.detach().cpu()
    return np.ascontiguousarray(a.to(torch.int64).numpy().astype(np.uint32) if ir_dt == "u32" else a.to(torch.float32).numpy())


def _meta_tensor(n: Any) -> torch.Tensor | None:
    v = n.meta.get("val") if isinstance(n, torch.fx.Node) else None
    return v if isinstance(v, torch.Tensor) else None


def _node_shape(n: Any) -> tuple[int, ...] | None:
    v = _meta_tensor(n)
    return tuple(int(d) for d in v.shape) if v is not None else None


def _node_dtype(n: Any) -> torch.dtype | None:
    v = _meta_tensor(n)
    return v.dtype if v is not None else None


def _is_call(n: Any, tgt: Any) -> bool:
    if not (isinstance(n, torch.fx.Node) and n.op == "call_function"):
        return False
    return n.target in tgt if isinstance(tgt, (set, tuple)) else n.target == tgt


def _unwrap_float_noop(n: Any) -> Any:
    while isinstance(n, torch.fx.Node) and n.op == "call_function":
        if n.target in _NOOP_OPS:
            n = n.args[0]
        elif n.target in _CAST_OPS:
            sd, dd = _node_dtype(n.args[0]), _node_dtype(n)
            if sd is not None and dd is not None and sd.is_floating_point and dd.is_floating_point:
                n = n.args[0]
            else:
                break
        else:
            break
    return n


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _const_scalar(arg: Any, const_vals: dict[str, Any], *, positive_only: bool = False) -> float | None:
    val: float | None = None
    if _is_num(arg):
        val = float(arg)
    elif isinstance(arg, torch.fx.Node) and arg.name in const_vals:
        v = const_vals[arg.name]
        if _is_num(v):
            val = float(v)
        elif isinstance(v, torch.Tensor) and v.numel() == 1:
            val = float(v.item())
    if val is None or (positive_only and val <= 0):
        return None
    return val


_IMPURE_ATEN_OPS = frozenset({
    "rand", "randn", "randint", "randperm", "rand_like", "randn_like", "randint_like",
    "bernoulli", "normal", "uniform", "multinomial", "exponential", "geometric",
    "cauchy", "log_normal", "poisson", "random",
    "dropout", "native_dropout", "feature_dropout", "rrelu_with_noise",
    "empty", "empty_strided", "empty_like", "new_empty", "new_empty_strided",
})


def _is_impure_op(target: Any) -> bool:
    pkt = getattr(target, "overloadpacket", None)
    name = getattr(pkt, "__name__", None) or getattr(target, "__name__", str(target))
    if name.startswith("aten."):
        name = name.split(".")[1]
    base = name.removesuffix("_functional").rstrip("_")
    return name in _IMPURE_ATEN_OPS or base in _IMPURE_ATEN_OPS


def _hw_rmsnorm_eps(eps: float) -> float | None:
    """Map decimal powers 1e-1..1e-12 to hardware RMSNORM eps (1e-9..1e-12 clamped to 1e-8)."""
    if not (1e-12 <= eps <= 1e-1):
        return None
    lg = -math.log10(eps)
    if abs(lg - round(lg)) >= 1e-3:
        return None
    return 10.0 ** (-min(8, int(round(lg))))


def _chain(start: Any, stop: Any) -> set[torch.fx.Node]:
    out: set[torch.fx.Node] = set()
    cur = start
    while cur != stop and isinstance(cur, torch.fx.Node):
        out.add(cur)
        cur = cur.args[0]
    return out


def _no_ext_users(internal: set[torch.fx.Node], n_out: torch.fx.Node) -> bool:
    allowed = internal | {n_out}
    return not any(
        any(u not in allowed and u.target != aten._assert_tensor_metadata.default for u in nd.users)
        for nd in internal
    )


def _const_fold(ep: torch.export.ExportedProgram, seeds: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Evaluate pure subgraphs depending only on non-mutated buffers / lifted constants."""
    consts: dict[str, Any] = dict(seeds)
    with torch.no_grad():
        for node in ep.graph.nodes:
            if node.op != "call_function" or node.target == aten._assert_tensor_metadata.default or not callable(node.target):
                continue
            leaves, _ = pytree.tree_flatten((node.args, node.kwargs))
            if not any(isinstance(v, torch.fx.Node) and v.name not in consts for v in leaves):
                args_r, kw_r = pytree.tree_map(lambda v: consts[v.name] if isinstance(v, torch.fx.Node) else v, (node.args, node.kwargs))
                if node.target in (aten.dropout.default, aten.native_dropout.default):
                    p = float(args_r[1]) if len(args_r) > 1 else float(kw_r.get("p", 0.0))
                    training = bool(args_r[2]) if len(args_r) > 2 else bool(kw_r.get("train", kw_r.get("training", False)))
                    if training and p > 0.0:
                        raise NotImplementedError("Training-mode dropout is not supported; call model.eval() first")
                    val = node.target(*args_r, **kw_r)
                    if isinstance(val, (torch.Tensor, tuple, list, int, float, bool)):
                        consts[node.name] = val
                    continue
                if _is_impure_op(node.target):
                    raise NotImplementedError(
                        f"Nondeterministic or uninitialized op {node.target} cannot be constant-folded on Velta"
                    )
                val = node.target(*args_r, **kw_r)
                if isinstance(val, (torch.Tensor, tuple, list, int, float, bool)):
                    consts[node.name] = val
    return consts


def _match_norm_patterns(
    ep: torch.export.ExportedProgram, const_vals: dict[str, Any], param_names: set[str]
) -> tuple[
    dict[str, tuple[torch.fx.Node, torch.fx.Node | None, float, float]],
    dict[str, tuple[torch.fx.Node, float, bool]],
    set[str],
]:
    """Pre-pass pattern matcher for HF/Gemma decomposed RMSNorm and L2-norm (`F.normalize` & rsqrt/sqrt-sum)."""
    rms_matches: dict[str, tuple[torch.fx.Node, torch.fx.Node | None, float, float]] = {}
    l2_matches: dict[str, tuple[torch.fx.Node, float, bool]] = {}
    skip: set[str] = set()

    def _unwrap_into(node: Any, acc: set[torch.fx.Node]) -> Any:
        u = _unwrap_float_noop(node)
        acc.update(_chain(node, u))
        return u

    def _match_gemma_weight(w_c: torch.fx.Node, w_shp: tuple[int, ...]) -> tuple[torch.fx.Node, float, set[torch.fx.Node]] | None:
        extra: set[torch.fx.Node] = set()
        w_u = _unwrap_into(w_c, extra)
        if not (_is_call(w_u, _ADD_OPS) and len(w_u.args) >= 2):
            return None
        alpha = float(w_u.kwargs.get("alpha", 1.0))
        wa, wb = w_u.args[0], w_u.args[1]
        for p_arg, sc_arg, mult in ((wa, wb, alpha), (wb, wa, 1.0 if alpha == 1.0 else 0.0)):
            if mult == 0.0:
                continue
            sv = _const_scalar(sc_arg, const_vals)
            if sv is None or not isinstance(p_arg, torch.fx.Node):
                continue
            p_node = _unwrap_float_noop(p_arg)
            if isinstance(p_node, torch.fx.Node) and p_node.name in param_names and _node_shape(p_node) == w_shp:
                return p_node, sv * mult, (extra | {w_u} | _chain(p_arg, p_node))
        return None

    def _match_rsqrt_core(n_core: Any, red_tgt: Any) -> tuple[torch.fx.Node, float, set[torch.fx.Node]] | None:
        if not (isinstance(n_core, torch.fx.Node) and n_core.op == "call_function" and len(n_core.args) == 2):
            return None
        ma, mb = n_core.args
        if not (isinstance(ma, torch.fx.Node) and isinstance(mb, torch.fx.Node)):
            return None
        if n_core.target == aten.mul.Tensor:
            cands = ((ma, mb, aten.rsqrt.default), (mb, ma, aten.rsqrt.default))
        elif n_core.target in (aten.div.Tensor, aten.true_divide.Tensor):
            cands = ((ma, mb, aten.sqrt.default),)
        else:
            return None
        for x_in, den, fn_tgt in cands:
            extra: set[torch.fx.Node] = set()
            cur = _unwrap_into(den, extra)
            if _is_call(cur, aten.expand.default):
                extra.add(cur)
                cur = _unwrap_into(cur.args[0], extra)
            if not _is_call(cur, fn_tgt):
                continue
            n_add = _unwrap_into(cur.args[0], extra)
            if not _is_call(n_add, _ADD_OPS):
                continue
            alpha = float(n_add.kwargs.get("alpha", 1.0))
            aa, ab = n_add.args[0], n_add.args[1]
            ev_b = _const_scalar(ab, const_vals, positive_only=True)
            ev_a = _const_scalar(aa, const_vals, positive_only=True)
            if isinstance(aa, torch.fx.Node) and ev_b is not None:
                n_red, eps = aa, ev_b * alpha
            elif isinstance(ab, torch.fx.Node) and ev_a is not None and alpha == 1.0:
                n_red, eps = ab, ev_a
            else:
                continue
            n_red = _unwrap_into(n_red, extra)
            eps_hw = _hw_rmsnorm_eps(eps)
            if eps_hw is None or not _is_call(n_red, red_tgt):
                continue
            n_pow = _unwrap_into(n_red.args[0], extra)
            rdims = n_red.args[1] if len(n_red.args) > 1 else [-1]
            keepdim = n_red.args[2] if len(n_red.args) > 2 else False
            x_orig = _unwrap_float_noop(x_in)
            x_shp = _node_shape(x_orig)
            if not (
                isinstance(n_pow, torch.fx.Node) and n_pow.op == "call_function" and keepdim
                and isinstance(rdims, (list, tuple)) and len(rdims) == 1 and x_shp is not None
                and _node_shape(n_core) == x_shp and rdims[0] in (-1, len(x_shp) - 1)
            ):
                continue
            if n_pow.target == aten.pow.Tensor_Scalar and n_pow.args[1] == 2:
                x_pow = _unwrap_float_noop(n_pow.args[0])
                if x_pow != x_orig:
                    continue
                pow_ch = _chain(n_pow.args[0], x_orig)
            elif n_pow.target == aten.mul.Tensor and _unwrap_float_noop(n_pow.args[0]) == _unwrap_float_noop(n_pow.args[1]):
                x_pow = _unwrap_float_noop(n_pow.args[0])
                if x_pow != x_orig:
                    continue
                pow_ch = _chain(n_pow.args[0], x_orig) | _chain(n_pow.args[1], x_orig)
            else:
                continue
            return x_orig, eps_hw, ({n_pow, n_red, n_add, cur} | extra | _chain(x_in, x_orig) | pow_ch)
        return None

    for n_out in ep.graph.nodes:
        if n_out.op != "call_function" or len(n_out.args) != 2:
            continue
        a, b = n_out.args
        if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
            continue
        if n_out.target == aten.mul.Tensor:
            matched_rms = False
            for w_c, norm_c in ((a, b), (b, a)):
                w_shp = _node_shape(w_c)
                if w_shp is None or len(w_shp) != 1:
                    continue
                n_mx = _unwrap_float_noop(norm_c)
                core = _match_rsqrt_core(n_mx, aten.mean.dim)
                if core is None:
                    continue
                x_orig, eps, core_int = core
                x_shp = _node_shape(x_orig)
                internal = core_int | {n_mx} | _chain(norm_c, n_mx)
                if x_shp is None or x_shp[-1] != w_shp[0] or w_c in internal or _unwrap_float_noop(w_c) in internal:
                    continue
                gm = _match_gemma_weight(w_c, w_shp)
                if gm is not None and _no_ext_users(internal | gm[2], n_out):
                    rms_matches[n_out.name] = (x_orig, gm[0], eps, gm[1])
                    skip.update(nd.name for nd in (internal | gm[2]))
                    matched_rms = True
                    break
                if _no_ext_users(internal, n_out):
                    rms_matches[n_out.name] = (x_orig, w_c, eps, 0.0)
                    skip.update(nd.name for nd in internal)
                    matched_rms = True
                    break
            if not matched_rms:
                core = _match_rsqrt_core(n_out, aten.sum.dim_IntList)
                if core is not None and _node_shape(n_out) == _node_shape(core[0]) and _no_ext_users(core[2], n_out):
                    l2_matches[n_out.name] = (core[0], core[1], True)
                    skip.update(nd.name for nd in core[2])
        elif n_out.target in (aten.div.Tensor, aten.true_divide.Tensor):
            # Pattern A: F.normalize(x, p=2, dim=-1, eps) -> div(x, [expand]([clamp_min](linalg_vector_norm(x, 2, [-1], True), eps)))
            internal_a: set[torch.fx.Node] = set()
            cur = _unwrap_into(b, internal_a)
            if _is_call(cur, aten.expand.default):
                internal_a.add(cur)
                cur = _unwrap_into(cur.args[0], internal_a)
            eps = 1e-6
            ok_a = True
            if _is_call(cur, (aten.clamp_min.default, aten.clamp.default)):
                lo = _const_scalar(cur.args[1], const_vals, positive_only=True) if len(cur.args) > 1 else None
                hi = cur.args[2] if (cur.target == aten.clamp.default and len(cur.args) > 2) else None
                if lo is None or hi is not None or lo > 1e-3:
                    ok_a = False
                else:
                    eps = lo
                    internal_a.add(cur)
                    cur = _unwrap_into(cur.args[0], internal_a)
            matched_a = False
            if ok_a and _is_call(cur, aten.linalg_vector_norm.default):
                ord_v = cur.args[1] if len(cur.args) > 1 else cur.kwargs.get("ord", 2.0)
                dims = cur.args[2] if len(cur.args) > 2 else cur.kwargs.get("dim")
                keepdim = bool(cur.args[3] if len(cur.args) > 3 else cur.kwargs.get("keepdim", False))
                x_orig, x_norm = _unwrap_float_noop(a), _unwrap_float_noop(cur.args[0])
                x_shp = _node_shape(x_orig)
                if (
                    ord_v in (None, 2, 2.0) and keepdim and x_orig == x_norm and x_shp is not None
                    and _node_shape(n_out) == x_shp
                    and isinstance(dims, (list, tuple)) and len(dims) == 1 and dims[0] in (-1, len(x_shp) - 1)
                ):
                    internal_a |= {cur} | _chain(a, x_orig) | _chain(cur.args[0], x_orig)
                    if _no_ext_users(internal_a, n_out):
                        l2_matches[n_out.name] = (x_orig, eps, False)
                        skip.update(nd.name for nd in internal_a)
                        matched_a = True
            if not matched_a:
                core = _match_rsqrt_core(n_out, aten.sum.dim_IntList)
                if core is not None and _node_shape(n_out) == _node_shape(core[0]) and _no_ext_users(core[2], n_out):
                    l2_matches[n_out.name] = (core[0], core[1], True)
                    skip.update(nd.name for nd in core[2])

    # Pass 2: unweighted RMSNorm (`x / sqrt(mean(x^2) + eps)` or `x * rsqrt(mean(x^2) + eps)`)
    for n_out in ep.graph.nodes:
        if n_out.op != "call_function" or n_out.name in skip or n_out.name in rms_matches or n_out.name in l2_matches:
            continue
        if n_out.target in (aten.mul.Tensor, aten.div.Tensor, aten.true_divide.Tensor):
            core = _match_rsqrt_core(n_out, aten.mean.dim)
            if core is not None and _no_ext_users(core[2], n_out):
                rms_matches[n_out.name] = (core[0], None, core[1], 0.0)
                skip.update(nd.name for nd in core[2])
    return rms_matches, l2_matches, skip


def _expand_to_shape(g: IRGraph, t: str, target: tuple[int, ...]) -> str:
    """Materialize singleton broadcasts to `target` using view + cat."""
    cur, shp = t, g.tensors[t].shape
    if shp == target:
        return cur
    if len(shp) < len(target):
        shp = (1,) * (len(target) - len(shp)) + shp
        cur = g.view(cur, shp)
    elif len(shp) > len(target):
        raise ValueError(f"Cannot expand {shp} to {target}")
    for d, (ds, dt) in enumerate(zip(shp, target)):
        if ds != dt:
            if ds != 1:
                raise ValueError(f"Incompatible expand dim {d}: {shp} -> {target}")
            cur = g.cat([cur] * dt, dim=d)
    return cur


def _perm_or_view(g: IRGraph, ix: str, pm: tuple[int, ...]) -> str:
    shp = g.tensors[ix].shape
    out_shp = tuple(shp[p] for p in pm)
    ns = [p for p in pm if shp[p] > 1]
    return (ix if out_shp == shp else g.view(ix, out_shp)) if ns == sorted(ns) else g.permute(ix, pm)


class _TorchLowerer:
    """Table-driven ATen FX -> canonical Velta IRGraph lowerer."""

    def __init__(self, ep: torch.export.ExportedProgram, name: str) -> None:
        self.ep, self.sig, self.g = ep, ep.graph_signature, IRGraph(name=name)
        self.param_t: dict[str, torch.Tensor] = {}
        self.seeds: dict[str, torch.Tensor] = {}
        self.state_by_fqn: dict[str, str] = {}
        self.state_dtypes: dict[str, torch.dtype] = {}
        self.user_in_names: list[str] = []
        self.user_in_shapes: list[tuple[int, ...]] = []
        self.env: dict[str, Any] = {}
        self.lazy_t: dict[str, torch.fx.Node] = {}
        self.vec_cache: dict[tuple[int, float], str] = {}
        self.c_cache: dict[str, str] = {}
        self.w_cache: dict[Any, Any] = {}
        self.idx_bounds: dict[str, list[tuple[tuple[Any, ...], int]]] = {}
        self._tracked_idx_irs: set[str] = set()
        self.nhwc: set[str] = set()
        self._nchw_cache: dict[str, str] = {}
        self._nhwc_cache: dict[str, str] = {}
        self._init_placeholders()
        self.const_vals = _const_fold(ep, self.seeds)
        self.rmsnorm_matches, self.l2norm_matches, self.skip_nodes = _match_norm_patterns(ep, self.const_vals, set(self.param_t))

    def _init_placeholders(self) -> None:
        sig, ep, g = self.sig, self.ep, self.g
        mut_fqns = set(sig.buffers_to_mutate.values())
        for node in ep.graph.nodes:
            if node.op != "placeholder":
                continue
            pn = node.name
            if pn in sig.inputs_to_parameters:
                self.param_t[pn] = ep.state_dict[sig.inputs_to_parameters[pn]].detach().cpu()
            elif pn in sig.inputs_to_buffers:
                fqn = sig.inputs_to_buffers[pn]
                tb = (ep.state_dict[fqn] if fqn in ep.state_dict else ep.constants[fqn]).detach().cpu()
                if fqn in mut_fqns:
                    dt, shp = _ir_dtype(tb.dtype), (tuple(int(d) for d in tb.shape) or (1,))
                    self.state_dtypes[fqn] = tb.dtype
                    self.env[pn] = self.state_by_fqn[fqn] = g.state(pn, shp, dtype=dt, init=_to_np(tb, dt).reshape(shp))
                else:
                    self.seeds[pn] = tb
            elif pn in sig.inputs_to_lifted_tensor_constants:
                self.seeds[pn] = ep.constants[sig.inputs_to_lifted_tensor_constants[pn]].detach().cpu()
            elif pn in sig.user_inputs:
                v = node.meta["val"]
                orig_shp = tuple(int(d) for d in v.shape)
                self.env[pn] = g.input(pn, orig_shp or (1,), dtype=_ir_dtype(v.dtype))
                self.user_in_names.append(pn)
                self.user_in_shapes.append(orig_shp)
            else:
                raise NotImplementedError(f"Unsupported ExportedProgram placeholder: {pn!r}")

    # --- IR value, scalar & guard helpers ---

    def _const_vec(self, dim: int, val: float) -> str:
        key = (dim, float(val))
        if key not in self.vec_cache:
            tag = f"%sc_{len(self.vec_cache)}" if dim == 1 else f"%cv_{len(self.vec_cache)}_{dim}"
            self.vec_cache[key] = self.g.const(tag, np.full((dim,), float(val), dtype=np.float32), dtype="bf16")
        return self.vec_cache[key]

    def _sc(self, val: float) -> str:
        return self._const_vec(1, val)

    def _static_scalar(self, arg: Any) -> float | None:
        return None if (isinstance(arg, torch.fx.Node) and arg.name in self.env) else _const_scalar(arg, self.const_vals)

    def _row(self, t: str, i: int, shp: tuple[int, ...]) -> str:
        return self.g.view(self.g.slice(t, 0, i, i + 1), shp)

    def _as_ir_array(self, t: torch.Tensor) -> tuple[np.ndarray, str]:
        dt = _ir_dtype(t.dtype)
        arr = _to_np(t, dt)
        return (arr.reshape(1) if arr.ndim == 0 else arr), dt

    def _mat_const(self, cn: str, t: torch.Tensor) -> str:
        if cn not in self.c_cache:
            arr, dt = self._as_ir_array(t)
            self.c_cache[cn] = self.g.const(f"%c_{cn}", arr, dtype=dt)
        return self.c_cache[cn]

    def _param_ir(self, pn: str) -> str:
        if pn not in self.env:
            arr, dt = self._as_ir_array(self.param_t[pn])
            self.env[pn] = self.g.weight(pn, arr, dtype=dt)
        return self.env[pn]

    def _ir_raw(self, arg: Any) -> str:
        if isinstance(arg, torch.fx.Node):
            nm = arg.name
            if nm in self.env:
                return self.env[nm]
            if nm in self.lazy_t:
                self.env[nm] = self.g.transpose(self._ir(self.lazy_t[nm]), -2, -1)
                return self.env[nm]
            if nm in self.param_t:
                return self._param_ir(nm)
            if nm in self.const_vals:
                cv = self.const_vals[nm]
                if isinstance(cv, torch.Tensor):
                    return self._mat_const(nm, cv)
                if _is_num(cv):
                    return self._sc(float(cv))
            raise KeyError(f"Unlowered FX node referenced: {nm!r}")
        if _is_num(arg):
            return self._sc(float(arg))
        raise NotImplementedError(f"Cannot convert argument to Velta IR tensor: {type(arg).__name__}")

    def _as_nchw(self, ir_name: str) -> str:
        if ir_name not in self.nhwc:
            return ir_name
        if ir_name not in self._nchw_cache:
            self._nchw_cache[ir_name] = _perm_or_view(self.g, ir_name, (0, 3, 1, 2))
        return self._nchw_cache[ir_name]

    def _as_nhwc(self, arg: Any) -> str:
        ix = self._ir_raw(arg)
        if ix in self.nhwc:
            return ix
        if len(self.g.tensors[ix].shape) != 4:
            raise ValueError(f"Expected 4D NCHW tensor for NHWC conversion, got {self.g.tensors[ix].shape}")
        if ix not in self._nhwc_cache:
            nh = _perm_or_view(self.g, ix, (0, 2, 3, 1))
            self.nhwc.add(nh)
            self._nhwc_cache[ix] = nh
        return self._nhwc_cache[ix]

    def _is_nhwc_arg(self, arg: Any) -> bool:
        if isinstance(arg, torch.fx.Node) and arg.name in self.env:
            v = self.env[arg.name]
            return isinstance(v, str) and v in self.nhwc
        return False

    def _ir(self, arg: Any) -> str:
        return self._as_nchw(self._ir_raw(arg))

    def _require_float(self, op_ctx: str, *names: str) -> None:
        for tname in names:
            dt = self.g.tensors[tname].dtype
            if dt not in ("bf16", "fp32"):
                raise NotImplementedError(f"Floating-point op {op_ctx} does not support non-floating tensor {tname!r} (dtype={dt!r})")

    def _align_shape(self, ir_name: str, node: torch.fx.Node) -> str:
        shp = _node_shape(node)
        if shp:
            cur = self.g.tensors[ir_name].shape
            if cur != shp and int(math.prod(cur)) == int(math.prod(shp)):
                return self.g.view(ir_name, shp)
        return ir_name

    def _root_user_input(self, arg: Any) -> tuple[str, tuple[Any, ...]] | None:
        cur = arg
        rev_steps: list[tuple[Any, ...]] = []
        has_narrow = False
        while isinstance(cur, torch.fx.Node):
            if cur.op == "placeholder" and cur.name in self.user_in_names:
                return cur.name, (tuple(reversed(rev_steps)) if has_narrow else ())
            if cur.op != "call_function":
                break
            t = cur.target
            if t in (_NOOP_OPS | _CAST_OPS):
                cur = cur.args[0]
            elif t in _VIEW_OPS:
                shp = _node_shape(cur)
                if shp is None:
                    break
                rev_steps.append(("view", shp))
                cur = cur.args[0]
            elif t == aten.expand.default:
                shp = _node_shape(cur)
                if shp is None:
                    break
                rev_steps.append(("expand", shp))
                cur = cur.args[0]
            elif t == aten.t.default:
                rev_steps.append(("t",))
                cur = cur.args[0]
            elif t == aten.transpose.int:
                rev_steps.append(("transpose", int(cur.args[1]), int(cur.args[2])))
                cur = cur.args[0]
            elif t == aten.permute.default:
                rev_steps.append(("permute", tuple(int(p) for p in cur.args[1])))
                cur = cur.args[0]
            elif t == aten.repeat_interleave.self_int:
                dim_a = None if (len(cur.args) <= 2 or cur.args[2] is None) else int(cur.args[2])
                rev_steps.append(("repeat_interleave", int(cur.args[1]), dim_a))
                cur = cur.args[0]
            elif t == aten.slice.Tensor:
                d = int(cur.args[1]) if len(cur.args) > 1 else 0
                st = None if (len(cur.args) <= 2 or cur.args[2] is None) else int(cur.args[2])
                en = None if (len(cur.args) <= 3 or cur.args[3] is None) else int(cur.args[3])
                sp = 1 if len(cur.args) <= 4 else int(cur.args[4])
                rev_steps.append(("slice", d, st, en, sp))
                has_narrow = True
                cur = cur.args[0]
            elif t == aten.select.int:
                rev_steps.append(("select", int(cur.args[1]), int(cur.args[2])))
                has_narrow = True
                cur = cur.args[0]
            else:
                break
        return None

    def _track_idx_bound(self, arg: Any, limit: int, *ir_names: str) -> bool:
        def _bind(node_arg: Any) -> bool:
            tracked = self._root_user_input(node_arg)
            if tracked is not None:
                root_in, steps = tracked
                self.idx_bounds.setdefault(root_in, []).append((steps, limit))
                return True
            if isinstance(node_arg, torch.fx.Node):
                cval = self.const_vals.get(node_arg.name)
                if isinstance(cval, torch.Tensor):
                    if cval.numel() > 0:
                        ci = cval.to(torch.long)
                        if int(ci.min().item()) < 0 or int(ci.max().item()) >= limit:
                            raise IndexError(f"Constant gather index out of range [0, {limit})")
                    return True
                if node_arg.op == "call_function":
                    t = node_arg.target
                    if t in (
                        _NOOP_OPS
                        | _CAST_OPS
                        | _VIEW_OPS
                        | {
                            aten.expand.default,
                            aten.t.default,
                            aten.transpose.int,
                            aten.permute.default,
                            aten.repeat_interleave.self_int,
                        }
                    ):
                        return _bind(node_arg.args[0])
                    if t == aten.cat.default:
                        elems = node_arg.args[0]
                        if isinstance(elems, (list, tuple)) and elems:
                            results = [_bind(e) for e in elems]
                            return all(results)
            return False

        ok = _bind(arg)
        if ok:
            self._tracked_idx_irs.update(ir_names)
        return ok

    def _static_tensor(self, arg: Any) -> torch.Tensor | None:
        if not isinstance(arg, torch.fx.Node):
            return None
        val = self.param_t.get(arg.name, self.const_vals.get(arg.name))
        if isinstance(val, torch.Tensor):
            return val
        u = _unwrap_float_noop(arg)
        if isinstance(u, torch.fx.Node):
            val = self.param_t.get(u.name, self.const_vals.get(u.name))
            if isinstance(val, torch.Tensor):
                return val
        return None

    def _apply_channel_affine(self, ix: str, w_n: Any, b_n: Any, op_ctx: str) -> str:
        g = self.g
        shp = g.tensors[ix].shape
        b_sz, c_dim = shp[0], shp[1]
        sp_ones = (1,) * (len(shp) - 2)
        need_b = len(shp) > 2 and b_sz > 1 and int(math.prod(shp[2:])) > 1
        y = ix
        for param_n, fn_name in ((w_n, "mul"), (b_n, "add")):
            if param_n is None:
                continue
            ip = self._ir(param_n)
            self._require_float(f"{op_ctx}.{'weight' if fn_name == 'mul' else 'bias'}", ip)
            ip = g.view(ip, (1, c_dim, *sp_ones))
            if need_b:
                ip = g.cat([ip] * b_sz, dim=0)
            y = getattr(g, fn_name)(y, ip)
        return y

    # --- Op-family lowerers ---

    def _lower_cast(self, node: torch.fx.Node) -> Any:
        tgt, src = node.target, node.args[0]
        if tgt in (aten.dropout.default, aten.native_dropout.default):
            if (bool(node.args[2]) if len(node.args) > 2 else False) and (float(node.args[1]) if len(node.args) > 1 else 0.0) > 0.0:
                raise NotImplementedError("Training-mode dropout is not supported; call model.eval() first")
            ix = self._ir_raw(src)
            return (ix, None) if tgt == aten.native_dropout.default else ix
        if tgt in _CAST_OPS:
            s_dt, d_dt = _node_dtype(src), _node_dtype(node)
            if s_dt is None or d_dt is None:
                raise NotImplementedError(f"Missing dtype metadata on cast op {tgt}")
            if s_dt.is_floating_point != d_dt.is_floating_point or (d_dt == torch.bool and s_dt != torch.bool):
                raise NotImplementedError(f"Unsupported cross-domain dtype cast {s_dt} -> {d_dt} on Velta")
        if isinstance(src, torch.fx.Node) and src.name in self.lazy_t:
            self.lazy_t[node.name] = self.lazy_t[src.name]
            return _LAZY
        return self._ir_raw(src)

    def _lower_transpose_permute(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        s_shp = _node_shape(a[0])
        if tgt == aten.t.default:
            if s_shp is not None and len(s_shp) < 2:
                return self._ir(a[0])
            self.lazy_t[node.name] = a[0]
            return _LAZY
        if tgt == aten.transpose.int and s_shp is not None and len(s_shp) == 2 and {int(a[1]) % 2, int(a[2]) % 2} == {0, 1}:
            self.lazy_t[node.name] = a[0]
            return _LAZY
        ix = self._ir(a[0])
        nd = len(g.tensors[ix].shape)
        if tgt == aten.permute.default:
            pm = tuple(int(p) % nd for p in a[1])
        else:
            pm_l = list(range(nd))
            d0, d1 = int(a[1]) % nd, int(a[2]) % nd
            pm_l[d0], pm_l[d1] = pm_l[d1], pm_l[d0]
            pm = tuple(pm_l)
        return _perm_or_view(g, ix, pm)

    def _lower_embedding_index_select(self, node: torch.fx.Node) -> str:
        g, tgt, a = self.g, node.target, node.args
        if tgt == aten.embedding.default:
            scale_grad = bool(a[3]) if len(a) > 3 else bool(node.kwargs.get("scale_grad_by_freq", False))
            sparse = bool(a[4]) if len(a) > 4 else bool(node.kwargs.get("sparse", False))
            if scale_grad or sparse:
                raise NotImplementedError(f"aten.embedding does not support scale_grad_by_freq={scale_grad} or sparse={sparse}")
            w_t = self._static_tensor(a[0])
            idx_t = self.const_vals.get(a[1].name) if isinstance(a[1], torch.fx.Node) else None
            if isinstance(idx_t, torch.Tensor):
                if idx_t.dtype.is_floating_point or idx_t.dtype == torch.bool:
                    raise NotImplementedError(f"aten.embedding requires integer indices, got {idx_t.dtype}")
            if isinstance(w_t, torch.Tensor) and isinstance(idx_t, torch.Tensor):
                if not (w_t.dtype.is_floating_point and w_t.ndim == 2):
                    raise NotImplementedError("aten.embedding requires 2D float weight and integer indices")
                v_rows = int(w_t.shape[0])
                idx_l = idx_t.to(torch.long)
                if idx_l.numel() > 0 and (int(idx_l.min().item()) < 0 or int(idx_l.max().item()) >= v_rows):
                    raise IndexError(f"aten.embedding constant index out of range [0, {v_rows})")
                out_t = torch.nn.functional.embedding(idx_l, w_t.to(torch.float32))
                return g.const(f"%emb_{node.name}", _to_np(out_t, "bf16"), dtype="bf16")
            idx_dt = _node_dtype(a[1])
            if idx_dt is not None and (idx_dt.is_floating_point or idx_dt == torch.bool):
                raise NotImplementedError(f"aten.embedding requires integer indices, got {idx_dt}")
            w_ir, idx_ir = self._ir(a[0]), self._ir(a[1])
            self._require_float("embedding.weight", w_ir)
            w_shp = g.tensors[w_ir].shape
            if len(w_shp) != 2 or g.tensors[idx_ir].dtype != "u32":
                raise NotImplementedError(f"aten.embedding requires 2D float weight and u32 indices (got weight={w_shp}, idx={g.tensors[idx_ir].dtype})")
            v_rows, d_dim = w_shp
            if isinstance(idx_t, torch.Tensor) and idx_t.numel() > 0:
                idx_l = idx_t.to(torch.long)
                if int(idx_l.min().item()) < 0 or int(idx_l.max().item()) >= v_rows:
                    raise IndexError(f"aten.embedding constant index out of range [0, {v_rows})")
            n_idx = g.tensors[idx_ir].numel
            idx_1d = idx_ir if g.tensors[idx_ir].shape == (n_idx,) else g.view(idx_ir, (n_idx,))
            self._track_idx_bound(a[1], v_rows, idx_ir, idx_1d)
            out_2d = g.gather(w_ir, idx_1d)
            idx_orig = _node_shape(a[1])
            out_shp = (*idx_orig, d_dim) if idx_orig is not None else (*g.tensors[idx_ir].shape, d_dim)
            return out_2d if g.tensors[out_2d].shape == out_shp else g.view(out_2d, out_shp)

        idx_dt = _node_dtype(a[2])
        if idx_dt is not None and (idx_dt.is_floating_point or idx_dt == torch.bool):
            raise NotImplementedError(f"aten.index_select requires integer index tensor, got {idx_dt}")
        ix = self._ir(a[0])
        self._require_float("index_select", ix)
        shp = g.tensors[ix].shape
        d = int(a[1]) % len(shp)
        dim_len = shp[d]
        idx_c = self.const_vals.get(a[2].name) if isinstance(a[2], torch.fx.Node) else None
        if isinstance(idx_c, torch.Tensor) and idx_c.numel() > 0:
            idx_l = idx_c.to(torch.long)
            if int(idx_l.min().item()) < 0 or int(idx_l.max().item()) >= dim_len:
                raise IndexError(f"aten.index_select constant index out of range [0, {dim_len})")
        idx_ir = self._ir(a[2])
        if g.tensors[idx_ir].dtype != "u32" or len(g.tensors[idx_ir].shape) != 1:
            raise NotImplementedError(f"aten.index_select requires 1D u32 index (got {g.tensors[idx_ir].shape}/{g.tensors[idx_ir].dtype})")
        self._track_idx_bound(a[2], dim_len, idx_ir)
        n_idx = g.tensors[idx_ir].shape[0]
        outer = int(math.prod(shp[:d]))
        inner = int(math.prod(shp[d + 1 :]))
        out_shp = (*shp[:d], n_idx, *shp[d + 1 :])
        if outer == 1:
            t2 = ix if shp == (dim_len, inner) else g.view(ix, (dim_len, inner))
            y2 = g.gather(t2, idx_ir)
            return y2 if g.tensors[y2].shape == out_shp else g.view(y2, out_shp)
        x3 = ix if shp == (outer, dim_len, inner) else g.view(ix, (outer, dim_len, inner))
        parts = [g.gather(self._row(x3, o, (dim_len, inner)), idx_ir) for o in range(outer)]
        cat_y = g.cat(parts, dim=0)
        return cat_y if g.tensors[cat_y].shape == out_shp else g.view(cat_y, out_shp)

    def _lower_slice_split(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        ix = self._ir(a[0])
        shp = g.tensors[ix].shape
        if tgt == aten.slice.Tensor:
            dim = (int(a[1]) if len(a) > 1 else 0) % len(shp)
            dl = shp[dim]
            start = 0 if (len(a) <= 2 or a[2] is None) else int(a[2])
            end = dl if (len(a) <= 3 or a[3] is None) else int(a[3])
            step = 1 if len(a) <= 4 else int(a[4])
            if step != 1:
                raise NotImplementedError(f"aten.slice.Tensor only supports step=1 (got {step})")
            st = max(0, min(dl, start + dl if start < 0 else start))
            en = max(0, min(dl, end + dl if end < 0 else end))
            return ix if (st == 0 and en == dl) else g.slice(ix, dim, st, en)
        if tgt in (aten.select.int, aten.unbind.int):
            dim = (int(a[1]) if len(a) > 1 else 0) % len(shp)
            out_shp = (shp[:dim] + shp[dim + 1 :]) or (1,)
            if tgt == aten.unbind.int:
                return tuple(g.view(g.slice(ix, dim, i, i + 1), out_shp) for i in range(shp[dim]))
            idx = int(a[2]) + (shp[dim] if int(a[2]) < 0 else 0)
            return g.view(ix if shp[dim] == 1 else g.slice(ix, dim, idx, idx + 1), out_shp)
        dim = (int(a[2]) if len(a) > 2 else 0) % len(shp)
        dl = shp[dim]
        if tgt == aten.split_with_sizes.default:
            sizes = [int(s) for s in a[1]]
        else:
            sz0 = math.ceil(dl / int(a[1])) if tgt == aten.chunk.default else int(a[1])
            sizes = [min(sz0, dl - s) for s in range(0, dl, sz0)]
        parts, cur = [], 0
        for sz in sizes:
            parts.append(g.slice(ix, dim, cur, cur + sz))
            cur += sz
        return tuple(parts)

    def _lower_structural(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        if tgt == operator.getitem:
            return self.env[a[0].name][a[1]]
        if tgt in _VIEW_OPS or tgt == aten.expand.default:
            shp = _node_shape(node)
            if shp is None:
                raise NotImplementedError(f"Missing shape metadata on {tgt}")
            ix, shp = self._ir(a[0]), shp or (1,)
            if tgt == aten.expand.default:
                return _expand_to_shape(g, ix, shp)
            return ix if g.tensors[ix].shape == shp else g.view(ix, shp)
        if tgt == aten.repeat_interleave.self_int:
            ix, reps = self._ir(a[0]), int(a[1])
            if reps < 1:
                raise NotImplementedError(f"repeat_interleave requires repeats >= 1 (got {reps})")
            dim_a, shp = (a[2] if len(a) > 2 else node.kwargs.get("dim")), g.tensors[ix].shape
            if reps == 1:
                return ix if dim_a is not None else (ix if len(shp) == 1 else g.view(ix, (g.tensors[ix].numel,)))
            if dim_a is None:
                n_el = g.tensors[ix].numel
                return g.view(g.cat([g.view(ix, (n_el, 1))] * reps, dim=1), (n_el * reps,))
            dim = int(dim_a) % len(shp)
            u = g.view(ix, (*shp[: dim + 1], 1, *shp[dim + 1 :]))
            return g.view(g.cat([u] * reps, dim=dim + 1), (*shp[:dim], shp[dim] * reps, *shp[dim + 1 :]))
        if tgt in (aten.t.default, aten.transpose.int, aten.permute.default):
            return self._lower_transpose_permute(node)
        if tgt == aten.cat.default:
            dim = int(a[1]) if len(a) > 1 else 0
            if a[0] and all(self._is_nhwc_arg(t) for t in a[0]):
                xs_nh = [self._ir_raw(t) for t in a[0]]
                nh_dim = (0, 3, 1, 2)[dim % 4]
                out = xs_nh[0] if len(xs_nh) == 1 else g.cat(xs_nh, dim=nh_dim)
                self.nhwc.add(out)
                return out
            xs = [self._ir(t) for t in a[0]]
            return xs[0] if len(xs) == 1 else g.cat(xs, dim=dim)
        if tgt in (aten.embedding.default, aten.index_select.default):
            return self._lower_embedding_index_select(node)
        return self._lower_slice_split(node)

    def _nhwc_bin_operand(self, arg: Any) -> str | None:
        sv = self._static_scalar(arg)
        if sv is not None:
            return self._sc(sv)
        ix = self._ir_raw(arg)
        if ix in self.nhwc:
            return ix
        shp = self.g.tensors[ix].shape
        if shp == (1,) or int(math.prod(shp)) == 1:
            return ix
        if ix in self._nhwc_cache:
            return self._nhwc_cache[ix]
        if len(shp) == 4 and shp[2] == 1 and shp[3] == 1:
            return _perm_or_view(self.g, ix, (0, 2, 3, 1))
        return None

    def _apply_bin_tensors(self, op: str, ia: str, ib: str, alpha: float = 1.0) -> str:
        g = self.g
        self._require_float(op, ia, ib)
        if alpha != 1.0:
            ib = g.scale(ib, self._sc(alpha))
        fn = getattr(g, op)
        try:
            return fn(ia, ib)
        except ValueError:
            sa, sb = g.tensors[ia].shape, g.tensors[ib].shape
            nd = max(len(sa), len(sb))
            out = tuple(max(x, y) for x, y in zip((1,) * (nd - len(sa)) + sa, (1,) * (nd - len(sb)) + sb))
            return fn(_expand_to_shape(g, ia, out), _expand_to_shape(g, ib, out))

    def _bin_ir(self, op: str, a: Any, b: Any, alpha: float = 1.0) -> str:
        g = self.g
        if op == "mul":
            for dyn_arg, sc_arg in ((a, b), (b, a)):
                sv = self._static_scalar(sc_arg)
                if sv is not None:
                    ix = self._ir_raw(dyn_arg)
                    self._require_float(op, ix)
                    res = ix if sv == 1.0 else g.scale(ix, self._sc(sv))
                    if ix in self.nhwc:
                        self.nhwc.add(res)
                    return res
        if alpha != 1.0:
            sb_s = self._static_scalar(b)
            if sb_s is not None:
                b, alpha = sb_s * alpha, 1.0
        if self._is_nhwc_arg(a) or self._is_nhwc_arg(b):
            na, nb = self._nhwc_bin_operand(a), self._nhwc_bin_operand(b)
            if na is not None and nb is not None:
                res = self._apply_bin_tensors(op, na, nb, alpha=alpha)
                if len(g.tensors[res].shape) == 4:
                    self.nhwc.add(res)
                    return res
        return self._apply_bin_tensors(op, self._ir(a), self._ir(b), alpha=alpha)

    def _lower_bin(self, node: torch.fx.Node) -> str:
        tgt, a = node.target, node.args
        n_shp = _node_shape(node)
        keep_nhwc = n_shp is None or len(n_shp) == 4
        if tgt in _DIV_OPS:
            val = self._static_scalar(a[1])
            if val is None:
                raise NotImplementedError(f"aten.div only supports constant scalar divisor (got {a[1]!r})")
            if val == 0.0:
                raise ZeroDivisionError("Division by zero in aten.div")
            ix = self._ir_raw(a[0])
            self._require_float("div", ix)
            out = self.g.scale(ix, self._sc(1.0 / val))
            if ix in self.nhwc:
                self.nhwc.add(out)
                if keep_nhwc:
                    return out
                return self._align_shape(self._as_nchw(out), node)
            return self._align_shape(out, node)
        op_name, rev = _BIN_MAP[tgt]
        lhs, rhs = (a[1], a[0]) if rev else (a[0], a[1])
        alpha = 1.0 if op_name == "mul" else float(node.kwargs.get("alpha", 1.0))
        out = self._bin_ir(op_name, lhs, rhs, alpha=alpha)
        if out in self.nhwc:
            if keep_nhwc:
                return out
            return self._align_shape(self._as_nchw(out), node)
        return self._align_shape(out, node)

    def _lower_unary(self, node: torch.fx.Node) -> str:
        g, tgt, a = self.g, node.target, node.args
        if tgt == aten.pow.Tensor_Scalar and a[1] != 2:
            raise NotImplementedError(f"Unsupported ATen op in Velta PyTorch frontend: {tgt} (node={node.name!r})")
        ix = self._ir_raw(a[0])
        is_nh = ix in self.nhwc
        self._require_float(str(tgt), ix)
        if tgt == aten.pow.Tensor_Scalar:
            y = g.mul(ix, ix)
        elif tgt in _UNARY_EW:
            if tgt == aten.gelu.default:
                approx = node.kwargs.get("approximate", a[1] if len(a) > 1 else "none")
                if approx not in ("none", "tanh"):
                    raise NotImplementedError(f"Unsupported gelu approximate={approx!r}")
            y = getattr(g, _UNARY_EW[tgt])(ix)
        elif tgt == aten.neg.default:
            y = g.scale(ix, self._sc(-1.0))
        elif tgt == aten.tanh.default:
            y = g.sub(g.scale(g.sigmoid(g.scale(ix, self._sc(2.0))), self._sc(2.0)), self._sc(1.0))
        elif tgt == aten.abs.default:
            y = g.sub(g.scale(g.relu(ix), self._sc(2.0)), ix)
        elif tgt == aten.softplus.default:
            beta = float(a[1]) if len(a) > 1 else float(node.kwargs.get("beta", 1.0))
            thresh = float(a[2]) if len(a) > 2 else float(node.kwargs.get("threshold", 20.0))
            if beta <= 0.0 or thresh < 10.0:
                raise NotImplementedError(f"softplus requires beta > 0 and threshold >= 10 (got beta={beta}, threshold={thresh})")
            u = ix if beta == 1.0 else g.scale(ix, self._sc(beta))
            r = g.relu(u)
            t = g.exp(g.add(u, g.scale(r, self._sc(-2.0))))
            poly = g.mul(g.add(g.mul(g.add(g.mul(g.add(g.scale(t, self._sc(-0.0923)), self._sc(0.2810)), t), self._sc(-0.4955)), t), self._sc(0.9999)), t)
            sp = g.add(r, poly)
            y = sp if beta == 1.0 else g.scale(sp, self._sc(1.0 / beta))
        else:
            lo_a = (a[1] if len(a) > 1 else node.kwargs.get("min")) if tgt != aten.clamp_max.default else None
            hi_a = (a[2] if len(a) > 2 else node.kwargs.get("max")) if tgt == aten.clamp.default else (
                (a[1] if len(a) > 1 else node.kwargs.get("max")) if tgt == aten.clamp_max.default else None
            )
            y = ix
            if lo_a is not None:
                lo = self._static_scalar(lo_a)
                if lo is None:
                    raise NotImplementedError(f"{tgt} requires constant scalar min bound")
                y = g.relu(y) if lo == 0.0 else g.add(g.relu(g.sub(y, self._sc(lo))), self._sc(lo))
            if hi_a is not None:
                hi = self._static_scalar(hi_a)
                if hi is None:
                    raise NotImplementedError(f"{tgt} requires constant scalar max bound")
                y = g.sub(self._sc(hi), g.relu(g.sub(self._sc(hi), y)))
        if is_nh:
            self.nhwc.add(y)
        return y

    def _mm(self, a_n: Any, b_n: Any, force_tb: bool | None = None) -> str:
        g = self.g
        b_tr = (isinstance(b_n, torch.fx.Node) and b_n.name in self.lazy_t) if force_tb is None else (not force_tb)
        b_src = self.lazy_t[b_n.name] if (force_tb is None and b_tr) else b_n
        ia = self._ir(a_n)
        self._require_float("matmul", ia)
        sa = g.tensors[ia].shape
        a_1d = len(sa) == 1
        if isinstance(b_src, torch.fx.Node) and b_src.name in self.param_t and self.param_t[b_src.name].ndim == 2:
            if b_tr:
                iw = self._param_ir(b_src.name)
            else:
                ck = (b_src.name, "T")
                if ck not in self.w_cache:
                    self.w_cache[ck] = g.weight(f"{b_src.name}_T", _to_np(self.param_t[b_src.name], "bf16").T.copy(), dtype="bf16")
                iw = self.w_cache[ck]
            y2 = g.linear(g.view(ia, (1, sa[0])) if a_1d else ia, iw)
            return g.view(y2, (g.tensors[y2].shape[1],)) if a_1d else y2
        ib = self._ir(b_src)
        self._require_float("matmul", ib)
        sb, tb = g.tensors[ib].shape, not b_tr
        if len(sb) == 1:
            if a_1d and sa[0] != sb[0]:
                raise ValueError(f"1D matmul length mismatch: {sa} vs {sb}")
            y2 = g.matmul(g.view(ia, (int(math.prod(sa[:-1])), sa[-1])), g.view(ib, (1, sb[0])), transpose_b=False)
            return g.view(y2, sa[:-1] or (1,))
        if len(sb) == 2:
            a2 = ia if len(sa) == 2 else g.view(ia, (int(math.prod(sa[:-1])), sa[-1]))
            y2 = g.matmul(a2, ib, transpose_b=tb)
            return y2 if len(sa) == 2 else g.view(y2, (*sa[:-1], g.tensors[y2].shape[1]))
        if a_1d:
            ia, sa = g.view(ia, (1, sa[0])), (1, sa[0])
        nd_b = max(len(sa) - 2, len(sb) - 2)
        out_b = tuple(max(x, y) for x, y in zip((1,) * (nd_b - (len(sa) - 2)) + sa[:-2], (1,) * (nd_b - (len(sb) - 2)) + sb[:-2]))
        ae, be = _expand_to_shape(g, ia, (*out_b, sa[-2], sa[-1])), _expand_to_shape(g, ib, (*out_b, sb[-2], sb[-1]))
        btot, m_d, k_d, n_d = int(math.prod(out_b)), sa[-2], sa[-1], (sb[-1] if tb else sb[-2])
        if btot == 1:
            res = g.view(g.matmul(g.view(ae, (m_d, k_d)), g.view(be, (sb[-2], sb[-1])), transpose_b=tb), (*out_b, m_d, n_d))
        else:
            a3, b3 = g.view(ae, (btot, m_d, k_d)), g.view(be, (btot, sb[-2], sb[-1]))
            outs = [g.view(g.matmul(self._row(a3, i, (m_d, k_d)), self._row(b3, i, (sb[-2], sb[-1])), transpose_b=tb), (1, m_d, n_d)) for i in range(btot)]
            res = g.view(g.cat(outs, dim=0), (*out_b, m_d, n_d))
        return g.view(res, (*out_b, n_d)) if a_1d else res

    def _lower_matmul(self, node: torch.fx.Node) -> str:
        tgt, a = node.target, node.args
        if tgt == aten.linear.default:
            w_n = a[1]
            if isinstance(w_n, torch.fx.Node) and w_n.name in self.param_t:
                ix, iw = self._ir(a[0]), self._ir(w_n)
                self._require_float("linear", ix, iw)
                y = self.g.linear(ix, iw)
            else:
                y = self._mm(a[0], w_n, force_tb=False)
            if len(a) > 2 and a[2] is not None:
                ib = self._ir(a[2])
                self._require_float("linear.bias", ib)
                y = self.g.add(y, ib)
            return y
        if tgt == aten.addmm.default:
            beta, alpha = float(node.kwargs.get("beta", 1.0)), float(node.kwargs.get("alpha", 1.0))
            y = self._mm(a[1], a[2])
            if alpha != 1.0:
                y = self.g.scale(y, self._sc(alpha))
            ib = self._ir(a[0])
            self._require_float("addmm.bias", ib)
            return self.g.add(y, self.g.scale(ib, self._sc(beta)) if beta != 1.0 else ib)
        return self._mm(a[0], a[1])

    def _lower_sdpa(self, node: torch.fx.Node) -> str:
        g, args, kw = self.g, node.args, node.kwargs
        iq, ik, iv = self._ir(args[0]), self._ir(args[1]), self._ir(args[2])
        self._require_float("sdpa", iq, ik, iv)
        mask_n = args[3] if len(args) > 3 else kw.get("attn_mask")
        dp = float(args[4] if len(args) > 4 else kw.get("dropout_p", 0.0))
        if dp > 0.0:
            raise NotImplementedError(f"SDPA dropout_p > 0 is not supported (got {dp})")
        causal = bool(args[5] if len(args) > 5 else kw.get("is_causal", False))
        scale = kw.get("scale", args[6] if len(args) > 6 else None)
        sq_orig, sk_orig, sv_orig = g.tensors[iq].shape, g.tensors[ik].shape, g.tensors[iv].shape
        if len(sq_orig) not in (3, 4) or len(sk_orig) != len(sq_orig) or len(sv_orig) != len(sq_orig):
            raise NotImplementedError(f"SDPA expects matching 3D or 4D Q/K/V tensors, got q={sq_orig}, k={sk_orig}, v={sv_orig}")
        if len(sq_orig) == 3:
            iq, ik, iv = g.view(iq, (1, *sq_orig)), g.view(ik, (1, *sk_orig)), g.view(iv, (1, *sv_orig))
        b_q, hq, sq, hd = g.tensors[iq].shape
        b_k, hkv, sk, hd_k = g.tensors[ik].shape
        b_v, hkv_v, sk_v, hd_v = g.tensors[iv].shape
        b_sz = max(b_q, b_k, b_v)
        if (
            b_q not in (1, b_sz) or b_k not in (1, b_sz) or b_v not in (1, b_sz)
            or hd != hd_k or hkv != hkv_v or sk != sk_v or hq % hkv != 0
        ):
            raise NotImplementedError(f"SDPA shape mismatch: q={g.tensors[iq].shape}, k={g.tensors[ik].shape}, v={g.tensors[iv].shape}")
        out_fa_shp = (hq, sq, hd) if len(sq_orig) == 3 else (b_sz, hq, sq, hd)
        out_gen_shp = (hq, sq, hd_v) if len(sq_orig) == 3 else (b_sz, hq, sq, hd_v)
        grp, eff_sc = hq // hkv, ((1.0 / math.sqrt(hd)) if scale is None else float(scale))
        if mask_n is None and hd_v == hd and sq > 1 and (sq >= 32 or sq * sk >= 4096):
            if b_sz == 1:
                q3 = g.view(iq, (hq, sq, hd))
                k3 = g.view(ik, (hkv, sk, hd))
                v3 = g.view(iv, (hkv, sk, hd))
                y3 = g.flash_attn_prefill(q3, k3, v3, n_heads=hq, n_kv_heads=hkv, head_dim=hd, causal=causal, scale=eff_sc)
                return y3 if len(sq_orig) == 3 else g.view(y3, out_fa_shp)
            fa_outs: list[str] = []
            for bi in range(b_sz):
                q3 = g.view(iq, (hq, sq, hd)) if b_q == 1 else self._row(iq, bi, (hq, sq, hd))
                k3 = g.view(ik, (hkv, sk, hd)) if b_k == 1 else self._row(ik, bi, (hkv, sk, hd))
                v3 = g.view(iv, (hkv, sk, hd)) if b_v == 1 else self._row(iv, bi, (hkv, sk, hd))
                y3 = g.flash_attn_prefill(q3, k3, v3, n_heads=hq, n_kv_heads=hkv, head_dim=hd, causal=causal, scale=eff_sc)
                fa_outs.append(g.view(y3, (1, hq, sq, hd)))
            return g.view(g.cat(fa_outs, dim=0), out_fa_shp)
        sc_c = self._sc(eff_sc) if eff_sc != 1.0 else None
        cm_c = g.const(f"%cm_{node.name}", np.where(np.triu(np.ones((sq, sk), dtype=bool), k=1), -1e4, 0.0).astype(np.float32), dtype="bf16") if causal else None
        mask_ir: str | None = None
        if mask_n is not None:
            if isinstance(mask_n, torch.fx.Node) and mask_n.name in self.const_vals and isinstance(self.const_vals[mask_n.name], torch.Tensor):
                mt = self.const_vals[mask_n.name]
                mask_ir = g.const(f"%mk_{node.name}", np.where(mt.cpu().numpy(), 0.0, -1e4).astype(np.float32), dtype="bf16") if mt.dtype == torch.bool else self._mat_const(mask_n.name, mt)
            else:
                if _node_dtype(mask_n) == torch.bool:
                    raise NotImplementedError("Dynamic boolean attn_mask is not supported; pass additive float mask or static mask")
                mask_ir = self._ir(mask_n)
                self._require_float("sdpa.attn_mask", mask_ir)
        qf, kf, vf = g.view(iq, (b_q * hq, sq, hd)), g.view(ik, (b_k * hkv, sk, hd)), g.view(iv, (b_v * hkv, sk, hd_v))
        k_c: dict[tuple[int, int], str] = {}
        v_c: dict[tuple[int, int], str] = {}
        outs: list[str] = []
        for bi in range(b_sz):
            bi_q = 0 if b_q == 1 else bi
            bi_k = 0 if b_k == 1 else bi
            bi_v = 0 if b_v == 1 else bi
            for hi in range(hq):
                kvi = hi // grp
                if (bi_k, kvi) not in k_c:
                    k_c[(bi_k, kvi)] = self._row(kf, bi_k * hkv + kvi, (sk, hd))
                if (bi_v, kvi) not in v_c:
                    v_c[(bi_v, kvi)] = self._row(vf, bi_v * hkv + kvi, (sk, hd_v))
                k2, v2 = k_c[(bi_k, kvi)], v_c[(bi_v, kvi)]
                sc = g.matmul(self._row(qf, bi_q * hq + hi, (sq, hd)), k2, transpose_b=False)
                if sc_c is not None:
                    sc = g.scale(sc, sc_c)
                if cm_c is not None:
                    sc = g.add(sc, cm_c)
                if mask_ir is not None:
                    ms = g.tensors[mask_ir].shape
                    if len(ms) == 4:
                        if ms[0] not in (1, b_sz) or ms[1] not in (1, hq):
                            raise NotImplementedError(f"SDPA 4D attn_mask shape {ms} incompatible with (B={b_sz}, H={hq})")
                        mb, mh = (bi if ms[0] > 1 else 0), (hi if ms[1] > 1 else 0)
                        m2 = g.view(g.slice(g.slice(mask_ir, 0, mb, mb + 1), 1, mh, mh + 1), (ms[2], ms[3]))
                    elif len(ms) == 3:
                        if ms[0] not in (1, hq):
                            raise NotImplementedError(f"SDPA 3D attn_mask shape {ms} incompatible with H={hq}")
                        m2 = self._row(mask_ir, hi if ms[0] > 1 else 0, (ms[1], ms[2]))
                    elif len(ms) in (1, 2):
                        m2 = mask_ir
                    else:
                        raise NotImplementedError(f"Unsupported SDPA attn_mask shape {ms}")
                    sc = g.add(sc, m2)
                outs.append(g.view(g.matmul(g.softmax(sc), v2, transpose_b=True), (1, sq, hd_v)))
        return g.view(g.cat(outs, dim=0), out_gen_shp)

    def _parse_conv_args(
        self, node: torch.fx.Node
    ) -> tuple[bool, Any, torch.fx.Node, torch.Tensor, str | None, int, int, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
        tgt, a = node.target, node.args
        if tgt == aten.convolution.default:
            x_n, w_n, bias_n, st, pad_a, dil, transp, out_pad, groups = a[:9]
            if bool(transp) or any(int(v) != 0 for v in out_pad):
                raise NotImplementedError("Transposed convolution is not supported on Velta")
            st, pad_a, dil, groups = [int(v) for v in st], [int(v) for v in pad_a], [int(v) for v in dil], int(groups)
            if len(st) not in (1, 2):
                raise NotImplementedError(f"Unsupported {len(st)}D convolution on Velta")
            is_1d = len(st) == 1
        else:
            is_1d = tgt in (aten.conv1d.default, aten.conv1d.padding)
            x_n, w_n, bias_n = a[0], a[1], (a[2] if len(a) > 2 else None)
            st = list(a[3]) if len(a) > 3 else ([1] if is_1d else [1, 1])
            pad_a = a[4] if len(a) > 4 else ([0] if is_1d else [0, 0])
            dil = list(a[5]) if len(a) > 5 else ([1] if is_1d else [1, 1])
            groups = int(a[6]) if len(a) > 6 else 1

        op_name, nd_s = ("conv1d", 1) if is_1d else ("conv2d", 2)
        if dil != [1] * nd_s or groups < 1 or not (isinstance(w_n, torch.fx.Node) and w_n.name in self.param_t):
            raise NotImplementedError(f"{op_name} requires static weight, dilation={[1] * nd_s}, groups>=1 (got dil={dil}, groups={groups})")
        wt = self.param_t[w_n.name]
        if wt.ndim != nd_s + 2:
            raise NotImplementedError(f"{op_name} weight must be {nd_s + 2}D (got {tuple(wt.shape)})")
        cout, cin_g, *k_dims = (int(d) for d in wt.shape)
        stride = tuple(int(v) for v in st)
        if isinstance(pad_a, str):
            if pad_a == "valid":
                pad = (0,) * nd_s
            elif pad_a == "same" and all(s == 1 for s in stride) and all(k % 2 == 1 for k in k_dims):
                pad = tuple(k // 2 for k in k_dims)
            else:
                raise NotImplementedError(f"Unsupported {op_name} padding={pad_a!r} with stride={st}, k={tuple(k_dims)}")
        else:
            pad = tuple(int(v) for v in pad_a)
        if any(s < 1 for s in stride) or any(p < 0 for p in pad):
            raise NotImplementedError(f"{op_name} requires stride >= 1 and padding >= 0 (got stride={st}, pad={pad})")

        ir_b = self._ir(bias_n) if bias_n is not None else None
        if ir_b is not None:
            self._require_float(f"{op_name}.bias", ir_b)
        return is_1d, x_n, w_n, wt, ir_b, cout, cin_g, tuple(k_dims), stride, pad, groups

    def _lower_conv2d(
        self, node: torch.fx.Node, x_n: Any, w_n: torch.fx.Node, wt: torch.Tensor, ir_b: str | None,
        cout: int, cin_g: int, k_dims: tuple[int, ...], stride: tuple[int, ...], pad: tuple[int, ...], groups: int,
    ) -> str:
        g = self.g
        x_raw = self._ir_raw(x_n)
        if len(g.tensors[x_raw].shape) != 4:
            raise NotImplementedError(f"conv2d expects 4D NCHW input (got {g.tensors[x_raw].shape})")
        xh4 = self._as_nhwc(x_n)
        self._require_float("conv2d", xh4)
        b_sz, h_in, w_in, c_in = g.tensors[xh4].shape
        if c_in != cin_g * groups or cout % groups != 0:
            raise ValueError(f"conv2d channel/group mismatch: Cin={c_in}, Cout={cout}, cin_g={cin_g}, groups={groups}")
        kh, kw = k_dims[0], k_dims[1]
        sh, sw, ph, pw = stride[0], stride[1], pad[0], pad[1]
        oh = (h_in + 2 * ph - kh) // sh + 1
        ow = (w_in + 2 * pw - kw) // sw + 1
        if oh < 1 or ow < 1:
            raise ValueError(f"conv2d output spatial size < 1: in=({h_in},{w_in}), k=({kh},{kw}), s=({sh},{sw}), p=({ph},{pw})")
        if groups == 1:
            ckey = (w_n.name, "c2d")
            if ckey not in self.w_cache:
                self.w_cache[ckey] = g.weight(f"{w_n.name}_ohwc", np.transpose(_to_np(wt, "bf16"), (0, 2, 3, 1)).copy(), dtype="bf16")
            ir_w = self.w_cache[ckey]
            b_outs: list[str] = []
            for bi in range(b_sz):
                xh3 = self._row(xh4, bi, (h_in, w_in, c_in)) if b_sz > 1 else g.view(xh4, (h_in, w_in, c_in))
                yh3 = g.conv2d(xh3, ir_w, stride=(sh, sw), padding=(ph, pw))
                if ir_b is not None:
                    yh3 = g.add(yh3, ir_b)
                b_outs.append(g.view(yh3, (1, oh, ow, cout)))
            out_nh = b_outs[0] if b_sz == 1 else g.cat(b_outs, dim=0)
        elif groups == c_in and cout == c_in and cin_g == 1:
            cur = xh4
            if ph > 0:
                zh = g.const(f"%dw2ph_{node.name}", np.zeros((b_sz, ph, w_in, c_in), dtype=np.float32), dtype="bf16")
                cur = g.cat([zh, cur, zh], dim=1)
            h_pad = h_in + 2 * ph
            if pw > 0:
                zw = g.const(f"%dw2pw_{node.name}", np.zeros((b_sz, h_pad, pw, c_in), dtype=np.float32), dtype="bf16")
                cur = g.cat([zw, cur, zw], dim=2)
            w_pad = w_in + 2 * pw
            ckey = (w_n.name, "dw2_taps")
            if ckey not in self.w_cache:
                w_np = _to_np(wt, "bf16").reshape(c_in, kh, kw)
                self.w_cache[ckey] = {
                    (ky, kx): g.weight(f"{w_n.name}_dw_{ky}_{kx}", w_np[:, ky, kx].copy(), dtype="bf16")
                    for ky in range(kh)
                    for kx in range(kw)
                }
            taps, acc = self.w_cache[ckey], None
            for ky in range(kh):
                if sh == 1:
                    row_sl = cur if (ky == 0 and oh == h_pad) else g.slice(cur, 1, ky, ky + oh)
                else:
                    row_sl = g.cat([g.slice(cur, 1, ky + oy * sh, ky + oy * sh + 1) for oy in range(oh)], dim=1)
                for kx in range(kw):
                    if sw == 1:
                        tap_x = row_sl if (kx == 0 and ow == w_pad) else g.slice(row_sl, 2, kx, kx + ow)
                    else:
                        tap_x = g.cat([g.slice(row_sl, 2, kx + ox * sw, kx + ox * sw + 1) for ox in range(ow)], dim=2)
                    term = g.mul(tap_x, taps[(ky, kx)])
                    acc = term if acc is None else g.add(acc, term)
            assert acc is not None
            out_nh = g.add(acc, ir_b) if ir_b is not None else acc
        else:
            cout_g = cout // groups
            ckey = (w_n.name, "c2d_g", groups)
            if ckey not in self.w_cache:
                w_ohwc = np.transpose(_to_np(wt, "bf16"), (0, 2, 3, 1)).copy()
                self.w_cache[ckey] = [
                    g.weight(f"{w_n.name}_g{gi}", w_ohwc[gi * cout_g : (gi + 1) * cout_g].copy(), dtype="bf16")
                    for gi in range(groups)
                ]
            w_groups = self.w_cache[ckey]
            b_outs = []
            for bi in range(b_sz):
                xh3 = self._row(xh4, bi, (h_in, w_in, c_in)) if b_sz > 1 else g.view(xh4, (h_in, w_in, c_in))
                g_outs = [
                    g.conv2d(g.slice(xh3, 2, gi * cin_g, (gi + 1) * cin_g), w_groups[gi], stride=(sh, sw), padding=(ph, pw))
                    for gi in range(groups)
                ]
                yh3 = g.cat(g_outs, dim=2)
                if ir_b is not None:
                    yh3 = g.add(yh3, ir_b)
                b_outs.append(g.view(yh3, (1, oh, ow, cout)))
            out_nh = b_outs[0] if b_sz == 1 else g.cat(b_outs, dim=0)
        self.nhwc.add(out_nh)
        return out_nh

    def _lower_conv1d(
        self, node: torch.fx.Node, x_n: Any, w_n: torch.fx.Node, wt: torch.Tensor, ir_b: str | None,
        cout: int, cin_g: int, k_dims: tuple[int, ...], stride: tuple[int, ...], pad: tuple[int, ...], groups: int,
    ) -> str:
        g = self.g
        ix = self._ir(x_n)
        self._require_float("conv1d", ix)
        kw, s, p = k_dims[0], stride[0], pad[0]
        shp = g.tensors[ix].shape
        unbatched = len(shp) == 2
        if unbatched:
            ix, shp = g.view(ix, (1, shp[0], shp[1])), (1, shp[0], shp[1])
        elif len(shp) != 3:
            raise NotImplementedError(f"conv1d expects 2D or 3D input (got {shp})")
        b_sz, c_in, l_in = shp
        if c_in != cin_g * groups:
            raise ValueError(f"conv1d Cin mismatch: {c_in} vs {cin_g}*{groups}")
        if groups == 1:
            ckey = (w_n.name, "g1")
            if ckey not in self.w_cache:
                self.w_cache[ckey] = g.weight(f"{w_n.name}_c1d", np.transpose(_to_np(wt, "bf16"), (0, 2, 1)).reshape(cout, 1, kw, c_in).copy(), dtype="bf16")
            ix4 = g.view(ix, (b_sz, c_in, 1, l_in))
            b_outs: list[str] = []
            for bi in range(b_sz):
                xc = self._row(ix4, bi, (c_in, 1, l_in)) if b_sz > 1 else g.view(ix4, (c_in, 1, l_in))
                xh = g.view(xc, (1, l_in, 1)) if c_in == 1 else g.permute(xc, (1, 2, 0))
                yh = g.conv2d(xh, self.w_cache[ckey], stride=(1, s), padding=(0, p))
                if ir_b is not None:
                    yh = g.add(yh, ir_b)
                oh, ow, _ = g.tensors[yh].shape
                yc = g.view(yh, (1, oh, ow)) if cout == 1 else g.permute(yh, (2, 0, 1))
                b_outs.append(g.view(yc, (1, cout, oh, ow)))
            out4 = b_outs[0] if b_sz == 1 else g.cat(b_outs, dim=0)
            out = g.view(out4, (b_sz, cout, g.tensors[out4].shape[3]))
        elif groups == c_in and cout == c_in and cin_g == 1:
            l_out = (l_in + 2 * p - kw) // s + 1
            if l_out < 1:
                raise ValueError(f"conv1d output length < 1: L={l_in}, pad={p}, k={kw}, stride={s}")
            if l_in == kw and p == 0 and s == 1:
                ckey = (w_n.name, "dw_fast")
                if ckey not in self.w_cache:
                    self.w_cache[ckey] = g.weight(f"{w_n.name}_dwf", _to_np(wt, "bf16").reshape(1, c_in, kw).copy(), dtype="bf16")
                out = g.reduce("sum", g.mul(ix, self.w_cache[ckey]), keepdim=True)
                if ir_b is not None:
                    out = g.add(out, g.view(ir_b, (1, c_in, 1)))
            else:
                if p > 0:
                    zp = g.const(f"%c1p_{node.name}", np.zeros((b_sz, c_in, p), dtype=np.float32), dtype="bf16")
                    xp = g.cat([zp, ix, zp], dim=2)
                else:
                    xp = ix
                xt = _perm_or_view(g, xp, (0, 2, 1))
                ckey = (w_n.name, "dw_taps")
                if ckey not in self.w_cache:
                    w_np = _to_np(wt, "bf16").reshape(c_in, kw)
                    self.w_cache[ckey] = [g.weight(f"{w_n.name}_t{ki}", w_np[:, ki].copy(), dtype="bf16") for ki in range(kw)]
                taps, acc = self.w_cache[ckey], None
                for ki in range(kw):
                    x_tap = g.slice(xt, 1, ki, ki + l_out) if s == 1 else g.cat([g.slice(xt, 1, ki + o * s, ki + o * s + 1) for o in range(l_out)], dim=1)
                    term = g.mul(x_tap, taps[ki])
                    acc = term if acc is None else g.add(acc, term)
                assert acc is not None
                out = _perm_or_view(g, g.add(acc, ir_b) if ir_b is not None else acc, (0, 2, 1))
        else:
            raise NotImplementedError(f"conv1d only supports groups=1 or depthwise groups=Cin==Cout (got Cin={c_in}, Cout={cout}, groups={groups})")
        return g.view(out, g.tensors[out].shape[1:]) if unbatched else out

    def _lower_conv(self, node: torch.fx.Node) -> str:
        is_1d, x_n, w_n, wt, ir_b, cout, cin_g, k_dims, stride, pad, groups = self._parse_conv_args(node)
        if is_1d:
            return self._lower_conv1d(node, x_n, w_n, wt, ir_b, cout, cin_g, k_dims, stride, pad, groups)
        return self._lower_conv2d(node, x_n, w_n, wt, ir_b, cout, cin_g, k_dims, stride, pad, groups)

    def _pool2d(self, ix: str, mode: str, k: int) -> str:
        g = self.g
        self._require_float(f"pool2d.{mode}", ix)
        shp = g.tensors[ix].shape
        if len(shp) != 4:
            raise NotImplementedError(f"pool2d({mode}) expects 4D NCHW input (got {shp})")
        b_sz, ch, h, w = shp
        oh, ow = (h * k, w * k) if mode == "bilinear" else (h // k, w // k)
        flat = g.view(ix, (b_sz * ch, h, w))
        planes = [g.view(g.pool(self._row(flat, i, (h, w)), mode=mode, k=k), (1, oh, ow)) for i in range(b_sz * ch)]
        return g.view(g.cat(planes, dim=0), (b_sz, ch, oh, ow))

    def _lower_pool(self, node: torch.fx.Node) -> Any:
        tgt, a = node.target, node.args
        ix = self._ir(a[0])
        shp = self.g.tensors[ix].shape
        if len(shp) != 4:
            raise NotImplementedError(f"{tgt} expects 4D NCHW input (got {shp})")
        if tgt in (aten.upsample_bilinear2d.default, aten.upsample_bilinear2d.vec):
            _, _, h, w = shp
            if not (bool(a[2]) if len(a) > 2 else False):
                raise NotImplementedError("upsample_bilinear2d on Velta requires align_corners=True")
            out_sz = a[1]
            oh, ow = (int(out_sz[0]), int(out_sz[1])) if out_sz is not None else (int(round(h * float(a[3][0]))), int(round(w * float(a[3][1]))))
            if oh % h != 0 or ow % w != 0 or (oh // h) != (ow // w) or oh < h:
                raise NotImplementedError(f"upsample_bilinear2d requires uniform integer upscale factor (got {(h, w)} -> {(oh, ow)})")
            return self._pool2d(ix, "bilinear", oh // h)
        ks = list(a[1])
        st = list(a[2]) if (len(a) > 2 and a[2]) else ks
        pad = list(a[3]) if len(a) > 3 else [0, 0]
        is_avg = tgt == aten.avg_pool2d.default
        dil = [1, 1] if is_avg else (list(a[4]) if len(a) > 4 else [1, 1])
        ceil_m = bool((a[4] if len(a) > 4 else False) if is_avg else (a[5] if len(a) > 5 else False))
        div_ov = (a[6] if len(a) > 6 else None) if is_avg else None
        if len(ks) != 2 or ks[0] != ks[1] or st != ks or pad != [0, 0] or dil != [1, 1] or ceil_m or div_ov is not None:
            raise NotImplementedError(f"{tgt} requires square non-overlapping k=stride, pad=0, dilation=1, ceil_mode=False")
        y = self._pool2d(ix, "avgpool" if is_avg else "maxpool", int(ks[0]))
        return (y, None) if tgt == aten.max_pool2d_with_indices.default else y

    def _lower_norm(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        ix = self._ir(a[0])
        if tgt in (aten.softmax.int, aten._softmax.default):
            self._require_float("softmax", ix)
            if (int(a[1]) % len(g.tensors[ix].shape)) != len(g.tensors[ix].shape) - 1:
                raise NotImplementedError(f"softmax only supports last dim (got dim={a[1]})")
            return g.softmax(ix)
        is_rms = tgt == aten.rms_norm.default
        op_name, nshp = ("rms_norm" if is_rms else "layer_norm"), list(a[1])
        self._require_float(op_name, ix)
        if len(nshp) != 1 or int(nshp[0]) != g.tensors[ix].shape[-1]:
            raise NotImplementedError(f"{op_name} only supports last-dim norm (got {nshp})")
        w_n = a[2] if len(a) > 2 else None
        eps_i, def_eps = (3, 1e-6) if is_rms else (4, 1e-5)
        eps = float(a[eps_i]) if (len(a) > eps_i and a[eps_i] is not None) else def_eps
        eps_hw = _hw_rmsnorm_eps(eps)
        if eps_hw is None:
            raise NotImplementedError(f"{op_name} requires hardware-representable eps == 10**-k (k in 1..12), got {eps}")
        iw = self._ir(w_n) if w_n is not None else self._const_vec(int(nshp[0]), 1.0)
        self._require_float(f"{op_name}.weight", iw)
        if is_rms:
            return g.rmsnorm(ix, iw, eps=eps_hw)
        mu = g.reduce("mean", ix, keepdim=True)
        y = g.rmsnorm(g.sub(ix, mu), iw, eps=eps_hw)
        if len(a) > 3 and a[3] is not None:
            ib = self._ir(a[3])
            self._require_float("layer_norm.bias", ib)
            y = g.add(y, ib)
        return (y, mu, None) if tgt == aten.native_layer_norm.default else y

    def _lower_pad(self, node: torch.fx.Node) -> str:
        g, tgt, a = self.g, node.target, node.args
        if tgt == aten.pad.default:
            mode = a[2] if len(a) > 2 else node.kwargs.get("mode", "constant")
            if mode != "constant":
                raise NotImplementedError(f"aten.pad only supports mode='constant' (got mode={mode!r})")
            raw_v = a[3] if len(a) > 3 else node.kwargs.get("value", None)
        else:
            raw_v = a[2] if len(a) > 2 else node.kwargs.get("value", 0.0)
        pad_val = 0.0 if raw_v is None else float(raw_v)
        pads = [int(p) for p in a[1]]
        raw_ix = self._ir_raw(a[0])
        is_nh = (raw_ix in self.nhwc) and (len(pads) in (2, 4))
        ix = raw_ix if is_nh else self._as_nchw(raw_ix)
        self._require_float(str(tgt), ix)
        dt = g.tensors[ix].dtype
        nd = len(g.tensors[ix].shape)
        if len(pads) % 2 != 0 or len(pads) // 2 > nd:
            raise ValueError(f"{tgt} invalid pad {pads} for shape {g.tensors[ix].shape}")
        cur = ix
        for pi in range(0, len(pads), 2):
            p_l, p_r = pads[pi], pads[pi + 1]
            if p_l == 0 and p_r == 0:
                continue
            d = (2 if pi == 0 else 1) if is_nh else (nd - 1 - (pi // 2))
            cur_shp = g.tensors[cur].shape
            dl = cur_shp[d]
            out_dl = dl + p_l + p_r
            if out_dl <= 0:
                raise ValueError(f"{tgt} resulting dim {d} size {out_dl} <= 0 (dim_len={dl}, pad=({p_l}, {p_r}))")
            st = -p_l if p_l < 0 else 0
            en = dl + p_r if p_r < 0 else dl
            if st >= en:
                raise ValueError(f"{tgt} negative pad crops dim {d} to empty (start={st}, end={en}, dim_len={dl})")
            if st > 0 or en < dl:
                cur = g.slice(cur, d, st, en)
                cur_shp = g.tensors[cur].shape
            parts: list[str] = []
            if p_l > 0:
                l_shp = (*cur_shp[:d], p_l, *cur_shp[d + 1 :])
                parts.append(g.const(f"%padl_{node.name}_{d}", np.full(l_shp, pad_val, dtype=np.float32), dtype=dt))
            parts.append(cur)
            if p_r > 0:
                r_shp = (*cur_shp[:d], p_r, *cur_shp[d + 1 :])
                parts.append(g.const(f"%padr_{node.name}_{d}", np.full(r_shp, pad_val, dtype=np.float32), dtype=dt))
            if len(parts) > 1:
                cur = g.cat(parts, dim=d)
        if is_nh:
            self.nhwc.add(cur)
        return cur

    def _lower_batch_norm(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        ix = self._ir_raw(a[0])
        is_nh = ix in self.nhwc
        self._require_float("batch_norm", ix)
        shp = g.tensors[ix].shape
        if len(shp) < 2:
            raise ValueError(f"batch_norm expects >=2D input, got {shp}")
        is_no_tr = tgt == aten._native_batch_norm_legit_no_training.default
        training = False if is_no_tr else bool(a[5])
        if training:
            raise NotImplementedError("Training-mode BatchNorm is not supported, call model.eval() first")
        eps = float(a[6] if is_no_tr else a[7])
        rm_t, rv_t = self._static_tensor(a[3]), self._static_tensor(a[4])
        if rm_t is None or rv_t is None or not (rm_t.dtype.is_floating_point and rv_t.dtype.is_floating_point):
            raise NotImplementedError("Eval BatchNorm requires compile-time float running_mean and running_var buffers")
        w_t = self._static_tensor(a[1]) if a[1] is not None else None
        b_t = self._static_tensor(a[2]) if a[2] is not None else None
        if (a[1] is not None and w_t is None) or (a[2] is not None and b_t is None):
            raise NotImplementedError("Eval BatchNorm requires compile-time weight and bias parameters")
        b_sz, c_dim = shp[0], (shp[3] if is_nh else shp[1])
        rm = rm_t.detach().cpu().to(torch.float32).numpy().reshape(c_dim)
        rv = rv_t.detach().cpu().to(torch.float32).numpy().reshape(c_dim)
        w_arr = w_t.detach().cpu().to(torch.float32).numpy().reshape(c_dim) if w_t is not None else np.ones(c_dim, dtype=np.float32)
        b_arr = b_t.detach().cpu().to(torch.float32).numpy().reshape(c_dim) if b_t is not None else np.zeros(c_dim, dtype=np.float32)
        scale_np = (w_arr / np.sqrt(rv + np.float32(eps))).astype(np.float32)
        shift_np = (b_arr - rm * scale_np).astype(np.float32)
        if is_nh:
            w_sc = g.weight(f"%bn_sc_{node.name}", scale_np, dtype="bf16")
            w_sh = g.weight(f"%bn_sh_{node.name}", shift_np, dtype="bf16")
            y = g.add(g.mul(ix, w_sc), w_sh)
            self.nhwc.add(y)
        else:
            sp_ones = (1,) * (len(shp) - 2)
            b_rep = b_sz if (len(shp) > 2 and b_sz > 1 and int(math.prod(shp[2:])) > 1) else 1
            bc_shp = (b_rep, c_dim, *sp_ones)
            sc_arr = np.broadcast_to(scale_np.reshape(1, c_dim, *sp_ones), bc_shp).copy()
            sh_arr = np.broadcast_to(shift_np.reshape(1, c_dim, *sp_ones), bc_shp).copy()
            w_sc = g.weight(f"%bn_sc_{node.name}", sc_arr, dtype="bf16")
            w_sh = g.weight(f"%bn_sh_{node.name}", sh_arr, dtype="bf16")
            y = g.add(g.mul(ix, w_sc), w_sh)
        return y if tgt == aten.batch_norm.default else (y, None, None)

    def _lower_group_norm(self, node: torch.fx.Node) -> Any:
        g, tgt, a = self.g, node.target, node.args
        ix = self._ir(a[0])
        self._require_float("group_norm", ix)
        shp = g.tensors[ix].shape
        if len(shp) < 2:
            raise ValueError(f"group_norm expects >=2D input, got {shp}")
        is_native = tgt == aten.native_group_norm.default
        if is_native:
            w_n, b_n, num_groups, eps = a[1], a[2], int(a[6]), float(a[7])
        else:
            num_groups = int(a[1])
            w_n = a[2] if len(a) > 2 else None
            b_n = a[3] if len(a) > 3 else None
            eps = float(a[4]) if (len(a) > 4 and a[4] is not None) else 1e-5
        b_sz, c_dim = shp[0], shp[1]
        if num_groups <= 0 or c_dim % num_groups != 0:
            raise ValueError(f"group_norm requires C % num_groups == 0 (got C={c_dim}, num_groups={num_groups})")
        eps_hw = _hw_rmsnorm_eps(eps)
        if eps_hw is None:
            raise NotImplementedError(f"group_norm requires hardware-representable eps == 10**-k (k in 1..12), got {eps}")
        d_g = (c_dim // num_groups) * int(math.prod(shp[2:]))
        xr = g.view(ix, (b_sz, num_groups, d_g))
        mu = g.reduce("mean", xr, keepdim=True)
        normed = g.rmsnorm(g.sub(xr, mu), self._const_vec(d_g, 1.0), eps=eps_hw)
        y = self._apply_channel_affine(g.view(normed, shp), w_n, b_n, "group_norm")
        return (y, None, None) if is_native else y

    def _lower_reduce(self, node: torch.fx.Node) -> str:
        g, tgt = self.g, node.target
        out_dt = node.kwargs.get("dtype") or _node_dtype(node)
        if out_dt is not None and not out_dt.is_floating_point:
            raise NotImplementedError(f"Reduction {tgt} with non-floating output dtype {out_dt} is not supported on Velta")
        ix = self._ir(node.args[0])
        self._require_float(str(tgt), ix)
        shp = g.tensors[ix].shape
        is_full_op = tgt in _FULL_RED_OPS
        raw_dims = None if is_full_op else (node.args[1] if len(node.args) > 1 else None)
        keepdim = False if is_full_op else (bool(node.args[2]) if len(node.args) > 2 else False)
        is_full = raw_dims is None or len(raw_dims) == 0 or sorted(int(d) % len(shp) for d in raw_dims) == list(range(len(shp)))
        if is_full:
            r = g.reduce(_RED_OPS[tgt], ix if len(shp) == 1 else g.view(ix, (g.tensors[ix].numel,)), keepdim=False)
            return g.view(r, (1,) * len(shp)) if keepdim else r
        dims = list(raw_dims)
        if len(dims) != 1 or (int(dims[0]) % len(shp)) != len(shp) - 1:
            raise NotImplementedError(f"Reduction {tgt} only supports last dim or full reduction (got dims={dims})")
        return g.reduce(_RED_OPS[tgt], ix, keepdim=keepdim)

    # --- Table-driven ATen dispatch ---

    _OP_HANDLERS: dict[Any, str] = {
        **{op: "_lower_cast" for op in (_NOOP_OPS | _CAST_OPS | {aten.dropout.default, aten.native_dropout.default})},
        **{op: "_lower_structural" for op in (_VIEW_OPS | {
            operator.getitem, aten.expand.default, aten.repeat_interleave.self_int, aten.t.default,
            aten.transpose.int, aten.permute.default, aten.slice.Tensor, aten.select.int,
            aten.chunk.default, aten.split.Tensor, aten.split_with_sizes.default, aten.unbind.int,
            aten.cat.default, aten.embedding.default, aten.index_select.default,
        })},
        **{op: "_lower_pad" for op in (aten.pad.default, aten.constant_pad_nd.default)},
        **{op: "_lower_bin" for op in (_ADD_OPS | _SUB_OPS | _MUL_OPS | _DIV_OPS | {aten.rsub.Scalar, aten.rsub.Tensor})},
        **{op: "_lower_unary" for op in (set(_UNARY_EW) | {
            aten.softplus.default, aten.abs.default, aten.clamp.default, aten.clamp_min.default,
            aten.clamp_max.default, aten.pow.Tensor_Scalar, aten.neg.default, aten.tanh.default,
        })},
        **{op: "_lower_matmul" for op in (aten.linear.default, aten.mm.default, aten.matmul.default, aten.bmm.default, aten.dot.default, aten.mv.default, aten.addmm.default)},
        **{op: "_lower_conv" for op in (aten.conv2d.default, aten.conv2d.padding, aten.conv1d.default, aten.conv1d.padding, aten.convolution.default)},
        **{op: "_lower_pool" for op in (aten.max_pool2d.default, aten.max_pool2d_with_indices.default, aten.avg_pool2d.default, aten.upsample_bilinear2d.default, aten.upsample_bilinear2d.vec)},
        **{op: "_lower_norm" for op in (aten.rms_norm.default, aten.layer_norm.default, aten.native_layer_norm.default, aten.softmax.int, aten._softmax.default)},
        **{op: "_lower_batch_norm" for op in (aten._native_batch_norm_legit_no_training.default, aten.native_batch_norm.default, aten.batch_norm.default)},
        **{op: "_lower_group_norm" for op in (aten.group_norm.default, aten.native_group_norm.default)},
        **{op: "_lower_reduce" for op in _RED_OPS},
        aten.scaled_dot_product_attention.default: "_lower_sdpa",
    }

    def lower(self) -> tuple[IRGraph, list[str], list[tuple[int, ...]], list[str], list[tuple[int, ...]], list[torch.dtype | None], dict[str, str], dict[str, torch.dtype], dict[str, list[tuple[tuple[Any, ...], int]]], set[str]]:
        g = self.g
        for node in self.ep.graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            if node.op != "call_function":
                raise NotImplementedError(f"Unsupported FX node op {node.op!r}: {node}")
            tgt, nm = node.target, node.name
            if tgt == aten._assert_tensor_metadata.default or nm in self.skip_nodes or nm in self.const_vals:
                continue
            if nm in self.rmsnorm_matches:
                x_orig, w_c, eps, w_off = self.rmsnorm_matches[nm]
                ix = self._ir(x_orig)
                if w_c is None:
                    iw = self._const_vec(g.tensors[ix].shape[-1], 1.0)
                elif w_off != 0.0:
                    ck = (w_c.name, "add", w_off)
                    if ck not in self.w_cache:
                        wt = self.param_t[w_c.name]
                        self.w_cache[ck] = g.weight(f"{w_c.name}_p{len(self.w_cache)}", (_to_np(wt, "bf16") + np.float32(w_off)).astype(np.float32), dtype="bf16")
                    iw = self.w_cache[ck]
                else:
                    iw = self._ir(w_c)
                self._require_float("rmsnorm", ix, iw)
                self.env[nm] = g.rmsnorm(ix, iw, eps=eps)
            elif nm in self.l2norm_matches:
                x_orig, eps, exact_eps = self.l2norm_matches[nm]
                ix = self._ir(x_orig)
                self._require_float("l2norm", ix)
                d = g.tensors[ix].shape[-1]
                eps_hw = eps if exact_eps else (10.0 ** max(-8, min(-1, round(math.log10(max(eps * eps, 1e-8))))))
                self.env[nm] = g.rmsnorm(g.scale(ix, self._sc(math.sqrt(d))), self._const_vec(d, 1.0 / math.sqrt(d)), eps=eps_hw)
            else:
                h_name = self._OP_HANDLERS.get(tgt)
                if h_name is None:
                    raise NotImplementedError(f"Unsupported ATen op in Velta PyTorch frontend: {tgt} (node={nm!r})")
                res = getattr(self, h_name)(node)
                if res is not _LAZY:
                    self.env[nm] = res

        by_name = {n.name: n for n in self.ep.graph.nodes}
        user_out_names: list[str] = []
        user_out_shapes: list[tuple[int, ...]] = []
        user_out_dtypes: list[torch.dtype | None] = []
        for spec in self.sig.output_specs:
            if spec.kind == OutputKind.BUFFER_MUTATION:
                st_ir, new_ir = self.state_by_fqn[spec.target], self._ir(by_name[spec.arg.name])
                st_dt = g.tensors[st_ir].dtype
                if g.tensors[new_ir].dtype != st_dt:
                    new_ir = g.copy(new_ir, out_dtype=st_dt)
                g.update_state(st_ir, new_ir)
            elif spec.kind == OutputKind.USER_OUTPUT:
                out_nd = by_name[spec.arg.name]
                out_ir = self._ir(out_nd)
                g.mark_output(out_ir)
                user_out_names.append(out_ir)
                shp = _node_shape(out_nd)
                user_out_shapes.append(g.tensors[out_ir].shape if shp is None else shp)
                user_out_dtypes.append(_node_dtype(out_nd))
            else:
                raise NotImplementedError(f"Unsupported ExportedProgram output kind: {spec.kind}")

        g.validate_ssa()
        return (
            g, self.user_in_names, self.user_in_shapes, user_out_names, user_out_shapes,
            user_out_dtypes, self.state_by_fqn, self.state_dtypes, self.idx_bounds, self._tracked_idx_irs,
        )


def _lower_exported_to_ir(
    ep: torch.export.ExportedProgram, name: str
) -> tuple[IRGraph, list[str], list[tuple[int, ...]], list[str], list[tuple[int, ...]], list[torch.dtype | None], dict[str, str], dict[str, torch.dtype], dict[str, list[tuple[tuple[Any, ...], int]]], set[str]]:
    """Lower a PyTorch ExportedProgram (ATen FX graph) into a canonical Velta IRGraph."""
    return _TorchLowerer(ep, name).lower()


_BACKEND_GRAPH_OWNER: weakref.WeakKeyDictionary[Any, tuple[int | None, list[tuple[CompiledGraph, int, int]]]] = (
    weakref.WeakKeyDictionary()
)


def _intervals_overlap(lo0: int, hi0: int, lo1: int, hi1: int) -> bool:
    return lo0 < hi1 and lo1 < hi0


def _get_resident_graphs(backend: Any) -> tuple[int | None, list[tuple[CompiledGraph, int, int]]]:
    try:
        return _BACKEND_GRAPH_OWNER.get(backend, (None, []))
    except TypeError:
        return (None, [])


def _clear_resident_graphs(backend: Any) -> None:
    try:
        _BACKEND_GRAPH_OWNER.pop(backend, None)
    except TypeError:
        pass


def _set_resident_graphs(
    backend: Any, seq: int | None, entries: list[tuple[CompiledGraph, int, int]]
) -> None:
    try:
        _BACKEND_GRAPH_OWNER[backend] = (seq, entries)
    except TypeError:
        pass


def _np_to_torch(arr: np.ndarray, shape: tuple[int, ...], orig_dtype: torch.dtype | None) -> torch.Tensor:
    a = arr.astype(np.int64, copy=False) if arr.dtype == np.uint32 else arr.copy()
    t = torch.from_numpy(a).reshape(shape)
    if orig_dtype is not None and not orig_dtype.is_floating_point:
        t = t.to(dtype=orig_dtype)
    return t


class VeltaModule:
    """Compiled PyTorch module executing zero-rewrite on a VeltaBackend."""

    def __init__(
        self, *, source_module: nn.Module, compiled: CompiledGraph, ir_graph: IRGraph,
        backend: VeltaBackend, input_names: list[str], input_shapes: list[tuple[int, ...]],
        output_names: list[str], output_shapes: list[tuple[int, ...]],
        out_spec: Any, state_by_fqn: dict[str, str],
        output_dtypes: list[torch.dtype | None] | None = None,
        state_dtypes: dict[str, torch.dtype] | None = None,
        idx_bounds: dict[str, list[tuple[tuple[Any, ...], int]]] | None = None,
        tracked_idx_irs: set[str] | frozenset[str] | None = None,
        dram_arena_start: int = 0,
    ) -> None:
        self._source_module, self.compiled, self.ir_graph = source_module, compiled, ir_graph
        self._dram_span: tuple[int, int] = (dram_arena_start, max(dram_arena_start, compiled.dram_used))
        self.bank_proof: BankConflictProof = compiled.bank_proof
        self.backend, self.last_result = backend, None
        self._input_names, self._input_shapes = input_names, input_shapes
        self._output_names, self._output_shapes = output_names, output_shapes
        self._output_dtypes: list[torch.dtype | None] = (
            list(output_dtypes) if output_dtypes is not None else [None] * len(output_names)
        )
        self._out_spec, self._state_by_fqn = out_spec, state_by_fqn
        self._state_dtypes: dict[str, torch.dtype] = dict(state_dtypes) if state_dtypes else {}
        self._idx_bounds: dict[str, list[tuple[tuple[Any, ...], int]]] = dict(idx_bounds) if idx_bounds else {}
        self._tracked_idx_irs: frozenset[str] = frozenset(tracked_idx_irs or ())
        live_non_idx: set[str] = set(ir_graph.outputs) | set(ir_graph.state_updates.values())
        for nd in reversed(ir_graph.nodes):
            if any(o in live_non_idx for o in nd.outputs):
                if nd.op == "gather" and nd.inputs[1] in self._tracked_idx_irs:
                    live_non_idx.add(nd.inputs[0])
                elif nd.op == "gather_linear" and nd.inputs[2] in self._tracked_idx_irs:
                    live_non_idx.update(nd.inputs[:2])
                elif nd.op == "paged_attn" and nd.inputs[3] in self._tracked_idx_irs:
                    live_non_idx.update(nd.inputs[:3])
                else:
                    live_non_idx.update(nd.inputs)
        self._full_u32_inputs: set[str] = {
            nm for nm in input_names
            if nm in compiled.io_addrs and compiled.io_addrs[nm][2] == "u32"
            and (nm not in self._idx_bounds or nm in live_non_idx)
        }
        state_ranges = [
            (addr, addr + int(math.prod(shp)) * _elem_bytes(dt))
            for st_ir in compiled.fused_graph.states
            if st_ir in compiled.io_addrs
            for addr, shp, dt in (compiled.io_addrs[st_ir],)
        ]
        self._static_dram_images: tuple[tuple[int, bytes], ...] = tuple(
            (addr, blob) for addr, blob in compiled.dram_images
            if not any(addr < hi and lo < addr + len(blob) for lo, hi in state_ranges)
        )

    @staticmethod
    def _apply_idx_steps(ti: torch.Tensor, steps: tuple[Any, ...]) -> torch.Tensor:
        cur = ti
        for st in steps:
            op = st[0]
            if op == "view":
                cur = cur.reshape(st[1])
            elif op == "expand":
                cur = cur.expand(st[1])
            elif op == "t":
                cur = cur.t()
            elif op == "transpose":
                cur = cur.transpose(st[1], st[2])
            elif op == "permute":
                cur = cur.permute(st[1])
            elif op == "repeat_interleave":
                cur = cur.repeat_interleave(st[1], dim=st[2])
            elif op == "slice":
                cur = aten.slice.Tensor(cur, st[1], st[2], st[3], st[4])
            elif op == "select":
                cur = cur.select(st[1], st[2])
        return cur

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self._input_names):
            raise ValueError(f"Expected {len(self._input_names)} input(s), got {len(inputs)}")
        feed: dict[str, np.ndarray] = {}
        for nm, exp_shp, t in zip(self._input_names, self._input_shapes, inputs):
            if tuple(t.shape) != exp_shp:
                raise ValueError(f"Input {nm!r} shape {tuple(t.shape)} != expected {exp_shp}")
            _, ir_shp, dt = self.compiled.io_addrs[nm]
            if dt == "u32":
                if t.dtype.is_floating_point or t.dtype.is_complex:
                    raise ValueError(f"Input {nm!r} expected integer tensor, got {t.dtype}")
                bounds = self._idx_bounds.get(nm)
                if bounds is not None and t.dtype == torch.bool:
                    raise ValueError(f"Input {nm!r} expected integer index tensor, got torch.bool")
                if t.dtype != torch.bool and t.numel() > 0:
                    ti = t.detach().cpu().to(torch.int64)
                    if nm in self._full_u32_inputs:
                        mn, mx = int(ti.min().item()), int(ti.max().item())
                        if mn < 0:
                            raise ValueError(f"Input {nm!r} contains negative index {mn}, indices must be >= 0")
                        if mx > 0xFFFFFFFF:
                            raise ValueError(f"Input {nm!r} value {mx} exceeds u32 maximum 0xFFFFFFFF")
                    if bounds is not None:
                        for steps, lim in bounds:
                            sub = self._apply_idx_steps(ti, steps) if steps else ti
                            if sub.numel() > 0:
                                s_mn, s_mx = int(sub.min().item()), int(sub.max().item())
                                if s_mx >= lim:
                                    raise IndexError(f"Input {nm!r} index {s_mx} out of range [0, {lim})")
                                if s_mn < 0:
                                    raise ValueError(f"Input {nm!r} contains negative index {s_mn}, indices must be >= 0")
            feed[nm] = _to_np(t, dt).reshape(ir_shp)
        saved_seq, prev_entries = _get_resident_graphs(self.backend)
        cur_seq = getattr(self.backend, "_dram_write_seq", None)
        _clear_resident_graphs(self.backend)
        lo, hi = self._dram_span
        active = prev_entries if (cur_seq is not None and saved_seq is not None and cur_seq == saved_seq) else []
        is_resident = any(c is self.compiled for c, _, _ in active)
        kept = [
            (c, l_a, h_a) for c, l_a, h_a in active
            if c is not self.compiled and not _intervals_overlap(lo, hi, l_a, h_a)
        ]
        if not is_resident:
            for addr, blob in self._static_dram_images:
                self.backend.write_dram(addr, blob)
        outs_np, res = self.compiled.execute(self.backend, feed)
        _set_resident_graphs(
            self.backend, getattr(self.backend, "_dram_write_seq", None), [*kept, (self.compiled, lo, hi)]
        )
        self.last_result = res
        out_t = [
            _np_to_torch(outs_np[nm], oshp, odt)
            for nm, oshp, odt in zip(self._output_names, self._output_shapes, self._output_dtypes)
        ]
        return pytree.tree_unflatten(out_t, self._out_spec)

    def sync_states_to_module(self) -> None:
        """Read persisted DRAM states back into the original PyTorch module's buffers."""
        bufs = dict(self._source_module.named_buffers())
        with torch.no_grad():
            for fqn, st_ir in self._state_by_fqn.items():
                if fqn not in bufs or st_ir not in self.compiled.io_addrs:
                    continue
                addr, shape, dt = self.compiled.io_addrs[st_ir]
                arr = _decode_typed(self.backend.read_dram(addr, int(math.prod(shape)) * _elem_bytes(dt)), shape, dt)
                buf = bufs[fqn]
                orig_dt = self._state_dtypes.get(fqn, buf.dtype)
                buf.copy_(_np_to_torch(arr, tuple(buf.shape), orig_dt).to(dtype=buf.dtype, device=buf.device))


def compile(
    model: nn.Module, example_inputs: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor, *,
    backend: VeltaBackend | None = None, cfg: TileConfig = EDGE_LPDDR5X_CFG, linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None, n_tile: int = 256, k_tile: int = 256, m_tile: int = 32,
    verify_banks: bool = True, _strict_export: bool = True, _forbid_mutated_buffers: bool = False,
    _dram_arena_start: int = 0,
) -> VeltaModule:
    """Zero-rewrite compile any supported PyTorch nn.Module to a verified VeltaModule."""
    ex = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    with torch.no_grad():
        exported = torch.export.export(model, ex, strict=_strict_export)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*LeafSpec.*", category=FutureWarning)
            ep = exported.run_decompositions(decomp_table={})
    if _forbid_mutated_buffers and ep.graph_signature.buffers_to_mutate:
        raise NotImplementedError(
            "torch.compile(..., backend=velta.torch_backend()) does not support in-place buffer mutations; "
            "use velta.compile(model, example_inputs) with sync_states_to_module() for stateful modules"
        )
    (
        ir_graph, in_names, in_shapes, out_names, out_shapes,
        out_dtypes, state_by_fqn, state_dtypes, idx_bounds, tracked_idx_irs,
    ) = _lower_exported_to_ir(ep, type(model).__name__)
    eff_cfg = backend.cfg if backend is not None else cfg
    compiled = compile_graph(
        ir_graph, cfg=eff_cfg, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides,
        n_tile=n_tile, k_tile=k_tile, m_tile=m_tile, verify_banks=verify_banks,
        dram_arena_start=_dram_arena_start,
    )
    if backend is None:
        need_mb = max(16, math.ceil((compiled.dram_used + len(compiled.program) + 65536) / (1024 * 1024)) + 4)
        backend = SimBackend(dram_mb=need_mb, cfg=eff_cfg)
    saved_seq, prev_entries = _get_resident_graphs(backend)
    cur_seq = getattr(backend, "_dram_write_seq", None)
    _clear_resident_graphs(backend)
    lo, hi = _dram_arena_start, max(_dram_arena_start, compiled.dram_used)
    kept = (
        [
            (c, l_a, h_a) for c, l_a, h_a in prev_entries
            if c is not compiled and not _intervals_overlap(lo, hi, l_a, h_a)
        ]
        if (cur_seq is not None and saved_seq is not None and cur_seq == saved_seq)
        else []
    )
    compiled.load_into(backend)
    _set_resident_graphs(backend, getattr(backend, "_dram_write_seq", None), [*kept, (compiled, lo, hi)])
    return VeltaModule(
        source_module=model, compiled=compiled, ir_graph=ir_graph, backend=backend,
        input_names=in_names, input_shapes=in_shapes, output_names=out_names, output_shapes=out_shapes,
        output_dtypes=out_dtypes, out_spec=ep.call_spec.out_spec, state_by_fqn=state_by_fqn,
        state_dtypes=state_dtypes, idx_bounds=idx_bounds, tracked_idx_irs=tracked_idx_irs,
        dram_arena_start=_dram_arena_start,
    )


_MUT_FN_OPS = {operator.setitem, operator.iadd, operator.isub, operator.imul, operator.itruediv}
_ALIAS_METHODS = {
    "view", "reshape", "slice", "select", "squeeze", "unsqueeze", "transpose", "permute",
    "t", "narrow", "detach", "expand", "flatten", "chunk", "split", "unbind",
}
_ALIAS_FNS = _VIEW_OPS | _NOOP_OPS | {
    operator.getitem, aten.slice.Tensor, aten.select.int, aten.transpose.int, aten.permute.default,
    aten.t.default, aten.narrow.default, aten.expand.default, aten.chunk.default,
    aten.split.Tensor, aten.split_with_sizes.default, aten.unbind.int,
}


def _is_lifted_const_buf(ph: torch.fx.Node) -> bool:
    ga = ph.meta.get("grapharg")
    if getattr(getattr(getattr(ga, "source", None), "base", None), "member", None) != "_buffers":
        return False
    seen, stack = set(), [ph]
    while stack:
        cur = stack.pop()
        for u in cur.users:
            out_kw = u.kwargs.get("out")
            if out_kw is cur or (isinstance(out_kw, (list, tuple)) and any(o is cur for o in out_kw)):
                return False
            if u in seen:
                continue
            seen.add(u)
            ts = str(u.target)
            is_schema_mut = bool(getattr(getattr(u.target, "_schema", None), "is_mutable", False))
            is_inplace_kw = bool(u.kwargs.get("inplace"))
            has_inplace_part = (
                any(part.endswith("_") for part in ts.split("."))
                or getattr(u.target, "__name__", "").endswith("_")
                or is_inplace_kw
            )
            if (u.op == "call_method" and (ts.endswith("_") or is_inplace_kw)) or (
                u.op == "call_function" and (u.target in _MUT_FN_OPS or is_schema_mut or has_inplace_part)
            ):
                return False
            if (u.op == "call_method" and ts in _ALIAS_METHODS) or (u.op == "call_function" and u.target in _ALIAS_FNS):
                stack.append(u)
    return True


class _DynamoParamWrapper(nn.Module):
    """Bakes nn.Parameter and non-mutated buffer inputs from TorchDynamo while keeping activations dynamic."""

    def __init__(
        self, gm: torch.fx.GraphModule, params: dict[int, torch.Tensor],
        bufs: dict[int, torch.Tensor], dyn_idxs: list[int], total: int,
    ) -> None:
        super().__init__()
        self.gm, self._dyn_idxs, self._total = gm, dyn_idxs, total
        self._a_names: dict[int, str] = {}
        for idx, t in params.items():
            pn = f"p_{idx}"
            self.register_parameter(pn, nn.Parameter(t.detach().clone(), requires_grad=False))
            self._a_names[idx] = pn
        for idx, t in bufs.items():
            bn = f"b_{idx}"
            self.register_buffer(bn, t.detach().clone())
            self._a_names[idx] = bn

    def forward(self, *dyn_args: torch.Tensor) -> Any:
        full: list[Any] = [None] * self._total
        for idx, an in self._a_names.items():
            full[idx] = getattr(self, an)
        for idx, val in zip(self._dyn_idxs, dyn_args):
            full[idx] = val
        return self.gm(*full)


def torch_backend(
    *, backend: VeltaBackend | None = None, cfg: TileConfig = EDGE_LPDDR5X_CFG, linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None, n_tile: int = 256, k_tile: int = 256, m_tile: int = 32,
    verify_banks: bool = True,
) -> Callable[[torch.fx.GraphModule, list[torch.Tensor]], Callable[..., Any]]:
    """Drop-in `torch.compile(model, backend=velta.torch_backend(...))` backend."""
    compiled_modules: list[VeltaModule] = []
    next_arena = 0

    def _compiler_fn(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
        nonlocal next_arena
        guard_nodes = [n for n in list(gm.graph.nodes) if n.op == "call_module" and str(n.target) == "_guards_fn" and not n.users]
        if guard_nodes:
            for gn in guard_nodes:
                gm.graph.erase_node(gn)
            gm.graph.lint()
            gm.recompile()
        phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        params = {i: t for i, t in enumerate(example_inputs) if isinstance(t, nn.Parameter)}
        bufs = {i: t for i, t in enumerate(example_inputs) if i not in params and i < len(phs) and _is_lifted_const_buf(phs[i])}
        dyn_idxs = [i for i in range(len(example_inputs)) if i not in params and i not in bufs]
        wrapper = _DynamoParamWrapper(gm, params, bufs, dyn_idxs, len(example_inputs)).eval()
        arena_start = next_arena if backend is not None else 0
        vmod = compile(
            wrapper, tuple(example_inputs[i].detach() for i in dyn_idxs),
            backend=backend, cfg=cfg, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides,
            n_tile=n_tile, k_tile=k_tile, m_tile=m_tile, verify_banks=verify_banks,
            _strict_export=False, _forbid_mutated_buffers=True,
            _dram_arena_start=arena_start,
        )
        if backend is not None:
            next_arena = (vmod.compiled.dram_used + 63) & ~63
        compiled_modules.append(vmod)

        def _run(*args: torch.Tensor) -> Any:
            return vmod(*(args[i] for i in dyn_idxs))

        _run.velta_module = vmod  # type: ignore[attr-defined]
        return _run

    _compiler_fn.compiled_modules = compiled_modules  # type: ignore[attr-defined]
    return _compiler_fn
