"""Zero-rewrite PyTorch frontend (`velta.compile` & `velta.torch_backend`).

Captures standard PyTorch / HuggingFace `nn.Module`s via `torch.export` into
Velta's canonical 25-op SSA Tile IR, runs all 3 deterministic compiler passes
(fusion + auto G=32 quantization, liveness SRAM allocation, double-buffered ISA
emission + compile-time 0-bank-conflict proof), and executes on any VeltaBackend.
"""

from __future__ import annotations

import math
import operator
from typing import Any, Callable
import numpy as np
import torch
import torch.nn as nn
from torch.export.graph_signature import OutputKind
from torch.utils import _pytree as pytree

from velta.compiler import BankConflictProof, CompiledGraph, _decode_typed, compile_graph
from velta.ir import IRGraph
from velta.runtime import ExecResult, SimBackend, VeltaBackend
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig

aten = torch.ops.aten

_NOOP_OPS = {
    aten.contiguous.default, aten.detach.default, aten.detach_.default,
    aten.clone.default, aten.alias.default,
}
_CAST_OPS = {aten.to.dtype, aten.to.dtype_layout, aten._to_copy.default}
_VIEW_OPS = {
    aten.view.default, aten.reshape.default, aten._unsafe_view.default,
    aten.squeeze.default, aten.squeeze.dim, aten.squeeze.dims,
    aten.unsqueeze.default, aten.flatten.using_ints,
}
_UNARY_EW = {
    aten.silu.default: "silu", aten.gelu.default: "gelu",
    aten.relu.default: "relu", aten.sigmoid.default: "sigmoid", aten.exp.default: "exp",
}
_RED_OPS = {aten.sum.dim_IntList: "sum", aten.amax.default: "max", aten.mean.dim: "mean"}
_FULL_RED_OPS = {aten.sum.default: "sum", aten.mean.default: "mean"}
_ADD_OPS = {aten.add.Tensor, aten.add.Scalar}
_SUB_OPS = {aten.sub.Tensor, aten.sub.Scalar}
_MUL_OPS = {aten.mul.Tensor, aten.mul.Scalar}
_DIV_OPS = {aten.div.Tensor, aten.div.Scalar, aten.true_divide.Tensor, aten.true_divide.Scalar}


def _ir_dtype(dt: torch.dtype) -> str:
    if dt.is_floating_point:
        return "bf16"
    if dt.is_complex:
        raise NotImplementedError(f"Complex dtype {dt} is not supported on Velta")
    return "u32"


def _to_np(t: torch.Tensor, ir_dt: str) -> np.ndarray:
    a = t.detach().cpu()
    return np.ascontiguousarray(a.to(torch.int64).numpy().astype(np.uint32) if ir_dt == "u32" else a.to(torch.float32).numpy())


def _node_shape(n: Any) -> tuple[int, ...] | None:
    v = n.meta.get("val") if isinstance(n, torch.fx.Node) else None
    return tuple(int(d) for d in v.shape) if isinstance(v, torch.Tensor) else None


def _node_dtype(n: Any) -> torch.dtype | None:
    v = n.meta.get("val") if isinstance(n, torch.fx.Node) else None
    return v.dtype if isinstance(v, torch.Tensor) else None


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


def _is_hw_rmsnorm_eps(eps: float) -> bool:
    if not (1e-8 <= eps <= 1e-1):
        return False
    lg = -math.log10(eps)
    return abs(lg - round(lg)) < 1e-3


def _const_fold(ep: torch.export.ExportedProgram, seeds: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Evaluate pure subgraphs depending only on non-mutated buffers / lifted constants."""
    consts: dict[str, Any] = dict(seeds)

    def _has_dyn(o: Any) -> bool:
        if isinstance(o, torch.fx.Node):
            return o.name not in consts
        if isinstance(o, (list, tuple)):
            return any(_has_dyn(v) for v in o)
        return isinstance(o, dict) and any(_has_dyn(v) for v in o.values())

    def _res(o: Any) -> Any:
        if isinstance(o, torch.fx.Node):
            return consts[o.name]
        if isinstance(o, list):
            return [_res(v) for v in o]
        if isinstance(o, tuple):
            return tuple(_res(v) for v in o)
        return {k: _res(v) for k, v in o.items()} if isinstance(o, dict) else o

    with torch.no_grad():
        for node in ep.graph.nodes:
            if node.op != "call_function" or node.target == aten._assert_tensor_metadata.default or not callable(node.target):
                continue
            if not (_has_dyn(node.args) or _has_dyn(node.kwargs)):
                val = node.target(*_res(node.args), **_res(node.kwargs))
                if isinstance(val, (torch.Tensor, tuple, list, int, float, bool)):
                    consts[node.name] = val
    return consts


def _match_hf_rmsnorm(
    ep: torch.export.ExportedProgram, const_vals: dict[str, Any]
) -> tuple[dict[str, tuple[torch.fx.Node, torch.fx.Node, float]], set[str]]:
    """Pre-pass pattern matcher for HF decomposed RMSNorm -> single canonical rmsnorm."""
    matches: dict[str, tuple[torch.fx.Node, torch.fx.Node, float]] = {}
    skip: set[str] = set()

    def _eps(arg: Any) -> float | None:
        if _is_num(arg) and float(arg) > 0:
            return float(arg)
        if isinstance(arg, torch.fx.Node) and arg.name in const_vals:
            v = const_vals[arg.name]
            if _is_num(v) and float(v) > 0:
                return float(v)
            if isinstance(v, torch.Tensor) and v.numel() == 1 and float(v.item()) > 0:
                return float(v.item())
        return None

    for n_out in ep.graph.nodes:
        if n_out.op != "call_function" or n_out.target != aten.mul.Tensor or len(n_out.args) != 2:
            continue
        a, b = n_out.args
        if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
            continue
        for w_c, norm_c in ((a, b), (b, a)):
            w_shp = _node_shape(w_c)
            if w_shp is None or len(w_shp) != 1:
                continue
            n_mx = _unwrap_float_noop(norm_c)
            if not (isinstance(n_mx, torch.fx.Node) and n_mx.op == "call_function" and n_mx.target == aten.mul.Tensor):
                continue
            ma, mb = n_mx.args
            if not (isinstance(ma, torch.fx.Node) and isinstance(mb, torch.fx.Node)):
                continue
            matched = False
            for x_in, rs in ((ma, mb), (mb, ma)):
                if rs.op != "call_function" or rs.target != aten.rsqrt.default:
                    continue
                n_add = rs.args[0]
                if not (isinstance(n_add, torch.fx.Node) and n_add.op == "call_function" and n_add.target in _ADD_OPS):
                    continue
                alpha = float(n_add.kwargs.get("alpha", 1.0))
                aa, ab = n_add.args[0], n_add.args[1]
                n_mean, eps = None, None
                if isinstance(aa, torch.fx.Node) and _eps(ab) is not None:
                    n_mean, eps = aa, float(_eps(ab)) * alpha  # type: ignore[arg-type]
                elif isinstance(ab, torch.fx.Node) and _eps(aa) is not None and alpha == 1.0:
                    n_mean, eps = ab, float(_eps(aa))  # type: ignore[arg-type]
                if eps is None or not _is_hw_rmsnorm_eps(eps):
                    continue
                if not (isinstance(n_mean, torch.fx.Node) and n_mean.op == "call_function" and n_mean.target == aten.mean.dim):
                    continue
                n_pow = n_mean.args[0]
                mdims = n_mean.args[1] if len(n_mean.args) > 1 else [-1]
                keepdim = n_mean.args[2] if len(n_mean.args) > 2 else False
                x_orig = _unwrap_float_noop(x_in)
                x_shp = _node_shape(x_orig)
                if not (isinstance(n_pow, torch.fx.Node) and n_pow.op == "call_function" and keepdim
                        and isinstance(mdims, (list, tuple)) and len(mdims) == 1 and x_shp is not None
                        and x_shp[-1] == w_shp[0] and mdims[0] in (-1, len(x_shp) - 1)):
                    continue
                if n_pow.target == aten.pow.Tensor_Scalar and n_pow.args[1] == 2:
                    x_pow = _unwrap_float_noop(n_pow.args[0])
                elif n_pow.target == aten.mul.Tensor and _unwrap_float_noop(n_pow.args[0]) == _unwrap_float_noop(n_pow.args[1]):
                    x_pow = _unwrap_float_noop(n_pow.args[0])
                else:
                    continue
                if x_pow != x_orig:
                    continue
                internal = {n_pow, n_mean, n_add, rs, n_mx}
                for start, stop in ((norm_c, n_mx), (x_in, x_orig), (n_pow.args[0], x_orig)):
                    cur = start
                    while cur != stop and isinstance(cur, torch.fx.Node):
                        internal.add(cur)
                        cur = cur.args[0]
                allowed = internal | {n_out}
                if any(any(u not in allowed and u.target != aten._assert_tensor_metadata.default for u in nd.users) for nd in internal):
                    continue
                matches[n_out.name] = (x_orig, w_c, eps)
                skip.update(nd.name for nd in internal)
                matched = True
                break
            if matched:
                break
    return matches, skip


def _match_l2norm(
    ep: torch.export.ExportedProgram, const_vals: dict[str, Any]
) -> tuple[dict[str, tuple[torch.fx.Node, float, bool]], set[str]]:
    """Pre-pass pattern matcher for L2-norm (`F.normalize` & `x * rsqrt((x*x).sum(-1, keepdim=True) + eps)`)."""
    matches: dict[str, tuple[torch.fx.Node, float, bool]] = {}
    skip: set[str] = set()

    def _pos_scalar(arg: Any) -> float | None:
        if _is_num(arg) and float(arg) > 0:
            return float(arg)
        if isinstance(arg, torch.fx.Node) and arg.name in const_vals:
            v = const_vals[arg.name]
            if _is_num(v) and float(v) > 0:
                return float(v)
            if isinstance(v, torch.Tensor) and v.numel() == 1 and float(v.item()) > 0:
                return float(v.item())
        return None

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

    for n_out in ep.graph.nodes:
        if n_out.op != "call_function" or len(n_out.args) != 2:
            continue
        # Pattern A: F.normalize(x, p=2, dim=-1, eps) -> div(x, [expand]([clamp_min](linalg_vector_norm(x, 2, [-1], True), eps)))
        if n_out.target in (aten.div.Tensor, aten.true_divide.Tensor):
            x_in, den = n_out.args
            if not (isinstance(x_in, torch.fx.Node) and isinstance(den, torch.fx.Node)):
                continue
            internal: set[torch.fx.Node] = set()
            cur = den
            cur_u = _unwrap_float_noop(cur)
            internal |= _chain(cur, cur_u)
            cur = cur_u
            if isinstance(cur, torch.fx.Node) and cur.op == "call_function" and cur.target == aten.expand.default:
                internal.add(cur)
                cur_next = _unwrap_float_noop(cur.args[0])
                internal |= _chain(cur.args[0], cur_next)
                cur = cur_next
            eps = 1e-6
            if isinstance(cur, torch.fx.Node) and cur.op == "call_function" and cur.target in (aten.clamp_min.default, aten.clamp.default):
                lo = _pos_scalar(cur.args[1]) if len(cur.args) > 1 else None
                hi = cur.args[2] if (cur.target == aten.clamp.default and len(cur.args) > 2) else None
                if lo is None or hi is not None or lo > 1e-3:
                    continue
                eps = lo
                internal.add(cur)
                cur_next = _unwrap_float_noop(cur.args[0])
                internal |= _chain(cur.args[0], cur_next)
                cur = cur_next
            if not (isinstance(cur, torch.fx.Node) and cur.op == "call_function" and cur.target == aten.linalg_vector_norm.default):
                continue
            n_norm = cur
            ord_v = n_norm.args[1] if len(n_norm.args) > 1 else n_norm.kwargs.get("ord", 2.0)
            dims = n_norm.args[2] if len(n_norm.args) > 2 else n_norm.kwargs.get("dim")
            keepdim = bool(n_norm.args[3] if len(n_norm.args) > 3 else n_norm.kwargs.get("keepdim", False))
            x_orig = _unwrap_float_noop(x_in)
            x_norm = _unwrap_float_noop(n_norm.args[0])
            x_shp = _node_shape(x_orig)
            if (ord_v not in (None, 2, 2.0) or not keepdim or x_orig != x_norm or x_shp is None
                    or _node_shape(n_out) != x_shp
                    or not isinstance(dims, (list, tuple)) or len(dims) != 1 or dims[0] not in (-1, len(x_shp) - 1)):
                continue
            internal.add(n_norm)
            internal |= _chain(x_in, x_orig) | _chain(n_norm.args[0], x_orig)
            if _no_ext_users(internal, n_out):
                matches[n_out.name] = (x_orig, eps, False)
                skip.update(nd.name for nd in internal)
            continue

        # Pattern B: x * rsqrt((x*x).sum(-1, keepdim=True) + eps)
        if n_out.target == aten.mul.Tensor:
            a, b = n_out.args
            if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
                continue
            for x_in, rs in ((a, b), (b, a)):
                if rs.op != "call_function" or rs.target != aten.rsqrt.default:
                    continue
                n_add = rs.args[0]
                if not (isinstance(n_add, torch.fx.Node) and n_add.op == "call_function" and n_add.target in _ADD_OPS):
                    continue
                alpha = float(n_add.kwargs.get("alpha", 1.0))
                aa, ab = n_add.args[0], n_add.args[1]
                n_sum, eps_b = None, None
                if isinstance(aa, torch.fx.Node) and _pos_scalar(ab) is not None:
                    n_sum, eps_b = aa, float(_pos_scalar(ab)) * alpha  # type: ignore[arg-type]
                elif isinstance(ab, torch.fx.Node) and _pos_scalar(aa) is not None and alpha == 1.0:
                    n_sum, eps_b = ab, float(_pos_scalar(aa))  # type: ignore[arg-type]
                if eps_b is None or not _is_hw_rmsnorm_eps(eps_b):
                    continue
                if not (isinstance(n_sum, torch.fx.Node) and n_sum.op == "call_function" and n_sum.target == aten.sum.dim_IntList):
                    continue
                n_pow = n_sum.args[0]
                sdims = n_sum.args[1] if len(n_sum.args) > 1 else [-1]
                keepdim = n_sum.args[2] if len(n_sum.args) > 2 else False
                x_orig = _unwrap_float_noop(x_in)
                x_shp = _node_shape(x_orig)
                if not (isinstance(n_pow, torch.fx.Node) and n_pow.op == "call_function" and keepdim
                        and isinstance(sdims, (list, tuple)) and len(sdims) == 1 and x_shp is not None
                        and _node_shape(n_out) == x_shp and sdims[0] in (-1, len(x_shp) - 1)):
                    continue
                if n_pow.target == aten.pow.Tensor_Scalar and n_pow.args[1] == 2:
                    x_pow = _unwrap_float_noop(n_pow.args[0])
                elif n_pow.target == aten.mul.Tensor and _unwrap_float_noop(n_pow.args[0]) == _unwrap_float_noop(n_pow.args[1]):
                    x_pow = _unwrap_float_noop(n_pow.args[0])
                else:
                    continue
                if x_pow != x_orig:
                    continue
                internal_b = {n_pow, n_sum, n_add, rs} | _chain(x_in, x_orig) | _chain(n_pow.args[0], x_orig)
                if _no_ext_users(internal_b, n_out):
                    matches[n_out.name] = (x_orig, eps_b, True)
                    skip.update(nd.name for nd in internal_b)
                    break
    return matches, skip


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
    if ns == sorted(ns):
        return ix if out_shp == shp else g.view(ix, out_shp)
    return g.permute(ix, pm)


def _lower_exported_to_ir(
    ep: torch.export.ExportedProgram, name: str
) -> tuple[IRGraph, list[str], list[tuple[int, ...]], list[str], list[tuple[int, ...]], dict[str, str]]:
    """Lower a PyTorch ExportedProgram (ATen FX graph) into a canonical Velta IRGraph."""
    sig = ep.graph_signature
    mut_fqns = set(sig.buffers_to_mutate.values())
    g = IRGraph(name=name)

    param_t: dict[str, torch.Tensor] = {}
    seeds: dict[str, torch.Tensor] = {}
    state_by_fqn: dict[str, str] = {}
    user_in_names: list[str] = []
    user_in_shapes: list[tuple[int, ...]] = []
    env: dict[str, Any] = {}
    lazy_t: dict[str, torch.fx.Node] = {}
    sc_cache: dict[float, str] = {}
    vec_cache: dict[tuple[int, float], str] = {}
    c_cache: dict[str, str] = {}
    conv_w_cache: dict[str, str] = {}
    conv1d_w_cache: dict[str, Any] = {}
    t_w_cache: dict[str, str] = {}

    # 1. Classify placeholders
    for node in ep.graph.nodes:
        if node.op != "placeholder":
            continue
        pn = node.name
        if pn in sig.inputs_to_parameters:
            param_t[pn] = ep.state_dict[sig.inputs_to_parameters[pn]].detach().cpu()
        elif pn in sig.inputs_to_buffers:
            fqn = sig.inputs_to_buffers[pn]
            tb = (ep.state_dict[fqn] if fqn in ep.state_dict else ep.constants[fqn]).detach().cpu()
            if fqn in mut_fqns:
                dt, shp = _ir_dtype(tb.dtype), (tuple(int(d) for d in tb.shape) or (1,))
                env[pn] = state_by_fqn[fqn] = g.state(pn, shp, dtype=dt, init=_to_np(tb, dt).reshape(shp))
            else:
                seeds[pn] = tb
        elif pn in sig.inputs_to_lifted_tensor_constants:
            seeds[pn] = ep.constants[sig.inputs_to_lifted_tensor_constants[pn]].detach().cpu()
        elif pn in sig.user_inputs:
            v = node.meta["val"]
            dt = _ir_dtype(v.dtype)
            orig_shp = tuple(int(d) for d in v.shape)
            env[pn] = g.input(pn, orig_shp or (1,), dtype=dt)
            user_in_names.append(pn)
            user_in_shapes.append(orig_shp)
        else:
            raise NotImplementedError(f"Unsupported ExportedProgram placeholder: {pn!r}")

    # 2. Constant folding & HF decomposed RMSNorm / L2-norm pre-passes
    const_vals = _const_fold(ep, seeds)
    rmsnorm_matches, skip_nodes = _match_hf_rmsnorm(ep, const_vals)
    l2norm_matches, l2_skip = _match_l2norm(ep, const_vals)
    skip_nodes |= l2_skip

    def _sc(val: float) -> str:
        f = float(val)
        if f not in sc_cache:
            sc_cache[f] = g.const(f"%sc_{len(sc_cache)}", np.array([f], dtype=np.float32), dtype="bf16")
        return sc_cache[f]

    def _const_vec(dim: int, val: float) -> str:
        key = (dim, float(val))
        if key not in vec_cache:
            vec_cache[key] = g.const(f"%cv_{len(vec_cache)}_{dim}", np.full((dim,), float(val), dtype=np.float32), dtype="bf16")
        return vec_cache[key]

    def _ones(dim: int) -> str:
        return _const_vec(dim, 1.0)

    def _const_scalar(arg: Any) -> float | None:
        if _is_num(arg):
            return float(arg)
        if isinstance(arg, torch.fx.Node) and arg.name in const_vals:
            cv = const_vals[arg.name]
            if _is_num(cv):
                return float(cv)
            if isinstance(cv, torch.Tensor) and cv.numel() == 1:
                return float(cv.item())
        return None

    def _mat_const(cn: str, t: torch.Tensor) -> str:
        if cn not in c_cache:
            dt = _ir_dtype(t.dtype)
            arr = _to_np(t, dt)
            c_cache[cn] = g.const(f"%c_{cn}", arr.reshape(1) if arr.ndim == 0 else arr, dtype=dt)
        return c_cache[cn]

    def _param_ir(pn: str) -> str:
        if pn not in env:
            t = param_t[pn]
            dt = _ir_dtype(t.dtype)
            arr = _to_np(t, dt)
            env[pn] = g.weight(pn, arr.reshape(1) if arr.ndim == 0 else arr, dtype=dt)
        return env[pn]

    def _ir(arg: Any) -> str:
        if isinstance(arg, torch.fx.Node):
            nm = arg.name
            if nm in env:
                return env[nm]
            if nm in lazy_t:
                env[nm] = g.transpose(_ir(lazy_t[nm]), -2, -1)
                return env[nm]
            if nm in param_t:
                return _param_ir(nm)
            if nm in const_vals:
                cv = const_vals[nm]
                if isinstance(cv, torch.Tensor):
                    return _mat_const(nm, cv)
                if _is_num(cv):
                    return _sc(float(cv))
            raise KeyError(f"Unlowered FX node referenced: {nm!r}")
        if _is_num(arg):
            return _sc(float(arg))
        raise NotImplementedError(f"Cannot convert argument to Velta IR tensor: {type(arg).__name__}")

    def _require_float(op_ctx: str, *names: str) -> None:
        for tname in names:
            if g.tensors[tname].dtype not in ("bf16", "fp32"):
                raise NotImplementedError(
                    f"Floating-point op {op_ctx} does not support non-floating tensor {tname!r} (dtype={g.tensors[tname].dtype!r})"
                )

    def _align_shape(ir_name: str, node: torch.fx.Node) -> str:
        shp = _node_shape(node)
        if shp:
            cur = g.tensors[ir_name].shape
            if cur != shp and int(math.prod(cur)) == int(math.prod(shp)):
                return g.view(ir_name, shp)
        return ir_name

    def _bin(op: str, a: Any, b: Any, alpha: float = 1.0) -> str:
        if op == "mul":
            sb_s, sa_s = _const_scalar(b), _const_scalar(a)
            if sb_s is not None and not (isinstance(b, torch.fx.Node) and b.name in env):
                ia = _ir(a); _require_float(op, ia)
                return ia if sb_s == 1.0 else g.scale(ia, _sc(sb_s))
            if sa_s is not None and not (isinstance(a, torch.fx.Node) and a.name in env):
                ib = _ir(b); _require_float(op, ib)
                return ib if sa_s == 1.0 else g.scale(ib, _sc(sa_s))
        if alpha != 1.0:
            sb_s = _const_scalar(b)
            if sb_s is not None and not (isinstance(b, torch.fx.Node) and b.name in env):
                b, alpha = sb_s * alpha, 1.0
        ia, ib = _ir(a), _ir(b)
        _require_float(op, ia, ib)
        if alpha != 1.0:
            ib = g.scale(ib, _sc(alpha))
        fn = getattr(g, op)
        try:
            return fn(ia, ib)
        except ValueError:
            sa, sb = g.tensors[ia].shape, g.tensors[ib].shape
            nd = max(len(sa), len(sb))
            out = tuple(max(x, y) for x, y in zip((1,) * (nd - len(sa)) + sa, (1,) * (nd - len(sb)) + sb))
            return fn(_expand_to_shape(g, ia, out), _expand_to_shape(g, ib, out))

    def _matmul(a_n: torch.fx.Node, b_n: torch.fx.Node, force_tb: bool | None = None) -> str:
        b_tr = (isinstance(b_n, torch.fx.Node) and b_n.name in lazy_t) if force_tb is None else (not force_tb)
        b_src = lazy_t[b_n.name] if (force_tb is None and b_tr) else b_n
        ia = _ir(a_n)
        _require_float("matmul", ia)
        sa = g.tensors[ia].shape
        a_1d = len(sa) == 1
        if isinstance(b_src, torch.fx.Node) and b_src.name in param_t and param_t[b_src.name].ndim == 2:
            if b_tr:
                iw = _param_ir(b_src.name)
            else:
                if b_src.name not in t_w_cache:
                    t_w_cache[b_src.name] = g.weight(f"{b_src.name}_T", _to_np(param_t[b_src.name], "bf16").T.copy(), dtype="bf16")
                iw = t_w_cache[b_src.name]
            if a_1d:
                y2 = g.linear(g.view(ia, (1, sa[0])), iw)
                return g.view(y2, (g.tensors[y2].shape[1],))
            return g.linear(ia, iw)
        ib = _ir(b_src)
        _require_float("matmul", ib)
        sb = g.tensors[ib].shape
        tb = not b_tr
        b_1d = len(sb) == 1
        if a_1d and b_1d:
            if sa[0] != sb[0]:
                raise ValueError(f"1D matmul length mismatch: {sa} vs {sb}")
            return g.view(g.matmul(g.view(ia, (1, sa[0])), g.view(ib, (1, sb[0])), transpose_b=False), (1,))
        if a_1d and len(sb) == 2:
            y2 = g.matmul(g.view(ia, (1, sa[0])), ib, transpose_b=tb)
            return g.view(y2, (g.tensors[y2].shape[1],))
        if (not a_1d) and b_1d:
            y2 = g.matmul(g.view(ia, (int(math.prod(sa[:-1])), sa[-1])), g.view(ib, (1, sb[0])), transpose_b=False)
            return g.view(y2, sa[:-1])
        if len(sa) == 2 and len(sb) == 2:
            return g.matmul(ia, ib, transpose_b=tb)
        if len(sa) > 2 and len(sb) == 2:
            y2 = g.matmul(g.view(ia, (int(math.prod(sa[:-1])), sa[-1])), ib, transpose_b=tb)
            return g.view(y2, (*sa[:-1], g.tensors[y2].shape[1]))
        if a_1d:
            ia, sa = g.view(ia, (1, sa[0])), (1, sa[0])
        nd_b = max(len(sa) - 2, len(sb) - 2)
        out_b = tuple(max(x, y) for x, y in zip((1,) * (nd_b - (len(sa) - 2)) + sa[:-2], (1,) * (nd_b - (len(sb) - 2)) + sb[:-2]))
        ae = _expand_to_shape(g, ia, (*out_b, sa[-2], sa[-1]))
        be = _expand_to_shape(g, ib, (*out_b, sb[-2], sb[-1]))
        btot, m_d, k_d, n_d = int(math.prod(out_b)), sa[-2], sa[-1], (sb[-1] if tb else sb[-2])
        if btot == 1:
            res = g.view(g.matmul(g.view(ae, (m_d, k_d)), g.view(be, (sb[-2], sb[-1])), transpose_b=tb), (*out_b, m_d, n_d))
        else:
            a3, b3 = g.view(ae, (btot, m_d, k_d)), g.view(be, (btot, sb[-2], sb[-1]))
            outs = [
                g.view(g.matmul(g.view(g.slice(a3, 0, i, i + 1), (m_d, k_d)), g.view(g.slice(b3, 0, i, i + 1), (sb[-2], sb[-1])), transpose_b=tb), (1, m_d, n_d))
                for i in range(btot)
            ]
            res = g.view(g.cat(outs, dim=0), (*out_b, m_d, n_d))
        return g.view(res, (*out_b, n_d)) if a_1d else res

    def _sdpa(node: torch.fx.Node) -> str:
        args, kw = node.args, node.kwargs
        iq, ik, iv = _ir(args[0]), _ir(args[1]), _ir(args[2])
        _require_float("sdpa", iq, ik, iv)
        mask_n = args[3] if len(args) > 3 else kw.get("attn_mask")
        dp = float(args[4] if len(args) > 4 else kw.get("dropout_p", 0.0))
        if dp > 0.0:
            raise NotImplementedError(f"SDPA dropout_p > 0 is not supported (got {dp})")
        causal = bool(args[5] if len(args) > 5 else kw.get("is_causal", False))
        scale = kw.get("scale", args[6] if len(args) > 6 else None)
        sq_orig = g.tensors[iq].shape
        if len(sq_orig) == 3:
            iq, ik, iv = g.view(iq, (1, *sq_orig)), g.view(ik, (1, *g.tensors[ik].shape)), g.view(iv, (1, *g.tensors[iv].shape))
        b_sz, hq, sq, hd = g.tensors[iq].shape
        _, hkv, sk, hd_k = g.tensors[ik].shape
        _, hkv_v, sk_v, hd_v = g.tensors[iv].shape
        if hd != hd_k or hkv != hkv_v or sk != sk_v or hq % hkv != 0:
            raise NotImplementedError(f"SDPA shape mismatch: q={g.tensors[iq].shape}, k={g.tensors[ik].shape}, v={g.tensors[iv].shape}")
        grp = hq // hkv
        eff_sc = (1.0 / math.sqrt(hd)) if scale is None else float(scale)
        sc_c = _sc(eff_sc) if eff_sc != 1.0 else None
        cm_c = g.const(f"%cm_{node.name}", np.where(np.triu(np.ones((sq, sk), dtype=bool), k=1), -1e4, 0.0).astype(np.float32), dtype="bf16") if causal else None
        mask_ir: str | None = None
        if mask_n is not None:
            if isinstance(mask_n, torch.fx.Node) and mask_n.name in const_vals and isinstance(const_vals[mask_n.name], torch.Tensor):
                mt = const_vals[mask_n.name]
                mask_ir = g.const(f"%mk_{node.name}", np.where(mt.cpu().numpy(), 0.0, -1e4).astype(np.float32), dtype="bf16") if mt.dtype == torch.bool else _mat_const(mask_n.name, mt)
            else:
                if _node_dtype(mask_n) == torch.bool:
                    raise NotImplementedError("Dynamic boolean attn_mask is not supported; pass additive float mask or static mask")
                mask_ir = _ir(mask_n)
                _require_float("sdpa.attn_mask", mask_ir)
        qf = g.view(iq, (b_sz * hq, sq, hd))
        kf = g.view(ik, (b_sz * hkv, sk, hd))
        vf = g.view(iv, (b_sz * hkv, sk, hd_v))
        kv_c: dict[tuple[int, int], tuple[str, str]] = {}
        outs: list[str] = []
        for bi in range(b_sz):
            for hi in range(hq):
                kvi = hi // grp
                if (bi, kvi) not in kv_c:
                    idx_kv = bi * hkv + kvi
                    kv_c[(bi, kvi)] = (g.view(g.slice(kf, 0, idx_kv, idx_kv + 1), (sk, hd)), g.view(g.slice(vf, 0, idx_kv, idx_kv + 1), (sk, hd_v)))
                k2, v2 = kv_c[(bi, kvi)]
                q2 = g.view(g.slice(qf, 0, bi * hq + hi, bi * hq + hi + 1), (sq, hd))
                sc = g.matmul(q2, k2, transpose_b=False)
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
                        mi = hi if ms[0] > 1 else 0
                        m2 = g.view(g.slice(mask_ir, 0, mi, mi + 1), (ms[1], ms[2]))
                    elif len(ms) in (1, 2):
                        m2 = mask_ir
                    else:
                        raise NotImplementedError(f"Unsupported SDPA attn_mask shape {ms}")
                    sc = g.add(sc, m2)
                outs.append(g.view(g.matmul(g.softmax(sc), v2, transpose_b=True), (1, sq, hd_v)))
        return g.view(g.cat(outs, dim=0), (*sq_orig[:-1], hd_v))

    def _conv2d_args(x_n: Any, w_n: Any, bias_n: Any, st: list[int], pad_a: Any, dil: list[int], groups: int) -> str:
        if dil != [1, 1] or groups != 1 or not (isinstance(w_n, torch.fx.Node) and w_n.name in param_t):
            raise NotImplementedError(f"conv2d requires static weight, dilation=[1,1], groups=1 (got dil={dil}, groups={groups})")
        wt = param_t[w_n.name]
        cout, cin, kh, kw = (int(d) for d in wt.shape)
        if isinstance(pad_a, str):
            if pad_a == "valid":
                ph, pw = 0, 0
            elif pad_a == "same" and st == [1, 1] and kh % 2 == 1 and kw % 2 == 1:
                ph, pw = kh // 2, kw // 2
            else:
                raise NotImplementedError(f"Unsupported conv2d padding={pad_a!r} with stride={st}, k={(kh, kw)}")
        else:
            ph, pw = int(pad_a[0]), int(pad_a[1])
        if int(st[0]) < 1 or int(st[1]) < 1 or ph < 0 or pw < 0:
            raise NotImplementedError(f"conv2d requires stride >= 1 and padding >= 0 (got stride={st}, pad={(ph, pw)})")
        if w_n.name not in conv_w_cache:
            conv_w_cache[w_n.name] = g.weight(f"{w_n.name}_ohwc", np.transpose(_to_np(wt, "bf16"), (0, 2, 3, 1)).copy(), dtype="bf16")
        ir_w, ix = conv_w_cache[w_n.name], _ir(x_n)
        _require_float("conv2d", ix)
        b_sz, c_in, h_in, w_in = g.tensors[ix].shape
        if c_in != cin:
            raise ValueError(f"conv2d Cin mismatch: {c_in} vs {cin}")
        ir_b = _ir(bias_n) if bias_n is not None else None
        if ir_b is not None:
            _require_float("conv2d.bias", ir_b)
        b_outs = []
        for bi in range(b_sz):
            xc = g.view(g.slice(ix, 0, bi, bi + 1) if b_sz > 1 else ix, (cin, h_in, w_in))
            xh = g.view(xc, (h_in, w_in, 1)) if cin == 1 else g.permute(xc, (1, 2, 0))
            yh = g.conv2d(xh, ir_w, stride=(int(st[0]), int(st[1])), padding=(ph, pw))
            if ir_b is not None:
                yh = g.add(yh, ir_b)
            oh, ow, _ = g.tensors[yh].shape
            yc = g.view(yh, (1, oh, ow)) if cout == 1 else g.permute(yh, (2, 0, 1))
            b_outs.append(g.view(yc, (1, cout, oh, ow)))
        return b_outs[0] if b_sz == 1 else g.cat(b_outs, dim=0)

    def _conv1d_args(x_n: Any, w_n: Any, bias_n: Any, st: list[int], pad_a: Any, dil: list[int], groups: int, nm: str) -> str:
        if dil != [1] or not (isinstance(w_n, torch.fx.Node) and w_n.name in param_t):
            raise NotImplementedError(f"conv1d requires static weight and dilation=[1] (got dil={dil})")
        wt = param_t[w_n.name]
        if wt.ndim != 3:
            raise NotImplementedError(f"conv1d weight must be 3D (got {tuple(wt.shape)})")
        cout, cin_g, kw = (int(d) for d in wt.shape)
        s = int(st[0])
        if s < 1:
            raise NotImplementedError(f"conv1d requires stride >= 1 (got {s})")
        if isinstance(pad_a, str):
            if pad_a == "valid":
                pad = 0
            elif pad_a == "same" and s == 1 and kw % 2 == 1:
                pad = kw // 2
            else:
                raise NotImplementedError(f"Unsupported conv1d padding={pad_a!r} with stride={s}, k={kw}")
        else:
            pad = int(pad_a[0])
            if pad < 0:
                raise NotImplementedError(f"conv1d requires padding >= 0 (got {pad})")
        ix = _ir(x_n)
        _require_float("conv1d", ix)
        shp = g.tensors[ix].shape
        unbatched = len(shp) == 2
        if unbatched:
            ix = g.view(ix, (1, shp[0], shp[1]))
            shp = (1, shp[0], shp[1])
        elif len(shp) != 3:
            raise NotImplementedError(f"conv1d expects 2D or 3D input (got {shp})")
        b_sz, c_in, l_in = shp
        if c_in != cin_g * groups:
            raise ValueError(f"conv1d Cin mismatch: {c_in} vs {cin_g}*{groups}")
        ir_b = _ir(bias_n) if bias_n is not None else None
        if ir_b is not None:
            _require_float("conv1d.bias", ir_b)
        if groups == 1:
            ckey = (w_n.name, "g1")
            if ckey not in conv1d_w_cache:
                w_ohwc = np.transpose(_to_np(wt, "bf16"), (0, 2, 1)).reshape(cout, 1, kw, c_in).copy()
                conv1d_w_cache[ckey] = g.weight(f"{w_n.name}_c1d", w_ohwc, dtype="bf16")
            ir_w = conv1d_w_cache[ckey]
            b_outs = []
            for bi in range(b_sz):
                xc = g.view(g.slice(ix, 0, bi, bi + 1) if b_sz > 1 else ix, (c_in, l_in))
                xh = g.view(xc, (1, l_in, 1)) if c_in == 1 else g.view(g.permute(xc, (1, 0)), (1, l_in, c_in))
                yh = g.conv2d(xh, ir_w, stride=(1, s), padding=(0, pad))
                if ir_b is not None:
                    yh = g.add(yh, ir_b)
                l_out = g.tensors[yh].shape[1]
                y2 = g.view(yh, (l_out, cout))
                yc = g.view(y2, (1, l_out)) if cout == 1 else g.permute(y2, (1, 0))
                b_outs.append(g.view(yc, (1, cout, l_out)))
            out = b_outs[0] if b_sz == 1 else g.cat(b_outs, dim=0)
        elif groups == c_in and cout == c_in and cin_g == 1:
            l_out = (l_in + 2 * pad - kw) // s + 1
            if l_out < 1:
                raise ValueError(f"conv1d output length < 1: L={l_in}, pad={pad}, k={kw}, stride={s}")
            if l_in == kw and pad == 0 and s == 1:
                ckey = (w_n.name, "dw_fast")
                if ckey not in conv1d_w_cache:
                    conv1d_w_cache[ckey] = g.weight(f"{w_n.name}_dwf", _to_np(wt, "bf16").reshape(1, c_in, kw).copy(), dtype="bf16")
                out = g.reduce("sum", g.mul(ix, conv1d_w_cache[ckey]), keepdim=True)
                if ir_b is not None:
                    out = g.add(out, g.view(ir_b, (1, c_in, 1)))
            else:
                if pad > 0:
                    zp = g.const(f"%c1p_{nm}", np.zeros((b_sz, c_in, pad), dtype=np.float32), dtype="bf16")
                    xp = g.cat([zp, ix, zp], dim=2)
                else:
                    xp = ix
                xt = _perm_or_view(g, xp, (0, 2, 1))
                ckey = (w_n.name, "dw_taps")
                if ckey not in conv1d_w_cache:
                    w_np = _to_np(wt, "bf16").reshape(c_in, kw)
                    conv1d_w_cache[ckey] = [g.weight(f"{w_n.name}_t{ki}", w_np[:, ki].copy(), dtype="bf16") for ki in range(kw)]
                taps = conv1d_w_cache[ckey]
                acc: str | None = None
                for ki in range(kw):
                    x_tap = g.slice(xt, 1, ki, ki + l_out) if s == 1 else g.cat([g.slice(xt, 1, ki + o * s, ki + o * s + 1) for o in range(l_out)], dim=1)
                    term = g.mul(x_tap, taps[ki])
                    acc = term if acc is None else g.add(acc, term)
                assert acc is not None
                if ir_b is not None:
                    acc = g.add(acc, ir_b)
                out = _perm_or_view(g, acc, (0, 2, 1))
        else:
            raise NotImplementedError(f"conv1d only supports groups=1 or depthwise groups=Cin==Cout (got Cin={c_in}, Cout={cout}, groups={groups})")
        return g.view(out, g.tensors[out].shape[1:]) if unbatched else out

    def _pool2d(ix: str, mode: str, k: int) -> str:
        _require_float(f"pool2d.{mode}", ix)
        b_sz, ch, h, w = g.tensors[ix].shape
        oh, ow = (h * k, w * k) if mode == "bilinear" else (h // k, w // k)
        flat = g.view(ix, (b_sz * ch, h, w))
        planes = [g.view(g.pool(g.view(g.slice(flat, 0, i, i + 1), (h, w)), mode=mode, k=k), (1, oh, ow)) for i in range(b_sz * ch)]
        return g.view(g.cat(planes, dim=0), (b_sz, ch, oh, ow))

    # 3. Walk ATen FX graph and emit canonical Velta IR
    for node in ep.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if node.op != "call_function":
            raise NotImplementedError(f"Unsupported FX node op {node.op!r}: {node}")
        tgt, nm = node.target, node.name
        if tgt == aten._assert_tensor_metadata.default or nm in skip_nodes or nm in const_vals:
            continue
        if nm in rmsnorm_matches:
            x_orig, w_c, eps = rmsnorm_matches[nm]
            ix, iw = _ir(x_orig), _ir(w_c)
            _require_float("rmsnorm", ix, iw)
            env[nm] = g.rmsnorm(ix, iw, eps=eps)
        elif nm in l2norm_matches:
            x_orig, eps, exact_eps = l2norm_matches[nm]
            ix = _ir(x_orig)
            _require_float("l2norm", ix)
            d = g.tensors[ix].shape[-1]
            inv_sd = 1.0 / math.sqrt(d)
            eps_hw = eps if exact_eps else (10.0 ** max(-8, min(-1, round(math.log10(max(eps * eps, 1e-8))))))
            env[nm] = g.rmsnorm(g.scale(ix, _sc(math.sqrt(d))), _const_vec(d, inv_sd), eps=eps_hw)
        elif tgt in _NOOP_OPS:
            src = node.args[0]
            if isinstance(src, torch.fx.Node) and src.name in lazy_t:
                lazy_t[nm] = lazy_t[src.name]
            else:
                env[nm] = _ir(src)
        elif tgt in _CAST_OPS:
            src = node.args[0]
            s_dt, d_dt = _node_dtype(src), _node_dtype(node)
            if s_dt is None or d_dt is None:
                raise NotImplementedError(f"Missing dtype metadata on cast op {tgt}")
            if s_dt.is_floating_point != d_dt.is_floating_point or (d_dt == torch.bool and s_dt != torch.bool):
                raise NotImplementedError(f"Unsupported cross-domain dtype cast {s_dt} -> {d_dt} on Velta")
            if isinstance(src, torch.fx.Node) and src.name in lazy_t:
                lazy_t[nm] = lazy_t[src.name]
            else:
                env[nm] = _ir(src)
        elif tgt in (aten.dropout.default, aten.native_dropout.default):
            if (bool(node.args[2]) if len(node.args) > 2 else False) and (float(node.args[1]) if len(node.args) > 1 else 0.0) > 0.0:
                raise NotImplementedError("Training-mode dropout is not supported; call model.eval() first")
            ix = _ir(node.args[0])
            env[nm] = (ix, None) if tgt == aten.native_dropout.default else ix
        elif tgt in _VIEW_OPS:
            ix, shp = _ir(node.args[0]), _node_shape(node)
            if shp is None:
                raise NotImplementedError(f"Missing shape metadata on view op {tgt}")
            shp = shp or (1,)
            env[nm] = ix if g.tensors[ix].shape == shp else g.view(ix, shp)
        elif tgt == aten.expand.default:
            shp = _node_shape(node)
            if shp is None:
                raise NotImplementedError("Missing shape metadata on aten.expand.default")
            env[nm] = _expand_to_shape(g, _ir(node.args[0]), shp or (1,))
        elif tgt == aten.repeat_interleave.self_int:
            ix, reps = _ir(node.args[0]), int(node.args[1])
            if reps < 1:
                raise NotImplementedError(f"repeat_interleave requires repeats >= 1 (got {reps})")
            dim_a = node.args[2] if len(node.args) > 2 else node.kwargs.get("dim")
            shp = g.tensors[ix].shape
            if reps == 1:
                env[nm] = ix if dim_a is not None else (ix if len(shp) == 1 else g.view(ix, (g.tensors[ix].numel,)))
            elif dim_a is None:
                n_el = g.tensors[ix].numel
                env[nm] = g.view(g.cat([g.view(ix, (n_el, 1))] * reps, dim=1), (n_el * reps,))
            else:
                dim = int(dim_a) % len(shp)
                u = g.view(ix, (*shp[: dim + 1], 1, *shp[dim + 1 :]))
                env[nm] = g.view(g.cat([u] * reps, dim=dim + 1), (*shp[:dim], shp[dim] * reps, *shp[dim + 1 :]))
        elif tgt == aten.t.default:
            s_shp = _node_shape(node.args[0])
            if s_shp is not None and len(s_shp) < 2:
                env[nm] = _ir(node.args[0])
            else:
                lazy_t[nm] = node.args[0]
        elif tgt == aten.transpose.int:
            src, d0, d1 = node.args[0], int(node.args[1]), int(node.args[2])
            s_shp = _node_shape(src)
            if s_shp is not None and len(s_shp) == 2 and {d0 % 2, d1 % 2} == {0, 1}:
                lazy_t[nm] = src
            else:
                ix = _ir(src)
                nd = len(g.tensors[ix].shape)
                pm = list(range(nd))
                pm[d0 % nd], pm[d1 % nd] = pm[d1 % nd], pm[d0 % nd]
                env[nm] = _perm_or_view(g, ix, tuple(pm))
        elif tgt == aten.permute.default:
            ix = _ir(node.args[0])
            nd = len(g.tensors[ix].shape)
            env[nm] = _perm_or_view(g, ix, tuple(int(p) % nd for p in node.args[1]))
        elif tgt == aten.slice.Tensor:
            ix = _ir(node.args[0])
            shp = g.tensors[ix].shape
            dim = (int(node.args[1]) if len(node.args) > 1 else 0) % len(shp)
            dl = shp[dim]
            start = 0 if (len(node.args) <= 2 or node.args[2] is None) else int(node.args[2])
            end = dl if (len(node.args) <= 3 or node.args[3] is None) else int(node.args[3])
            step = 1 if len(node.args) <= 4 else int(node.args[4])
            if step != 1:
                raise NotImplementedError(f"aten.slice.Tensor only supports step=1 (got {step})")
            st = max(0, min(dl, start + dl if start < 0 else start))
            en = max(0, min(dl, end + dl if end < 0 else end))
            env[nm] = ix if (st == 0 and en == dl) else g.slice(ix, dim, st, en)
        elif tgt == aten.select.int:
            ix = _ir(node.args[0])
            shp = g.tensors[ix].shape
            dim = int(node.args[1]) % len(shp)
            idx = int(node.args[2]) + (shp[dim] if int(node.args[2]) < 0 else 0)
            sl = ix if shp[dim] == 1 else g.slice(ix, dim, idx, idx + 1)
            env[nm] = g.view(sl, (shp[:dim] + shp[dim + 1 :]) or (1,))
        elif tgt == aten.chunk.default:
            ix = _ir(node.args[0])
            dim = (int(node.args[2]) if len(node.args) > 2 else 0) % len(g.tensors[ix].shape)
            dl = g.tensors[ix].shape[dim]
            csz = math.ceil(dl / int(node.args[1]))
            env[nm] = tuple(g.slice(ix, dim, s, min(dl, s + csz)) for s in range(0, dl, csz))
        elif tgt in (aten.split.Tensor, aten.split_with_sizes.default):
            ix = _ir(node.args[0])
            dim = (int(node.args[2]) if len(node.args) > 2 else 0) % len(g.tensors[ix].shape)
            dl = g.tensors[ix].shape[dim]
            sizes = [int(s) for s in node.args[1]] if tgt == aten.split_with_sizes.default else (
                [int(node.args[1])] * (dl // int(node.args[1])) + ([dl % int(node.args[1])] if dl % int(node.args[1]) else [])
            )
            parts, cur = [], 0
            for sz in sizes:
                parts.append(g.slice(ix, dim, cur, cur + sz)); cur += sz
            env[nm] = tuple(parts)
        elif tgt == aten.unbind.int:
            ix = _ir(node.args[0])
            shp = g.tensors[ix].shape
            dim = (int(node.args[1]) if len(node.args) > 1 else 0) % len(shp)
            out_shp = (shp[:dim] + shp[dim + 1 :]) or (1,)
            env[nm] = tuple(g.view(g.slice(ix, dim, i, i + 1), out_shp) for i in range(shp[dim]))
        elif tgt == aten.cat.default:
            xs = [_ir(t) for t in node.args[0]]
            env[nm] = xs[0] if len(xs) == 1 else g.cat(xs, dim=int(node.args[1]) if len(node.args) > 1 else 0)
        elif tgt == aten.embedding.default:
            w_n, idx_n = node.args[0], node.args[1]
            w_t = param_t.get(w_n.name, const_vals.get(w_n.name)) if isinstance(w_n, torch.fx.Node) else None
            idx_t = const_vals.get(idx_n.name) if isinstance(idx_n, torch.fx.Node) else None
            if not (isinstance(w_t, torch.Tensor) and isinstance(idx_t, torch.Tensor)
                    and w_t.dtype.is_floating_point and not idx_t.dtype.is_floating_point and idx_t.dtype != torch.bool):
                raise NotImplementedError("aten.embedding requires static float weight and constant integer indices on Velta")
            emb_t = torch.nn.functional.embedding(idx_t.to(torch.long), w_t.to(torch.float32))
            env[nm] = g.const(f"%emb_{nm}", _to_np(emb_t, "bf16"), dtype="bf16")
        elif tgt == operator.getitem:
            env[nm] = env[node.args[0].name][node.args[1]]
        elif tgt == aten.linear.default:
            w_n = node.args[1]
            if isinstance(w_n, torch.fx.Node) and w_n.name in param_t:
                ix, iw = _ir(node.args[0]), _ir(w_n)
                _require_float("linear", ix, iw)
                y = g.linear(ix, iw)
            else:
                y = _matmul(node.args[0], w_n, force_tb=False)
            if len(node.args) > 2 and node.args[2] is not None:
                ib = _ir(node.args[2]); _require_float("linear.bias", ib)
                y = g.add(y, ib)
            env[nm] = y
        elif tgt in (aten.mm.default, aten.matmul.default, aten.bmm.default, aten.dot.default, aten.mv.default):
            env[nm] = _matmul(node.args[0], node.args[1])
        elif tgt == aten.addmm.default:
            beta, alpha = float(node.kwargs.get("beta", 1.0)), float(node.kwargs.get("alpha", 1.0))
            y = _matmul(node.args[1], node.args[2])
            if alpha != 1.0:
                y = g.scale(y, _sc(alpha))
            ib = _ir(node.args[0]); _require_float("addmm.bias", ib)
            env[nm] = g.add(y, g.scale(ib, _sc(beta)) if beta != 1.0 else ib)
        elif tgt in (aten.conv2d.default, aten.conv2d.padding):
            a = node.args
            env[nm] = _conv2d_args(
                a[0], a[1], a[2] if len(a) > 2 else None,
                list(a[3]) if len(a) > 3 else [1, 1], a[4] if len(a) > 4 else [0, 0],
                list(a[5]) if len(a) > 5 else [1, 1], int(a[6]) if len(a) > 6 else 1,
            )
        elif tgt in (aten.conv1d.default, aten.conv1d.padding):
            a = node.args
            env[nm] = _conv1d_args(
                a[0], a[1], a[2] if len(a) > 2 else None,
                list(a[3]) if len(a) > 3 else [1], a[4] if len(a) > 4 else [0],
                list(a[5]) if len(a) > 5 else [1], int(a[6]) if len(a) > 6 else 1, nm,
            )
        elif tgt == aten.convolution.default:
            x_n, w_n, b_n, st, pad_a, dil, transp, out_pad, groups = node.args[:9]
            if bool(transp) or any(int(v) != 0 for v in out_pad):
                raise NotImplementedError("Transposed convolution is not supported on Velta")
            st_l, dil_l = [int(v) for v in st], [int(v) for v in dil]
            if len(st_l) == 1:
                env[nm] = _conv1d_args(x_n, w_n, b_n, st_l, [int(v) for v in pad_a], dil_l, int(groups), nm)
            elif len(st_l) == 2:
                env[nm] = _conv2d_args(x_n, w_n, b_n, st_l, [int(v) for v in pad_a], dil_l, int(groups))
            else:
                raise NotImplementedError(f"Unsupported {len(st_l)}D convolution on Velta")
        elif tgt == aten.scaled_dot_product_attention.default:
            env[nm] = _sdpa(node)
        elif tgt == aten.rms_norm.default:
            ix, nshp = _ir(node.args[0]), list(node.args[1])
            _require_float("rms_norm", ix)
            if len(nshp) != 1 or int(nshp[0]) != g.tensors[ix].shape[-1]:
                raise NotImplementedError(f"rms_norm only supports last-dim norm (got {nshp})")
            w_n = node.args[2] if len(node.args) > 2 else None
            eps = float(node.args[3]) if (len(node.args) > 3 and node.args[3] is not None) else 1e-6
            if not _is_hw_rmsnorm_eps(eps):
                raise NotImplementedError(f"rms_norm requires hardware-representable eps == 10**-k (k in 1..8), got {eps}")
            iw = _ir(w_n) if w_n is not None else _ones(int(nshp[0]))
            _require_float("rms_norm.weight", iw)
            env[nm] = g.rmsnorm(ix, iw, eps=eps)
        elif tgt in (aten.layer_norm.default, aten.native_layer_norm.default):
            ix, nshp = _ir(node.args[0]), list(node.args[1])
            _require_float("layer_norm", ix)
            if len(nshp) != 1 or int(nshp[0]) != g.tensors[ix].shape[-1]:
                raise NotImplementedError(f"layer_norm only supports last-dim norm (got {nshp})")
            w_n = node.args[2] if len(node.args) > 2 else None
            b_n = node.args[3] if len(node.args) > 3 else None
            eps = float(node.args[4]) if (len(node.args) > 4 and node.args[4] is not None) else 1e-5
            if not _is_hw_rmsnorm_eps(eps):
                raise NotImplementedError(f"layer_norm requires hardware-representable eps == 10**-k (k in 1..8), got {eps}")
            iw = _ir(w_n) if w_n is not None else _ones(int(nshp[0]))
            _require_float("layer_norm.weight", iw)
            mu = g.reduce("mean", ix, keepdim=True)
            y = g.rmsnorm(g.sub(ix, mu), iw, eps=eps)
            if b_n is not None:
                ib = _ir(b_n); _require_float("layer_norm.bias", ib)
                y = g.add(y, ib)
            env[nm] = (y, mu, None) if tgt == aten.native_layer_norm.default else y
        elif tgt in (aten.softmax.int, aten._softmax.default):
            ix = _ir(node.args[0])
            _require_float("softmax", ix)
            if (int(node.args[1]) % len(g.tensors[ix].shape)) != len(g.tensors[ix].shape) - 1:
                raise NotImplementedError(f"softmax only supports last dim (got dim={node.args[1]})")
            env[nm] = g.softmax(ix)
        elif tgt in _RED_OPS:
            out_dt = node.kwargs.get("dtype") or _node_dtype(node)
            if out_dt is not None and not out_dt.is_floating_point:
                raise NotImplementedError(f"Reduction {tgt} with non-floating output dtype {out_dt} is not supported on Velta")
            ix = _ir(node.args[0])
            _require_float(str(tgt), ix)
            raw_dims = node.args[1] if len(node.args) > 1 else None
            keepdim = bool(node.args[2]) if len(node.args) > 2 else False
            shp = g.tensors[ix].shape
            is_full = (raw_dims is None or len(raw_dims) == 0 or
                       sorted(int(d) % len(shp) for d in raw_dims) == list(range(len(shp))))
            if is_full:
                flat = ix if len(shp) == 1 else g.view(ix, (g.tensors[ix].numel,))
                r = g.reduce(_RED_OPS[tgt], flat, keepdim=False)
                env[nm] = g.view(r, (1,) * len(shp)) if keepdim else r
            else:
                dims = list(raw_dims)
                if len(dims) != 1 or (int(dims[0]) % len(shp)) != len(shp) - 1:
                    raise NotImplementedError(f"Reduction {tgt} only supports last dim or full reduction (got dims={dims})")
                env[nm] = g.reduce(_RED_OPS[tgt], ix, keepdim=keepdim)
        elif tgt in _FULL_RED_OPS:
            out_dt = node.kwargs.get("dtype") or _node_dtype(node)
            if out_dt is not None and not out_dt.is_floating_point:
                raise NotImplementedError(f"Reduction {tgt} with non-floating output dtype {out_dt} is not supported on Velta")
            ix = _ir(node.args[0])
            _require_float(str(tgt), ix)
            flat = ix if len(g.tensors[ix].shape) == 1 else g.view(ix, (g.tensors[ix].numel,))
            env[nm] = g.reduce(_FULL_RED_OPS[tgt], flat, keepdim=False)
        elif tgt in _UNARY_EW:
            if tgt == aten.gelu.default:
                approx = node.kwargs.get("approximate", node.args[1] if len(node.args) > 1 else "none")
                if approx not in ("none", "tanh"):
                    raise NotImplementedError(f"Unsupported gelu approximate={approx!r}")
            ix = _ir(node.args[0]); _require_float(str(tgt), ix)
            env[nm] = getattr(g, _UNARY_EW[tgt])(ix)
        elif tgt == aten.softplus.default:
            beta = float(node.args[1]) if len(node.args) > 1 else float(node.kwargs.get("beta", 1.0))
            thresh = float(node.args[2]) if len(node.args) > 2 else float(node.kwargs.get("threshold", 20.0))
            if beta <= 0.0 or thresh < 10.0:
                raise NotImplementedError(f"softplus requires beta > 0 and threshold >= 10 (got beta={beta}, threshold={thresh})")
            ix = _ir(node.args[0]); _require_float("softplus", ix)
            u = ix if beta == 1.0 else g.scale(ix, _sc(beta))
            r = g.relu(u)
            t = g.exp(g.add(u, g.scale(r, _sc(-2.0))))
            poly = g.mul(g.add(g.mul(g.add(g.mul(g.add(g.scale(t, _sc(-0.0923)), _sc(0.2810)), t), _sc(-0.4955)), t), _sc(0.9999)), t)
            sp = g.add(r, poly)
            env[nm] = sp if beta == 1.0 else g.scale(sp, _sc(1.0 / beta))
        elif tgt == aten.abs.default:
            ix = _ir(node.args[0]); _require_float("abs", ix)
            env[nm] = g.sub(g.scale(g.relu(ix), _sc(2.0)), ix)
        elif tgt in (aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default):
            ix = _ir(node.args[0]); _require_float(str(tgt), ix)
            lo_a = (node.args[1] if len(node.args) > 1 else node.kwargs.get("min")) if tgt != aten.clamp_max.default else None
            hi_a = (
                (node.args[2] if len(node.args) > 2 else node.kwargs.get("max")) if tgt == aten.clamp.default
                else ((node.args[1] if len(node.args) > 1 else node.kwargs.get("max")) if tgt == aten.clamp_max.default else None)
            )
            y = ix
            if lo_a is not None:
                lo = _const_scalar(lo_a)
                if lo is None or (isinstance(lo_a, torch.fx.Node) and lo_a.name in env):
                    raise NotImplementedError(f"{tgt} requires constant scalar min bound")
                y = g.relu(y) if lo == 0.0 else g.add(g.relu(g.sub(y, _sc(lo))), _sc(lo))
            if hi_a is not None:
                hi = _const_scalar(hi_a)
                if hi is None or (isinstance(hi_a, torch.fx.Node) and hi_a.name in env):
                    raise NotImplementedError(f"{tgt} requires constant scalar max bound")
                y = g.sub(_sc(hi), g.relu(g.sub(_sc(hi), y)))
            env[nm] = y
        elif tgt == aten.pow.Tensor_Scalar and node.args[1] == 2:
            ix = _ir(node.args[0]); _require_float("pow", ix)
            env[nm] = g.mul(ix, ix)
        elif tgt == aten.neg.default:
            ix = _ir(node.args[0]); _require_float("neg", ix)
            env[nm] = g.scale(ix, _sc(-1.0))
        elif tgt in _ADD_OPS:
            env[nm] = _align_shape(_bin("add", node.args[0], node.args[1], alpha=float(node.kwargs.get("alpha", 1.0))), node)
        elif tgt in _SUB_OPS:
            env[nm] = _align_shape(_bin("sub", node.args[0], node.args[1], alpha=float(node.kwargs.get("alpha", 1.0))), node)
        elif tgt in (aten.rsub.Scalar, aten.rsub.Tensor):
            env[nm] = _align_shape(_bin("sub", node.args[1], node.args[0], alpha=float(node.kwargs.get("alpha", 1.0))), node)
        elif tgt in _MUL_OPS:
            env[nm] = _align_shape(_bin("mul", node.args[0], node.args[1]), node)
        elif tgt in _DIV_OPS:
            val = _const_scalar(node.args[1])
            if val is None or (isinstance(node.args[1], torch.fx.Node) and node.args[1].name in env):
                raise NotImplementedError(f"aten.div only supports constant scalar divisor (got {node.args[1]!r})")
            if val == 0.0:
                raise ZeroDivisionError("Division by zero in aten.div")
            ix = _ir(node.args[0]); _require_float("div", ix)
            env[nm] = _align_shape(g.scale(ix, _sc(1.0 / val)), node)
        elif tgt in (aten.max_pool2d.default, aten.max_pool2d_with_indices.default, aten.avg_pool2d.default):
            ix, ks = _ir(node.args[0]), list(node.args[1])
            st = list(node.args[2]) if (len(node.args) > 2 and node.args[2]) else ks
            pad = list(node.args[3]) if len(node.args) > 3 else [0, 0]
            is_avg = tgt == aten.avg_pool2d.default
            dil = [1, 1] if is_avg else (list(node.args[4]) if len(node.args) > 4 else [1, 1])
            ceil_m = bool((node.args[4] if len(node.args) > 4 else False) if is_avg else (node.args[5] if len(node.args) > 5 else False))
            div_ov = (node.args[6] if len(node.args) > 6 else None) if is_avg else None
            if len(ks) != 2 or ks[0] != ks[1] or st != ks or pad != [0, 0] or dil != [1, 1] or ceil_m or div_ov is not None:
                raise NotImplementedError(f"{tgt} requires square non-overlapping k=stride, pad=0, dilation=1, ceil_mode=False")
            y = _pool2d(ix, "avgpool" if is_avg else "maxpool", int(ks[0]))
            env[nm] = (y, None) if tgt == aten.max_pool2d_with_indices.default else y
        elif tgt in (aten.upsample_bilinear2d.default, aten.upsample_bilinear2d.vec):
            ix = _ir(node.args[0])
            _, _, h, w = g.tensors[ix].shape
            if not (bool(node.args[2]) if len(node.args) > 2 else False):
                raise NotImplementedError("upsample_bilinear2d on Velta requires align_corners=True")
            out_sz = node.args[1]
            oh, ow = (int(out_sz[0]), int(out_sz[1])) if out_sz is not None else (int(round(h * float(node.args[3][0]))), int(round(w * float(node.args[3][1]))))
            if oh % h != 0 or ow % w != 0 or (oh // h) != (ow // w) or oh < h:
                raise NotImplementedError(f"upsample_bilinear2d requires uniform integer upscale factor (got {(h, w)} -> {(oh, ow)})")
            env[nm] = _pool2d(ix, "bilinear", oh // h)
        else:
            raise NotImplementedError(f"Unsupported ATen op in Velta PyTorch frontend: {tgt} (node={nm!r})")

    # 4. Bind mutated buffer states & user outputs via ExportGraphSignature
    by_name = {n.name: n for n in ep.graph.nodes}
    user_out_names: list[str] = []
    user_out_shapes: list[tuple[int, ...]] = []
    for spec in sig.output_specs:
        if spec.kind == OutputKind.BUFFER_MUTATION:
            st_ir, new_ir = state_by_fqn[spec.target], _ir(by_name[spec.arg.name])
            st_dt = g.tensors[st_ir].dtype
            if g.tensors[new_ir].dtype != st_dt:
                new_ir = g.copy(new_ir, out_dtype=st_dt)
            g.update_state(st_ir, new_ir)
        elif spec.kind == OutputKind.USER_OUTPUT:
            out_nd = by_name[spec.arg.name]
            out_ir = _ir(out_nd)
            g.mark_output(out_ir)
            user_out_names.append(out_ir)
            shp = _node_shape(out_nd)
            user_out_shapes.append(g.tensors[out_ir].shape if shp is None else shp)
        else:
            raise NotImplementedError(f"Unsupported ExportedProgram output kind: {spec.kind}")

    g.validate_ssa()
    return g, user_in_names, user_in_shapes, user_out_names, user_out_shapes, state_by_fqn


class VeltaModule:
    """Compiled PyTorch module executing zero-rewrite on a VeltaBackend."""

    def __init__(
        self, *, source_module: nn.Module, compiled: CompiledGraph, ir_graph: IRGraph,
        backend: VeltaBackend, input_names: list[str], input_shapes: list[tuple[int, ...]],
        output_names: list[str], output_shapes: list[tuple[int, ...]],
        out_spec: Any, state_by_fqn: dict[str, str],
    ) -> None:
        self._source_module = source_module
        self.compiled = compiled
        self.ir_graph = ir_graph
        self.bank_proof: BankConflictProof = compiled.bank_proof
        self.backend = backend
        self.last_result: ExecResult | None = None
        self._input_names = input_names
        self._input_shapes = input_shapes
        self._output_names = output_names
        self._output_shapes = output_shapes
        self._out_spec = out_spec
        self._state_by_fqn = state_by_fqn

    def __call__(self, *inputs: torch.Tensor) -> Any:
        if len(inputs) != len(self._input_names):
            raise ValueError(f"Expected {len(self._input_names)} input(s), got {len(inputs)}")
        feed: dict[str, np.ndarray] = {}
        for nm, exp_shp, t in zip(self._input_names, self._input_shapes, inputs):
            if tuple(t.shape) != exp_shp:
                raise ValueError(f"Input {nm!r} shape {tuple(t.shape)} != expected {exp_shp}")
            _, ir_shp, dt = self.compiled.io_addrs[nm]
            feed[nm] = _to_np(t, dt).reshape(ir_shp)
        outs_np, res = self.compiled.execute(self.backend, feed)
        self.last_result = res
        out_t = [torch.from_numpy(outs_np[nm].copy()).reshape(oshp) for nm, oshp in zip(self._output_names, self._output_shapes)]
        return pytree.tree_unflatten(out_t, self._out_spec)

    def sync_states_to_module(self) -> None:
        """Read persisted DRAM states back into the original PyTorch module's buffers."""
        bufs = dict(self._source_module.named_buffers())
        with torch.no_grad():
            for fqn, st_ir in self._state_by_fqn.items():
                if fqn not in bufs or st_ir not in self.compiled.io_addrs:
                    continue
                addr, shape, dt = self.compiled.io_addrs[st_ir]
                arr = _decode_typed(self.backend.read_dram(addr, int(math.prod(shape)) * (2 if dt == "bf16" else 4)), shape, dt)
                buf = bufs[fqn]
                buf.copy_(torch.from_numpy(arr.copy()).reshape(buf.shape).to(dtype=buf.dtype, device=buf.device))


def compile(
    model: nn.Module,
    example_inputs: tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor,
    *,
    backend: VeltaBackend | None = None,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None,
    n_tile: int = 256,
    k_tile: int = 256,
    m_tile: int = 32,
    verify_banks: bool = True,
    _strict_export: bool = True,
    _forbid_mutated_buffers: bool = False,
) -> VeltaModule:
    """Zero-rewrite compile any supported PyTorch nn.Module to a verified VeltaModule."""
    ex = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    with torch.no_grad():
        ep = torch.export.export(model, ex, strict=_strict_export).run_decompositions(decomp_table={})
    if _forbid_mutated_buffers and ep.graph_signature.buffers_to_mutate:
        raise NotImplementedError(
            "torch.compile(..., backend=velta.torch_backend()) does not support in-place buffer mutations; "
            "use velta.compile(model, example_inputs) with sync_states_to_module() for stateful modules"
        )
    ir_graph, in_names, in_shapes, out_names, out_shapes, state_by_fqn = _lower_exported_to_ir(ep, type(model).__name__)
    eff_cfg = backend.cfg if backend is not None else cfg
    compiled = compile_graph(
        ir_graph, cfg=eff_cfg, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides,
        n_tile=n_tile, k_tile=k_tile, m_tile=m_tile, verify_banks=verify_banks,
    )
    if backend is None:
        need_mb = max(16, math.ceil((compiled.dram_used + len(compiled.program) + 65536) / (1024 * 1024)) + 4)
        backend = SimBackend(dram_mb=need_mb, cfg=eff_cfg)
    compiled.load_into(backend)
    return VeltaModule(
        source_module=model, compiled=compiled, ir_graph=ir_graph, backend=backend,
        input_names=in_names, input_shapes=in_shapes, output_names=out_names, output_shapes=out_shapes,
        out_spec=ep.call_spec.out_spec, state_by_fqn=state_by_fqn,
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
    src = getattr(ga, "source", None)
    if getattr(getattr(src, "base", None), "member", None) != "_buffers":
        return False
    seen: set[torch.fx.Node] = set()
    stack = [ph]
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
            if (u.op == "call_method" and ts.endswith("_")) or (
                u.op == "call_function" and (u.target in _MUT_FN_OPS or ts.endswith("_") or ".copy_" in ts)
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
    *,
    backend: VeltaBackend | None = None,
    cfg: TileConfig = EDGE_LPDDR5X_CFG,
    linear_fmt: str = "mx4",
    fmt_overrides: dict[str, str] | None = None,
    n_tile: int = 256,
    k_tile: int = 256,
    m_tile: int = 32,
    verify_banks: bool = True,
) -> Callable[[torch.fx.GraphModule, list[torch.Tensor]], Callable[..., Any]]:
    """Drop-in `torch.compile(model, backend=velta.torch_backend(...))` backend."""
    compiled_modules: list[VeltaModule] = []

    def _compiler_fn(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
        phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        params = {i: t for i, t in enumerate(example_inputs) if isinstance(t, nn.Parameter)}
        bufs = {
            i: t for i, t in enumerate(example_inputs)
            if i not in params and i < len(phs) and _is_lifted_const_buf(phs[i])
        }
        dyn_idxs = [i for i in range(len(example_inputs)) if i not in params and i not in bufs]
        wrapper = _DynamoParamWrapper(gm, params, bufs, dyn_idxs, len(example_inputs)).eval()
        vmod = compile(
            wrapper, tuple(example_inputs[i].detach() for i in dyn_idxs),
            backend=backend, cfg=cfg, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides,
            n_tile=n_tile, k_tile=k_tile, m_tile=m_tile, verify_banks=verify_banks,
            _strict_export=False, _forbid_mutated_buffers=True,
        )
        compiled_modules.append(vmod)

        def _run(*args: torch.Tensor) -> Any:
            return vmod(*(args[i] for i in dyn_idxs))

        _run.velta_module = vmod  # type: ignore[attr-defined]
        return _run

    _compiler_fn.compiled_modules = compiled_modules  # type: ignore[attr-defined]
    return _compiler_fn
