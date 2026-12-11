"""Mechanical 1-to-1 PyTorch frontend for Velta (torch.export + torch.compile)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.export.graph_signature import InputKind, OutputKind
from torch.utils import _pytree as pytree

from velta.compiler import BankProof, CompiledGraph, compile_graph
from velta.helpers import align
from velta.ir import IRGraph
from velta.runtime import ExecResult, SimBackend, VeltaBackend
from velta.sim import RTL_EXACT_CFG, TileConfig

_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool)
_BIN_OPS = {"aten.add": "add", "aten.sub": "sub", "aten.mul": "mul", "aten.maximum": "max", "aten.minimum": "min"}
# erf(z) = 1 - t * poly(t) * exp(-z * z), t = 1 / (1 + p * z), z >= 0.
# Abramowitz and Stegun 7.1.26. Highest power first.
_ERF_P = 0.3275911
_ERF_COEFFS = (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592)
# The same coefficients halved, for GELU.
_HALF_ERF_COEFFS = tuple(0.5 * c for c in _ERF_COEFFS)
# Velta has no fp16 or fp64 tensors.
_NO_VELTA_DTYPE = (torch.float16, torch.float64)
# Batch norm ops that torch.export emits for a module in training mode.
_TRAIN_BATCH_NORM = ("aten._native_batch_norm_legit_functional", "aten._native_batch_norm_legit")


def _to_np(t: torch.Tensor) -> tuple[np.ndarray, str]:
    t = t.detach().cpu().contiguous()
    if t.dtype in _INT_DTYPES:
        return t.to(torch.int64).numpy(), "u32"
    return t.to(torch.float32).numpy(), ("bf16" if t.dtype == torch.bfloat16 else "fp32")


def _vdt(dt: torch.dtype, default_float: str = "bf16") -> str:
    """Map a torch dtype to a Velta dtype. float64 maps like float32."""
    if dt in _INT_DTYPES:
        return "u32"
    if dt in (torch.float32, torch.float64) and default_float == "fp32":
        return "fp32"
    return "bf16"


def _requested_vdt(dt: torch.dtype, what: str) -> str:
    """The Velta dtype for a dtype= argument. Raises for fp16, which Velta cannot honor."""
    if dt == torch.float16:
        raise NotImplementedError(f"{what} with dtype=torch.float16 is not supported")
    return _vdt(dt, "fp32")


def _pair(v: Any) -> tuple[int, int]:
    return (int(v[0]), int(v[1])) if isinstance(v, (tuple, list)) else (int(v), int(v))


def _op_name(target: Any) -> str:
    s = str(target)
    return f"aten.{s.split('.')[1]}" if s.startswith("aten.") else getattr(target, "__name__", s)


class _Unsupported:
    """An op output the frontend cannot compute. Using it raises NotImplementedError."""

    def __init__(self, what: str) -> None:
        self.what = what


def _with_unused_stats(op: str, y: str) -> tuple[Any, ...]:
    """The (y, mean, rstd) result of a native norm op. Using mean or rstd raises."""
    stats = _Unsupported(f"{op[5:]}: mean and rstd outputs are not supported")
    return (y, stats, stats)


class _TorchLowerer:
    """Mechanical 1-to-1 ATen -> Velta 10-op algebraic IR converter."""

    def __init__(self, ep: Any, linear_fmt: str) -> None:
        self.ep, self.linear_fmt, self.g = ep, linear_fmt, IRGraph("torch_module")
        self.env: dict[str, Any] = {}
        self.static_np: dict[str, np.ndarray] = {}
        self.weight_map: dict[str, str] = {}
        self.t_weight_map: dict[str, str] = {}
        self.user_inputs: list[tuple[str, torch.dtype]] = []
        self.state_fqns: dict[str, str] = {}

    def _as_ir(self, x: Any, dtype: str = "fp32") -> str:
        if isinstance(x, str):
            return x
        if isinstance(x, (int, float, bool)):
            return self.g.scalar(float(x), dtype=dtype)
        raise TypeError(f"Expected IR tensor or scalar, got {type(x).__name__}")

    def _get(self, name: str) -> Any:
        val = self.env[name]
        if isinstance(val, _Unsupported):
            raise NotImplementedError(val.what)
        return val

    def _resolve(self, v: Any) -> Any:
        if isinstance(v, torch.fx.Node):
            return self._get(v.name)
        return type(v)(self._resolve(x) for x in v) if isinstance(v, (list, tuple)) else v

    def _expand_to(self, x: str, target: tuple[int, ...]) -> str:
        cur, sx = x, self.g.spec(x)
        if sx.ndim < len(target):
            cur = self.g.view(cur, (1,) * (len(target) - sx.ndim) + sx.shape)
        for ax, (dc, dt) in enumerate(zip(self.g.spec(cur).shape, target)):
            if dc != dt:
                if dc != 1:
                    raise ValueError(f"Cannot expand dim {ax} from {dc} to {dt}")
                cur = self.g.cat([cur] * dt, axis=ax)
        return cur

    def _pool2d(self, x: str, ksz: tuple[int, int], st: tuple[int, int], pad: tuple[int, int], mode: str) -> str:
        g, sx = self.g, self.g.spec(x)
        b, c, h, w = sx.shape
        kh, kw, sh, sw, ph, pw = ksz[0], ksz[1], st[0], st[1], pad[0], pad[1]
        hout, wout, pv = (h + 2 * ph - kh) // sh + 1, (w + 2 * pw - kw) // sw + 1, (-1e9 if mode == "max" else 0.0)
        xp = x if sx.dtype == "fp32" else g.alu("cast", x, out_dtype="fp32")
        if ph > 0:
            p = g.const(g._fresh("ppadh"), np.full((b, c, ph, w), pv, dtype=np.float32), "fp32")
            xp = g.cat([p, xp, p], axis=2)
        if pw > 0:
            p = g.const(g._fresh("ppadw"), np.full((b, c, h + 2 * ph, pw), pv, dtype=np.float32), "fp32")
            xp = g.cat([p, xp, p], axis=3)
        acc: str | None = None
        for ky in range(kh):
            xh = g.slice(xp, 2, ky, ky + (hout - 1) * sh + 1, step=sh)
            for kx in range(kw):
                patch = g.slice(xh, 3, kx, kx + (wout - 1) * sw + 1, step=sw)
                acc = patch if acc is None else g.alu("max" if mode == "max" else "add", acc, patch, out_dtype="fp32")
        assert acc is not None
        if mode == "avg":
            acc = g.alu("mul", acc, g.scalar(1.0 / (kh * kw), "fp32"), out_dtype="fp32")
        return acc if sx.dtype == "fp32" else g.alu("cast", acc, out_dtype=sx.dtype)

    def _gelu_erf(self, x: str) -> str:
        """Exact GELU, written without cancellation for large negative x.

        gelu(x) = 0.5 * x * (1 + erf(z)), z = |x| / sqrt(2). With erf(z) = 1 - t * poly(t) *
        exp(-z * z), this is max(x, 0) - |x| * 0.5 * t * poly(t) * exp(-z * z).
        """
        g, f32 = self.g, "fp32"
        a = g.alu("abs", x, out_dtype=f32)
        pz = g.alu("mul", a, g.scalar(_ERF_P * math.sqrt(0.5), f32))
        t = g.sfu("recip", g.alu("add", pz, g.scalar(1.0, f32)))
        poly = g.scalar(_HALF_ERF_COEFFS[0], f32)
        for c in _HALF_ERF_COEFFS[1:]:
            poly = g.alu("mul", poly, t)
            poly = g.alu("add", poly, g.scalar(c, f32))
        neg_half_a = g.alu("mul", a, g.scalar(-0.5, f32))
        gauss = g.exp(g.alu("mul", a, neg_half_a))
        tail = g.alu("mul", poly, t)
        tail = g.alu("mul", tail, gauss)
        tail = g.alu("mul", tail, a)
        relu = g.alu("max", x, g.scalar(0.0, f32), out_dtype=f32)
        return g.alu("sub", relu, tail, out_dtype=g.spec(x).dtype)

    def convert(self) -> tuple[IRGraph, list[tuple[str, torch.dtype]], dict[str, str], list[str]]:
        sig = self.ep.graph_signature
        mutated = {o.target for o in sig.output_specs if o.kind == OutputKind.BUFFER_MUTATION}
        in_specs = {i.arg.name: i for i in sig.input_specs}
        for nd in self.ep.graph.nodes:
            # Check before lowering: the num_batches_tracked update comes first.
            if nd.op == "call_function" and _op_name(nd.target) in _TRAIN_BATCH_NORM:
                raise NotImplementedError("batch_norm in training mode is not supported")
        for nd in self.ep.graph.nodes:
            if nd.op != "placeholder":
                continue
            sp = in_specs[nd.name]
            if sp.kind == InputKind.USER_INPUT:
                val = nd.meta["val"]
                ir_nm = self.g.input(nd.name, tuple(int(d) for d in val.shape) or (1,), dtype=_vdt(val.dtype))
                self.env[nd.name] = ir_nm
                self.user_inputs.append((ir_nm, val.dtype))
            elif sp.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
                t = self.ep.state_dict[sp.target] if sp.kind != InputKind.CONSTANT_TENSOR else self.ep.constants[sp.target]
                arr, rdt = _to_np(t)
                self.static_np[nd.name] = arr
                if sp.kind == InputKind.BUFFER and sp.target in mutated:
                    ir_nm = self.g.state(nd.name, arr, dtype="fp32" if rdt != "u32" else "u32")
                    self.state_fqns[ir_nm] = sp.target
                elif rdt == "u32":
                    ir_nm = self.g.const(nd.name, arr, dtype="u32")
                elif sp.kind == InputKind.PARAMETER and arr.ndim == 2:
                    ir_nm = self.g.weight(nd.name, arr, fmt=self.linear_fmt, dtype="bf16")
                    self.weight_map[nd.name] = ir_nm
                else:
                    ir_nm = self.g.const(nd.name, arr, dtype="fp32" if rdt == "fp32" else "bf16")
                self.env[nd.name] = ir_nm

        for nd in self.ep.graph.nodes:
            if nd.op not in ("placeholder", "output"):
                if nd.op != "call_function":
                    raise NotImplementedError(f"Unsupported FX node {nd.op!r} ({nd.target!r})")
                self._lower_node(nd)

        by_fqn = {fqn: ir_nm for ir_nm, fqn in self.state_fqns.items()}
        nodes = {nd.name: nd for nd in self.ep.graph.nodes}
        # IR tensors have at least one dim, so keep the PyTorch shape to restore 0-d outputs.
        user_outs: list[tuple[str, tuple[int, ...]]] = []
        for o in sig.output_specs:
            if o.kind == OutputKind.BUFFER_MUTATION:
                self.g.update_state(by_fqn[o.target], self._get(o.arg.name))
            elif o.kind == OutputKind.USER_OUTPUT:
                ir_nm = self._get(o.arg.name)
                self.g.mark_output(ir_nm)
                shape = tuple(int(d) for d in nodes[o.arg.name].meta["val"].shape)
                user_outs.append((ir_nm, shape))
        return self.g, self.user_inputs, self.state_fqns, user_outs

    def _lower_node(self, nd: torch.fx.Node) -> None:
        op, args, kw, g = _op_name(nd.target), [self._resolve(a) for a in nd.args], {k: self._resolve(v) for k, v in nd.kwargs.items()}, self.g
        if op == "aten._assert_tensor_metadata":
            return
        if op == "getitem":
            self.env[nd.name] = args[0][args[1]] if isinstance(args[0], (tuple, list)) else args[0]
            return
        if op in ("aten.clone", "aten.contiguous", "aten.alias", "aten.detach"):
            self.env[nd.name] = args[0]
            return
        if op == "aten.copy_":
            self.env[nd.name] = args[1]
            return
        if op in ("aten.view", "aten.reshape", "aten._unsafe_view"):
            self.env[nd.name] = g.view(args[0], tuple(int(d) for d in args[1]))
            return
        if op == "aten.permute":
            self.env[nd.name] = g.permute(args[0], tuple(int(d) for d in args[1]))
            return
        if op == "aten.cat":
            self.env[nd.name] = g.cat(list(args[0]), axis=int(args[1]) if len(args) > 1 else 0)
            return
        if op == "aten.embedding":
            self.env[nd.name] = g.gather(args[0], args[1])
            return
        if op == "aten.linear":
            x, w, bias = args[0], args[1], (args[2] if len(args) > 2 else None)
            if isinstance(nd.args[1], torch.fx.Node) and nd.args[1].name in self.weight_map:
                self.env[nd.name] = g.linear(x, self.weight_map[nd.args[1].name], bias, fmt=self.linear_fmt)
            else:
                out = g.gemm(x, w, transpose_b=True, out_dtype=g.spec(x).dtype)
                self.env[nd.name] = g.alu("add", out, bias) if bias is not None else out
            return
        if op in ("aten.mm", "aten.matmul", "aten.bmm", "aten.addmm"):
            if kw.get("beta", 1) != 1 or kw.get("alpha", 1) != 1:
                raise NotImplementedError("addmm with beta or alpha other than 1 is not supported")
            bias, a, b, bn = (args[0], args[1], args[2], nd.args[2]) if op == "aten.addmm" else (None, args[0], args[1], nd.args[1])
            if isinstance(bn, torch.fx.Node) and bn.name in self.t_weight_map:
                self.env[nd.name] = g.linear(a, self.t_weight_map[bn.name], bias, fmt=self.linear_fmt)
            else:
                dt = "fp32" if (g.spec(a).dtype == "fp32" or g.spec(b).dtype == "fp32") else "bf16"
                out = g.gemm(a, b, transpose_b=False, out_dtype=dt)
                self.env[nd.name] = g.alu("add", out, bias, out_dtype=dt) if bias is not None else out
            return
        if op in ("aten.conv2d", "aten.convolution", "aten.conv1d"):
            x, wn = args[0], nd.args[1]
            if not (isinstance(wn, torch.fx.Node) and wn.name in self.static_np):
                raise NotImplementedError("Dynamic conv weights are not supported")
            if op == "aten.convolution" and len(args) > 6 and bool(args[6]):
                raise NotImplementedError("Transposed convolution (conv_transpose) is not supported")
            padding = args[4] if len(args) > 4 else 0
            if isinstance(padding, str):
                raise NotImplementedError(f"{op[5:]} padding={padding!r} is not supported")
            w_arr, bias = self.static_np[wn.name], (args[2] if len(args) > 2 else None)
            groups = int(args[8] if op == "aten.convolution" and len(args) > 8 else (args[6] if len(args) > 6 else 1))
            if op == "aten.conv1d" or w_arr.ndim == 3:
                s1 = lambda i, d: int(args[i][0]) if len(args) > i and isinstance(args[i], (list, tuple)) else (int(args[i]) if len(args) > i else d)
                sx = g.spec(x)
                y4 = g.conv2d(g.view(x, (sx.shape[0], sx.shape[1], 1, sx.shape[2])), w_arr[:, :, None, :], bias, stride=(1, s1(3, 1)), padding=(0, s1(4, 0)), dilation=(1, s1(5, 1)), groups=groups, fmt=self.linear_fmt)
                sy = g.spec(y4)
                self.env[nd.name] = g.view(y4, (sy.shape[0], sy.shape[1], sy.shape[3]))
            else:
                self.env[nd.name] = g.conv2d(x, w_arr, bias, stride=_pair(args[3]) if len(args) > 3 else (1, 1), padding=_pair(args[4]) if len(args) > 4 else (0, 0), dilation=_pair(args[5]) if len(args) > 5 else (1, 1), groups=groups, fmt=self.linear_fmt)
            return
        if op in ("aten.avg_pool2d", "aten.max_pool2d", "aten.max_pool2d_with_indices"):
            ksz = _pair(args[1])
            st = _pair(args[2]) if len(args) > 2 and args[2] else ksz
            pd = _pair(args[3]) if len(args) > 3 and args[3] else (0, 0)
            if op == "aten.avg_pool2d":
                if bool(args[4] if len(args) > 4 else kw.get("ceil_mode", False)):
                    raise NotImplementedError("avg_pool2d ceil_mode=True is not supported")
                if not bool(args[5] if len(args) > 5 else kw.get("count_include_pad", True)) and (pd[0] > 0 or pd[1] > 0):
                    raise NotImplementedError("avg_pool2d count_include_pad=False with padding > 0 is not supported")
                if (args[6] if len(args) > 6 else kw.get("divisor_override")) is not None:
                    raise NotImplementedError("avg_pool2d divisor_override is not supported")
            else:
                dil = _pair(args[4]) if len(args) > 4 and args[4] else _pair(kw.get("dilation", 1))
                if dil != (1, 1):
                    raise NotImplementedError(f"max_pool2d dilation={dil} != (1, 1) is not supported")
                if bool(args[5] if len(args) > 5 else kw.get("ceil_mode", False)):
                    raise NotImplementedError("max_pool2d ceil_mode=True is not supported")
            res = self._pool2d(args[0], ksz, st, pd, "avg" if "avg" in op else "max")
            if "with_indices" in op:
                indices = _Unsupported("max_pool2d_with_indices: indices output is not supported")
                res = (res, indices)
            self.env[nd.name] = res
            return
        if op == "aten.adaptive_avg_pool2d":
            if _pair(args[1]) != (1, 1):
                raise NotImplementedError("adaptive_avg_pool2d only supports (1, 1)")
            sx = g.spec(args[0])
            y = g.reduce("sum", g.reduce("sum", args[0], axis=3, keepdim=True, out_dtype="fp32"), axis=2, keepdim=True, out_dtype="fp32")
            self.env[nd.name] = g.alu("mul", y, g.scalar(1.0 / (sx.shape[2] * sx.shape[3]), "fp32"), out_dtype=sx.dtype)
            return
        if op in ("aten.rms_norm", "aten.layer_norm", "aten.native_layer_norm"):
            if len(args[1]) != 1:
                shape = list(args[1])
                raise NotImplementedError(
                    f"{op[5:]} with normalized_shape={shape} is not supported (last dim only)"
                )
        if op == "aten.rms_norm":
            eps = args[3] if len(args) > 3 else None
            if eps is None:
                # PyTorch uses the epsilon of the compute dtype, float32 or wider.
                in_dt = nd.args[0].meta["val"].dtype
                eps = torch.finfo(torch.promote_types(in_dt, torch.float32)).eps
            weight = args[2] if len(args) > 2 else None
            self.env[nd.name] = g.rmsnorm(args[0], weight, eps=float(eps))
            return
        if op in ("aten.layer_norm", "aten.native_layer_norm"):
            weight = args[2] if len(args) > 2 else None
            bias = args[3] if len(args) > 3 else None
            eps = float(args[4]) if len(args) > 4 and args[4] is not None else 1e-5
            y = g.layernorm(args[0], weight, bias, eps=eps)
            if op == "aten.native_layer_norm":
                y = _with_unused_stats(op, y)
            self.env[nd.name] = y
            return
        if op in ("aten.group_norm", "aten.native_group_norm"):
            x, w, b, groups, eps = (args[0], args[1], args[2], int(args[6]), float(args[7])) if op == "aten.native_group_norm" else (args[0], args[2] if len(args) > 2 else None, args[3] if len(args) > 3 else None, int(args[1]), float(args[4]) if len(args) > 4 and args[4] is not None else 1e-5)
            sx = g.spec(x)
            y, bsh = g.view(g.layernorm(g.view(x, (sx.shape[0], groups, -1)), eps=eps, out_dtype="fp32"), sx.shape), (1, sx.shape[1]) + (1,) * (sx.ndim - 2)
            if w is not None:
                y = g.alu("mul", y, g.view(w, bsh), out_dtype="fp32")
            if b is not None:
                y = g.alu("add", y, g.view(b, bsh), out_dtype="fp32")
            y = y if sx.dtype == "fp32" else g.alu("cast", y, out_dtype=sx.dtype)
            if op == "aten.native_group_norm":
                y = _with_unused_stats(op, y)
            self.env[nd.name] = y
            return
        if op in ("aten.batch_norm", "aten._native_batch_norm_legit_no_training"):
            x, w, b, rm, rv = args[0], args[1], args[2], args[3], args[4]
            eps, sx = float(args[6] if "legit" in op else args[7]), g.spec(x)
            bsh = (1, sx.shape[1]) + (1,) * (sx.ndim - 2)
            y = g.alu("mul", g.alu("sub", x, g.view(rm, bsh), out_dtype="fp32"), g.sfu("rsqrt", g.alu("add", g.view(rv, bsh), g.scalar(eps, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")
            if w is not None:
                y = g.alu("mul", y, g.view(w, bsh), out_dtype="fp32")
            if b is not None:
                y = g.alu("add", y, g.view(b, bsh), out_dtype="fp32")
            y = y if sx.dtype == "fp32" else g.alu("cast", y, out_dtype=sx.dtype)
            if "legit" in op:
                y = _with_unused_stats(op, y)
            self.env[nd.name] = y
            return
        if op in ("aten._softmax", "aten.softmax"):
            out_dt = g.spec(args[0]).dtype
            if op == "aten.softmax" and len(args) > 2 and args[2] is not None:
                out_dt = _requested_vdt(args[2], "softmax")
            self.env[nd.name] = g.softmax(args[0], axis=int(args[1]), out_dtype=out_dt)
            return
        if op == "aten.scaled_dot_product_attention":
            dropout_p = float(args[4] if len(args) > 4 else kw.get("dropout_p", 0.0))
            if dropout_p > 0.0:
                raise NotImplementedError(f"scaled_dot_product_attention dropout_p={dropout_p} is not supported")
            mask = args[3] if len(args) > 3 else kw.get("attn_mask")
            mnode = nd.args[3] if len(nd.args) > 3 else nd.kwargs.get("attn_mask")
            if mask is not None and isinstance(mnode, torch.fx.Node):
                mval = mnode.meta.get("val")
                if mval is not None and mval.dtype == torch.bool:
                    if mnode.name in self.static_np:
                        mask = g.const(g._fresh("bmask"), np.where(self.static_np[mnode.name] != 0, 0.0, -1e9).astype(np.float32), "fp32")
                    else:
                        raise NotImplementedError("Dynamic boolean attn_mask in scaled_dot_product_attention is not supported")
            scale = args[6] if len(args) > 6 else kw.get("scale")
            is_causal = bool(args[5] if len(args) > 5 else kw.get("is_causal", False))
            self.env[nd.name] = g.sdpa(args[0], args[1], args[2], scale=scale, attn_mask=mask, is_causal=is_causal)
            return
        if op == "aten.gelu":
            approximate = kw.get("approximate", "none")
            if approximate == "none":
                self.env[nd.name] = self._gelu_erf(args[0])
            elif approximate == "tanh":
                self.env[nd.name] = g.gelu(args[0])
            else:
                raise NotImplementedError(f"gelu approximate={approximate!r} is not supported")
            return
        if op in ("aten.silu", "aten.sigmoid", "aten.tanh", "aten.exp"):
            self.env[nd.name] = getattr(g, op.split(".")[1])(args[0])
            return
        if op in ("aten.exp2", "aten.rsqrt", "aten.reciprocal"):
            self.env[nd.name] = g.sfu("recip" if op == "aten.reciprocal" else op.split(".")[1], args[0])
            return
        if op in ("aten.neg", "aten.abs"):
            self.env[nd.name] = g.alu(op.split(".")[1], args[0])
            return
        if op in ("aten.relu", "aten.clamp", "aten.hardtanh", "aten.relu6"):
            x, dt = args[0], g.spec(args[0]).dtype
            lo, hi = {
                "aten.relu": (0.0, None),
                "aten.relu6": (0.0, 6.0),
                "aten.hardtanh": (kw.get("min_val", -1.0), kw.get("max_val", 1.0)),
                "aten.clamp": (kw.get("min"), kw.get("max")),
            }[op]
            lo = args[1] if len(args) > 1 else lo
            hi = args[2] if len(args) > 2 else hi
            cur = g.alu("max", x, self._as_ir(lo, dt)) if lo is not None else x
            self.env[nd.name] = g.alu("min", cur, self._as_ir(hi, dt)) if hi is not None else cur
            return
        if op in _BIN_OPS:
            a, b, alpha = args[0], args[1], kw.get("alpha", 1)
            dt = g.spec(a).dtype if isinstance(a, str) else g.spec(b).dtype
            ia, ib = self._as_ir(a, dt), self._as_ir(b, dt)
            if alpha != 1 and op in ("aten.add", "aten.sub"):
                ib = g.alu("mul", ib, g.scalar(float(alpha), "fp32"))
            self.env[nd.name] = g.alu(_BIN_OPS[op], ia, ib)
            return
        if op == "aten.div":
            if kw.get("rounding_mode") is not None:
                mode = kw["rounding_mode"]
                raise NotImplementedError(f"div rounding_mode={mode!r} is not supported")
            a, b = args[0], args[1]
            if isinstance(b, (int, float)) and float(b) == 0.0:
                raise NotImplementedError("div by a literal 0 is not supported")
            dt = g.spec(a).dtype if isinstance(a, str) else g.spec(b).dtype
            rhs = g.scalar(1.0 / float(b), "fp32") if isinstance(b, (int, float)) else g.sfu("recip", self._as_ir(b, "fp32"), out_dtype="fp32")
            self.env[nd.name] = g.alu("mul", self._as_ir(a, dt), rhs, out_dtype=dt)
            return
        if op in ("aten.pow", "aten.sqrt"):
            x, p, dt = args[0], (0.5 if op == "aten.sqrt" else float(args[1])), g.spec(args[0]).dtype
            if p == 2.0:
                self.env[nd.name] = g.alu("mul", x, x, out_dtype=dt)
            elif p == 3.0:
                self.env[nd.name] = g.alu("mul", g.alu("mul", x, x, out_dtype="fp32"), x, out_dtype=dt)
            elif p == 0.5:
                self.env[nd.name] = g.alu("mul", x, g.sfu("rsqrt", g.alu("max", x, g.scalar(1e-30, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype=dt)
            elif p in (-0.5, -1.0):
                self.env[nd.name] = g.sfu("rsqrt" if p == -0.5 else "recip", x, out_dtype=dt)
            else:
                raise NotImplementedError(f"Unsupported pow exponent {p}")
            return
        if op in ("aten.sum", "aten.mean", "aten.amax"):
            x, sx = args[0], g.spec(args[0])
            raw_d = args[1] if len(args) > 1 else None
            dims = list(range(sx.ndim)) if raw_d in (None, [], ()) else ([int(raw_d)] if isinstance(raw_d, int) else [int(d) for d in raw_d])
            kd = bool(args[2] if len(args) > 2 else kw.get("keepdim", False))
            out_dt = sx.dtype
            if kw.get("dtype") is not None:
                if kw["dtype"] in _INT_DTYPES:
                    raise NotImplementedError(f"{op[5:]} dtype={kw['dtype']} is not supported")
                out_dt = _requested_vdt(kw["dtype"], op[5:])
            cur, cnt = x, 1
            for ax in sorted({d if d >= 0 else sx.ndim + d for d in dims}, reverse=True):
                cnt *= g.spec(cur).shape[ax]
                cur = g.reduce("max" if op == "aten.amax" else "sum", cur, axis=ax, keepdim=kd, out_dtype="fp32")
            if op == "aten.mean":
                cur = g.alu("mul", cur, g.scalar(1.0 / cnt, "fp32"), out_dtype=out_dt)
            elif out_dt != "fp32":
                cur = g.alu("cast", cur, out_dtype=out_dt)
            self.env[nd.name] = cur
            return
        if op == "aten.index_select":
            x, dim, idx, sx = args[0], int(args[1]), args[2], g.spec(args[0])
            ax = dim if dim >= 0 else sx.ndim + dim
            if ax == 0 and sx.ndim == 2:
                self.env[nd.name] = g.gather(x, idx)
            else:
                perm = (ax, *[i for i in range(sx.ndim) if i != ax])
                xp = g.permute(x, perm)
                sxp = g.spec(xp)
                y = g.view(g.gather(g.view(xp, (sxp.shape[0], -1)), idx), (g.spec(idx).numel, *sxp.shape[1:]))
                self.env[nd.name] = g.permute(y, tuple(perm.index(i) for i in range(sx.ndim)))
            return
        if op == "aten.unsqueeze":
            sh = list(g.spec(args[0]).shape)
            d = int(args[1])
            sh.insert(d if d >= 0 else len(sh) + 1 + d, 1)
            self.env[nd.name] = g.view(args[0], tuple(sh))
            return
        if op == "aten.squeeze":
            sh = list(g.spec(args[0]).shape)
            if len(args) > 1 and args[1] is not None:
                drop = {d if d >= 0 else len(sh) + d for d in ([args[1]] if isinstance(args[1], int) else args[1])}
                new_sh = tuple(s for i, s in enumerate(sh) if not (i in drop and s == 1))
            else:
                new_sh = tuple(s for s in sh if s != 1)
            self.env[nd.name] = g.view(args[0], new_sh or (1,))
            return
        if op == "aten.flatten":
            sh = g.spec(args[0]).shape
            s0 = int(args[1]) if len(args) > 1 else 0
            s1 = int(args[2]) if len(args) > 2 else len(sh) - 1
            s0, s1 = (s0 if s0 >= 0 else len(sh) + s0), (s1 if s1 >= 0 else len(sh) + s1)
            self.env[nd.name] = g.view(args[0], (*sh[:s0], int(math.prod(sh[s0 : s1 + 1])), *sh[s1 + 1 :]))
            return
        if op == "aten.t":
            self.env[nd.name] = g.permute(args[0], (1, 0))
            if isinstance(nd.args[0], torch.fx.Node) and nd.args[0].name in self.weight_map:
                self.t_weight_map[nd.name] = self.weight_map[nd.args[0].name]
            return
        if op == "aten.transpose":
            ndim = g.spec(args[0]).ndim
            p, d0, d1 = list(range(ndim)), int(args[1]) % ndim, int(args[2]) % ndim
            p[d0], p[d1] = p[d1], p[d0]
            self.env[nd.name] = g.permute(args[0], tuple(p))
            return
        if op == "aten.slice":
            dim = int(args[1]) if len(args) > 1 else 0
            self.env[nd.name] = g.slice(args[0], dim, 0 if len(args) <= 2 or args[2] is None else int(args[2]), g.spec(args[0]).shape[dim] if len(args) <= 3 or args[3] is None else int(args[3]), step=int(args[4]) if len(args) > 4 else 1)
            return
        if op == "aten.select":
            sx = g.spec(args[0])
            ax = int(args[1]) % sx.ndim
            i0 = int(args[2]) % sx.shape[ax]
            self.env[nd.name] = g.view(g.slice(args[0], ax, i0, i0 + 1), (*sx.shape[:ax], *sx.shape[ax + 1 :]) or (1,))
            return
        if op in ("aten.split", "aten.split_with_sizes", "aten.chunk", "aten.unbind"):
            sx = g.spec(args[0])
            if op == "aten.unbind":
                ax = (int(args[1]) if len(args) > 1 else 0) % sx.ndim
                nsh = (*sx.shape[:ax], *sx.shape[ax + 1 :]) or (1,)
                self.env[nd.name] = [g.view(g.slice(args[0], ax, i, i + 1), nsh) for i in range(sx.shape[ax])]
                return
            ax = (int(args[2]) if len(args) > 2 else 0) % sx.ndim
            d = sx.shape[ax]
            if op == "aten.chunk":
                sz = (d + int(args[1]) - 1) // int(args[1])
                sizes = [min(sz, d - o) for o in range(0, d, sz)]
            elif isinstance(args[1], (list, tuple)):
                sizes = [int(s) for s in args[1]]
            else:
                sz = int(args[1])
                sizes = [min(sz, d - o) for o in range(0, d, sz)]
            out_l, off = [], 0
            for sz in sizes:
                out_l.append(g.slice(args[0], ax, off, off + sz))
                off += sz
            self.env[nd.name] = out_l
            return
        if op == "aten.stack":
            ts, sh = list(args[0]), list(g.spec(args[0][0]).shape)
            d = int(args[1]) if len(args) > 1 else 0
            ax = d if d >= 0 else len(sh) + 1 + d
            ush = tuple(sh[:ax] + [1] + sh[ax:])
            self.env[nd.name] = g.cat([g.view(t, ush) for t in ts], axis=ax)
            return
        if op in ("aten.expand", "aten.broadcast_to"):
            sx, tgt = g.spec(args[0]), [int(d) for d in args[1]]
            pad = (1,) * (len(tgt) - sx.ndim) + sx.shape
            self.env[nd.name] = self._expand_to(args[0], tuple(ds if dt == -1 else dt for ds, dt in zip(pad, tgt)))
            return
        if op == "aten.repeat_interleave":
            x, rep = args[0], args[1]
            if not isinstance(rep, int):
                what = "repeat_interleave with a tensor of repeats"
                raise NotImplementedError(f"{what} is not supported")
            dim = args[2] if len(args) > 2 else None
            if dim is None:
                x = g.view(x, (-1,))  # dim=None repeats the flattened tensor
                dim = 0
            sx = g.spec(x)
            ax = int(dim) % sx.ndim
            v = g.view(x, (*sx.shape[: ax + 1], 1, *sx.shape[ax + 1 :]))
            self.env[nd.name] = g.view(g.cat([v] * rep, axis=ax + 1), (*sx.shape[:ax], sx.shape[ax] * rep, *sx.shape[ax + 1 :]))
            return
        if op == "aten.constant_pad_nd":
            cur, pad, val = args[0], [int(p) for p in args[1]], float(args[2]) if len(args) > 2 and args[2] is not None else 0.0
            for i in range(0, len(pad), 2):
                plo, phi = pad[i], pad[i + 1]
                if plo or phi:
                    sc = g.spec(cur)
                    ax = sc.ndim - 1 - (i // 2)
                    parts = ([g.const(g._fresh("cpad"), np.full((*sc.shape[:ax], plo, *sc.shape[ax + 1 :]), val, dtype=np.float32), sc.dtype)] if plo else []) + [cur] + ([g.const(g._fresh("cpad"), np.full((*sc.shape[:ax], phi, *sc.shape[ax + 1 :]), val, dtype=np.float32), sc.dtype)] if phi else [])
                    cur = g.cat(parts, axis=ax)
            self.env[nd.name] = cur
            return
        if op in ("aten.to", "aten._to_copy", "aten.type_as"):
            src_dt = g.spec(args[0]).dtype
            tgt_vdt: str | None = None
            if len(args) > 1 and isinstance(args[1], str):
                tgt_vdt = g.spec(args[1]).dtype
            else:
                dtypes = [a for a in args[1:] if isinstance(a, torch.dtype)]
                tgt_dt = kw.get("dtype") or (dtypes[0] if dtypes else None)
                if tgt_dt in _NO_VELTA_DTYPE:
                    raise NotImplementedError(f"{op[5:]} to dtype={tgt_dt} is not supported")
                if tgt_dt is not None:
                    tgt_vdt = _vdt(tgt_dt, "fp32")
            if tgt_vdt is not None and tgt_vdt != src_dt:
                if (src_dt == "u32") != (tgt_vdt == "u32"):
                    raise NotImplementedError(f"Unsupported cast between {src_dt} and {tgt_vdt}")
                self.env[nd.name] = g.alu("cast", args[0], out_dtype=tgt_vdt)
            else:
                self.env[nd.name] = args[0]
            return
        raise NotImplementedError(f"Unsupported ATen op in Velta torch frontend: {nd.target!r}")


class VeltaModule:
    """Compiled PyTorch module that runs on a VeltaBackend."""

    def __init__(
        self, module: nn.Module, ir_graph: IRGraph, compiled: CompiledGraph,
        backend: VeltaBackend, user_inputs: list[tuple[str, torch.dtype]],
        user_outputs: list[tuple[str, tuple[int, ...]]], out_spec: Any,
        state_fqns: dict[str, str],
    ) -> None:
        self.module, self.ir_graph, self.compiled, self.backend = module, ir_graph, compiled, backend
        self._user_inputs, self._user_outputs, self._out_spec, self._state_fqns = user_inputs, user_outputs, out_spec, state_fqns
        self.last_result: ExecResult | None = None

    @property
    def bank_proof(self) -> BankProof:
        return self.compiled.bank_proof

    def sync_states_to_module(self) -> None:
        if not self._state_fqns:
            return
        states, named = self.compiled.read_states(self.backend), dict(self.module.named_buffers())
        with torch.no_grad():
            for ir_nm, fqn in self._state_fqns.items():
                buf = named[fqn]
                buf.copy_(torch.from_numpy(states[ir_nm]).to(dtype=buf.dtype, device=buf.device))

    def __call__(self, *args: torch.Tensor) -> Any:
        if len(args) != len(self._user_inputs):
            raise ValueError(f"Expected {len(self._user_inputs)} inputs, got {len(args)}")
        feed: dict[str, np.ndarray] = {}
        for (nm, _), t in zip(self._user_inputs, args):
            arr = _to_np(t)[0]
            feed[nm] = arr.reshape(1) if arr.ndim == 0 else arr
        outs, res = self.compiled.execute(self.backend, feed)
        self.last_result = res
        flat = [torch.from_numpy(outs[nm]).reshape(shape) for nm, shape in self._user_outputs]
        return pytree.tree_unflatten(flat, self._out_spec)


def compile(
    model: nn.Module, example_inputs: torch.Tensor | Sequence[torch.Tensor], *, cfg: TileConfig = RTL_EXACT_CFG,
    linear_fmt: str = "mx8", fmt_overrides: dict[str, str] | None = None, backend: VeltaBackend | None = None, dram_mb: int = 64, dram_base: int = 0,
) -> VeltaModule:
    """Export a PyTorch nn.Module with torch.export and compile it into a VeltaModule."""
    ex = (example_inputs,) if isinstance(example_inputs, torch.Tensor) else tuple(example_inputs)
    # Velta compiles inference only, so export without autograd.
    with warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*LeafSpec.*")
        ep = torch.export.export(model, tuple(x.detach() for x in ex), strict=False)
        ep = ep.run_decompositions(decomp_table={})
    ir_g, user_in, state_fqns, user_out = _TorchLowerer(ep, linear_fmt).convert()
    cg = compile_graph(ir_g, cfg=cfg, fmt_overrides=fmt_overrides, dram_base=dram_base)
    be = backend if backend is not None else SimBackend(dram_mb=dram_mb, cfg=cfg)
    cg.load_into(be)
    return VeltaModule(model, ir_g, cg, be, user_in, user_out, ep.call_spec.out_spec, state_fqns)


def torch_backend(
    *, cfg: TileConfig = RTL_EXACT_CFG, linear_fmt: str = "mx8", fmt_overrides: dict[str, str] | None = None, backend: VeltaBackend | None = None, dram_mb: int = 64
) -> Callable[[torch.fx.GraphModule, list[torch.Tensor]], Callable[..., Any]]:
    """Return a torch.compile(model, backend=...) compiler sharing one backend with non-overlapping DRAM."""
    shared_be, cursor = (backend if backend is not None else SimBackend(dram_mb=dram_mb, cfg=cfg)), [0]

    def _compile_subgraph(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
        vm = compile(gm, tuple(example_inputs), cfg=cfg, linear_fmt=linear_fmt, fmt_overrides=fmt_overrides, backend=shared_be, dram_base=cursor[0])
        cursor[0] = align(vm.compiled.dram_used)
        return vm

    return _compile_subgraph
