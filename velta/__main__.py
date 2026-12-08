"""Velta v0.2 command-line interface (pure-NumPy core; optional PyTorch targets)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import numpy as np

from velta import __version__
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.isa import ISA_VERSION
from velta.runtime import SimBackend
from velta.sim import RTL_EXACT_CFG
from velta.weights import SafetensorsStore, resolve_model_path


def _has_torch() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ModuleNotFoundError:
        return False


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / d) if d > 0 else 1.0


def _verify_mlp() -> int:
    rng, g = np.random.default_rng(0), IRGraph("verify_mlp")
    x = g.input("x", (2, 128), "bf16")
    wg, wu, wd = (g.weight(n, rng.standard_normal(sh).astype(np.float32) * 0.1, "mx8") for n, sh in (("wg", (256, 128)), ("wu", (256, 128)), ("wd", (128, 256))))
    y = g.swiglu(x, wg, wu, wd, fmt="mx8")
    g.mark_output(y)
    cg, xin = compile_graph(g, cfg=RTL_EXACT_CFG), rng.standard_normal((2, 128)).astype(np.float32)
    outs, res = cg.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": xin})
    g0 = xin @ g.weights["wg"].T
    c = _cos(outs[y], ((g0 / (1.0 + np.exp(-g0))) * (xin @ g.weights["wu"].T)) @ g.weights["wd"].T)
    print(f"verify mlp [sim]: cos={c:.6f} bank_proof={cg.bank_proof.verified} conflicts={res.bank_conflicts} cycles={res.cycles}")
    return 0 if (c > 0.999 and cg.bank_proof.verified and res.bank_conflicts == 0) else 1


def _verify_smollm() -> int:
    path = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if path is None:
        print("HuggingFaceTB/SmolLM-135M not cached locally", file=sys.stderr)
        return 1
    st, p = SafetensorsStore.open(path), "model.layers.0."
    wn, wg, wu, wd = (st.load(p + k) for k in ("post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"))
    xin, g = np.random.default_rng(1).standard_normal((1, wn.shape[0])).astype(np.float32), IRGraph("smollm_mlp")
    y = g.swiglu(g.rmsnorm(g.input("x", xin.shape, "bf16"), g.const("norm", wn, "fp32"), eps=1e-5, out_dtype="bf16"), g.weight("wg", wg, "mx8"), g.weight("wu", wu, "mx8"), g.weight("wd", wd, "mx8"), fmt="mx8")
    g.mark_output(y)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    outs, res = cg.execute(SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG), {"x": xin})
    xn = xin / np.sqrt(np.mean(xin * xin, axis=-1, keepdims=True) + 1e-5) * wn
    g0 = xn @ wg.T
    c = _cos(outs[y], ((g0 / (1.0 + np.exp(-g0))) * (xn @ wu.T)) @ wd.T)
    print(f"verify smollm [sim]: cos={c:.6f} bank_proof={cg.bank_proof.verified} conflicts={res.bank_conflicts} cycles={res.cycles} overlap={res.overlap_cycles}")
    return 0 if (c > 0.995 and cg.bank_proof.verified and res.bank_conflicts == 0) else 1


def _verify_torch(target: str) -> int:
    if not _has_torch():
        print(f"Target {target!r} requires optional PyTorch (`pip install velta[torch]`)", file=sys.stderr)
        return 2
    import torch, torch.nn as nn, torch.nn.functional as F
    from velta.torch_frontend import compile as vcompile

    torch.manual_seed(0)
    if target == "cnn":
        m, x = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.GroupNorm(4, 8), nn.ReLU(), nn.Conv2d(8, 16, 1)).eval(), torch.randn(1, 8, 8, 8)
    elif target == "transformer":
        class Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n1, self.n2, self.qkv, self.o = nn.RMSNorm(64), nn.RMSNorm(64), nn.Linear(64, 192, bias=False), nn.Linear(64, 64, bias=False)
                self.wg, self.wu, self.wd = nn.Linear(64, 128, bias=False), nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False)
            def forward(self, t: torch.Tensor) -> torch.Tensor:
                q, k, v = self.qkv(self.n1(t)).view(1, 4, 3, 2, 32).permute(2, 0, 3, 1, 4).unbind(0)
                t = t + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, 4, 64))
                h = self.n2(t)
                return t + self.wd(F.silu(self.wg(h)) * self.wu(h))
        m, x = Block().eval(), torch.randn(1, 4, 64)
    else:
        class DeltaStep(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv, self.gate = nn.Linear(32, 96, bias=False), nn.Linear(32, 2, bias=False)
                self.register_buffer("state", torch.zeros(1, 2, 16, 16))
            def forward(self, t: torch.Tensor) -> torch.Tensor:
                q, k, v = self.qkv(t).view(1, 3, 2, 16).unbind(1)
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-5)
                s_new = torch.sigmoid(self.gate(t)).view(1, 2, 1, 1) * self.state + k.unsqueeze(-1) * (v - (self.state @ k.unsqueeze(-1)).squeeze(-1)).unsqueeze(-2)
                self.state.copy_(s_new)
                return (s_new @ q.unsqueeze(-1)).squeeze(-1)
        m, x = DeltaStep().eval(), torch.randn(1, 32)
    vm = vcompile(m, x, linear_fmt="mx8")
    with torch.no_grad():
        c = _cos(vm(x).numpy(), m(x).numpy())
    res = vm.last_result
    assert res is not None
    print(f"verify {target} [sim]: cos={c:.6f} bank_proof={vm.bank_proof.verified} conflicts={res.bank_conflicts} cycles={res.cycles}")
    return 0 if (c > 0.99 and vm.bank_proof.verified and res.bank_conflicts == 0) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="velta", description="Velta v0.2 deterministic AI accelerator CLI")
    ap.add_argument("--version", action="store_true", help="Print Velta and ISA version")
    vp = ap.add_subparsers(dest="cmd").add_parser("verify", help="Compile and verify a target workload on TileSim")
    vp.add_argument("--target", choices=("mlp", "cnn", "transformer", "deltanet", "smollm"), default="mlp")
    ns = ap.parse_args(argv)
    if ns.version:
        print(f"velta {__version__} (ISA {ISA_VERSION})")
        return 0
    if ns.cmd == "verify":
        return _verify_mlp() if ns.target == "mlp" else (_verify_smollm() if ns.target == "smollm" else _verify_torch(ns.target))
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
