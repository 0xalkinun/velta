"""Velta command-line interface (pure-NumPy core; optional PyTorch targets)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import numpy as np

from velta import __version__
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.isa import ISA_VERSION
from velta.runner import load_model
from velta.runtime import FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG, TileConfig
from velta.weights import SafetensorsStore, resolve_model_path


# Timing configs selectable with `velta run --cfg`. Only RTL_EXACT_CFG is calibrated to RTL.
RUN_CFGS: dict[str, tuple[str, TileConfig]] = {
    "rtl": ("RTL_EXACT_CFG", RTL_EXACT_CFG),
    "kintex7": ("KINTEX7_480T_CFG (idealized)", KINTEX7_480T_CFG),
    "edge": ("EDGE_LPDDR5X_CFG (hypothetical, idealized)", EDGE_LPDDR5X_CFG),
}


def _cfg_label(cfg: TileConfig) -> str:
    name = next((n for n, c in RUN_CFGS.values() if c is cfg), cfg.name)
    return f"{name} {cfg.clock_ghz * 1000:g} MHz {cfg.dram_bw_gbs:g} GB/s"


def _has_mod(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _has_torch() -> bool:
    return _has_mod("torch")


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
    try:
        path = resolve_model_path("HuggingFaceTB/SmolLM-135M")
    except FileNotFoundError as exc:
        print(f"velta: {exc}", file=sys.stderr)
        return 2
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
        hint = "pip install -e '.[torch]'"
        print(f"Target {target!r} requires optional PyTorch (`{hint}`)", file=sys.stderr)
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


def _load_tokenizer(model_dir: object) -> tuple[object, object] | str:
    """Return (encode, decode), or a short reason why no tokenizer could be loaded."""
    tok_file = f"{model_dir}/tokenizer.json"
    has_file = os.path.isfile(tok_file)
    if has_file and _has_mod("tokenizers"):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_file)
        return (lambda s: list(tok.encode(s).ids)), tok.decode
    # transformers builds a dummy tokenizer for a dir without tokenizer files, so check.
    has_config = os.path.isfile(f"{model_dir}/tokenizer_config.json")
    if (has_file or has_config) and _has_mod("transformers"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        return (lambda s: list(tok.encode(s, add_special_tokens=False))), tok.decode
    if not has_file:
        return f"there is no tokenizer.json in {model_dir}"
    return "tokenizers is not installed (pip install tokenizers)"


def _run_model(ns: argparse.Namespace) -> int:
    try:
        model_dir = resolve_model_path(ns.model)
    except FileNotFoundError as exc:
        print(f"velta: {exc}", file=sys.stderr)
        return 2
    tokenizer = None
    if ns.token_ids is None:
        tokenizer = _load_tokenizer(model_dir)
        if isinstance(tokenizer, str):
            what = "--prompt" if ns.prompt is not None else "the default prompt"
            reason = f"cannot tokenize {what}: {tokenizer}"
            print(f"velta: {reason}. Or pass --token-ids.", file=sys.stderr)
            return 2
    be: VeltaBackend | None = None
    if ns.backend == "verilator":
        be = VerilatorAXIBackend(axi_bin=ns.verilator_bin, dram_mb=ns.dram_mb or 256, cfg=RTL_EXACT_CFG)
    elif ns.backend == "fpga":
        dram_size = (ns.dram_mb or 256) * 1024 * 1024
        be = FPGAMmioBackend(ns.ctrl_path, ns.dram_path, dram_size=dram_size, cfg=RTL_EXACT_CFG)
    try:
        cfg = RUN_CFGS[ns.cfg or "rtl"][1]
        try:
            model = load_model(
                ns.model, fmt=ns.fmt, backend=be, cfg=cfg, max_ctx=ns.max_ctx,
                n_layers=ns.layers, dram_mb=ns.dram_mb,
            )
        except FileNotFoundError as exc:
            print(f"velta: {exc}", file=sys.stderr)
            return 2
        if ns.token_ids is not None:
            pids = [int(t) for t in ns.token_ids.split(",") if t.strip()]
            gen_ids, results = model.generate(pids, max_new_tokens=ns.max_tokens)
            print(f"tokens: {pids} -> {gen_ids}")
        else:
            prompt = ns.prompt if ns.prompt is not None else "The capital of France is"
            enc, dec = tokenizer
            gen_ids, results = model.generate(enc(prompt), max_new_tokens=ns.max_tokens)
            print(f"{prompt}{dec(gen_ids)}")
        tot_cyc = sum(r.cycles for r in results)
        cyc_tok = tot_cyc / max(1, len(results))
        tok_s = (model.cfg.clock_ghz * 1e9) / cyc_tok if cyc_tok > 0 else 0.0
        bw = (sum(r.eff_dram_bw_gbs * r.cycles for r in results) / tot_cyc) if tot_cyc > 0 else 0.0
        bc = sum(r.bank_conflicts for r in results)
        if ns.backend == "fpga":
            kind = f"at {model.cfg.clock_ghz * 1000:g} MHz, from cycle counters"
        else:
            kind = "simulated"
        print(f"cfg: {_cfg_label(model.cfg)}")
        print(
            f"run {ns.model} {model.backend.tag} ({model.fmt}, {model.num_layers}L): "
            f"{tok_s:.2f} tok/s {kind} | {cyc_tok:,.0f} cyc/tok | {bw:.2f} GB/s | "
            f"bank_proof={model.bank_proof_verified} | bank_conflicts={bc}"
        )
        return 0 if (model.bank_proof_verified and bc == 0) else 1
    finally:
        if be is not None and hasattr(be, "close"):
            be.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="velta", description="Velta compiler and simulator CLI")
    ap.add_argument("--version", action="store_true", help="Print Velta and ISA version")
    sub = ap.add_subparsers(dest="cmd")
    vp = sub.add_parser("verify", help="Compile and verify a target workload on TileSim")
    vp.add_argument(
        "--target", choices=("mlp", "cnn", "transformer", "deltanet", "smollm"), default="mlp",
        help="workload to verify (default: mlp)",
    )
    rp = sub.add_parser("run", help="Run autoregressive inference on a cached HuggingFace model")
    rp.add_argument("model", help="HF repo id in the local cache, or a local model directory")
    rp.add_argument("--prompt", default=None, help="text prompt (needs tokenizers)")
    rp.add_argument("--token-ids", default=None, help="comma-separated prompt token ids")
    rp.add_argument(
        "--max-tokens", type=int, default=8, help="number of tokens to generate (default: 8)"
    )
    rp.add_argument(
        "--fmt", choices=("mx4", "mx8", "bf16"), default="mx8",
        help="linear weight format (default: mx8)",
    )
    rp.add_argument(
        "--backend", choices=("sim", "verilator", "fpga"), default="sim",
        help="where to run (default: sim)",
    )
    rp.add_argument(
        "--max-ctx", type=int, default=128, help="maximum sequence length in tokens (default: 128)"
    )
    rp.add_argument(
        "--cfg", choices=tuple(RUN_CFGS), default=None,
        help="timing config for --backend sim (default: rtl = RTL_EXACT_CFG)",
    )
    rp.add_argument("--layers", type=int, default=None, help="run only the first N layers")
    rp.add_argument("--verilator-bin", default=None, help="Verilator AXI model binary")
    rp.add_argument("--dram-mb", type=int, default=None, help="device DRAM size in MB")
    rp.add_argument("--ctrl-path", default=None, help="FPGA register device (needed for fpga)")
    rp.add_argument("--dram-path", default=None, help="FPGA DRAM device (needed for fpga)")
    ns = ap.parse_args(argv)
    if ns.version:
        print(f"velta {__version__} (ISA {ISA_VERSION})")
        return 0
    if ns.cmd == "verify":
        return _verify_mlp() if ns.target == "mlp" else (_verify_smollm() if ns.target == "smollm" else _verify_torch(ns.target))
    if ns.cmd == "run":
        if ns.cfg is not None and ns.backend != "sim":
            rp.error("--cfg applies only to --backend sim")
        if ns.backend == "fpga" and (ns.ctrl_path is None or ns.dram_path is None):
            rp.error("--backend fpga needs --ctrl-path and --dram-path")
        return _run_model(ns)
    ap.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
