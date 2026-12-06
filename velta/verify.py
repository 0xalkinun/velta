"""1-command end-to-end verification against PyTorch FP32, [sim], sanitizer, and optional Verilator RTL.

Pure Python + NumPy at import time (never imports torch until a target is resolved/verified).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import importlib
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from velta.compiler import CompiledGraph, _encode_typed
from velta.ir import SafetensorsStore
from velta.native import NativeBackend
from velta.profiler import profile_compiled
from velta.runtime import VerilatorAXIBackend
from velta.sanitizer import sanitize_program
from velta.sim import RTL_EXACT_CFG, TileConfig

BUILTIN_TARGETS: tuple[str, ...] = ("smollm", "qwen3.5", "whisper", "dit", "cnn")


@dataclass(frozen=True)
class VerifyReport:
    """Unified correctness, sanitizer, roofline, and optional RTL ULP verification report."""

    target: str
    passed: bool
    fmt: str
    cfg_name: str
    tags: tuple[str, ...]
    cosine: float
    max_abs_err: float
    max_ulp: int | None
    bank_conflicts_static: int
    bank_conflicts_runtime: int
    sanitizer_passed: bool
    cycles: int
    dram_bw_gbs: float
    dram_bw_pct: float
    details: dict[str, Any] = field(default_factory=dict)

    def format_table(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        tag_str = " ".join(self.tags)
        ulp_str = f"{self.max_ulp} ULP" if self.max_ulp is not None else "n/a"
        lines = [
            f"Velta Verify [{status}] {tag_str} | target={self.target} fmt={self.fmt.upper()} cfg={self.cfg_name}",
            f"  Accuracy:  cosine={self.cosine:.6f}  max_abs_err={self.max_abs_err:.5f}  rtl_diff={ulp_str}",
            (
                f"  Safety:    sanitizer={'PASS' if self.sanitizer_passed else 'FAIL'}  "
                f"bank_conflicts(static={self.bank_conflicts_static}, runtime={self.bank_conflicts_runtime})"
            ),
            (
                f"  Roofline:  cycles={self.cycles:,}  "
                f"DRAM_BW={self.dram_bw_gbs:.2f} GB/s ({self.dram_bw_pct:.1f}% roofline)"
            ),
        ]
        vinfo = self.details.get("verilator")
        if isinstance(vinfo, dict):
            lines.append(
                f"  RTL:       {vinfo['tag']} cycles={vinfo['cycles']:,} insts={vinfo['insts']:,} "
                f"dma_cyc={vinfo['dma_cycles']:,} overlap={vinfo['overlap_cycles']:,} "
                f"icache_misses={vinfo['icache_misses']} bank_conflicts={vinfo['bank_conflicts']}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


def _hf_snapshot(repo_id: str) -> Path | None:
    slug = "models--" + repo_id.replace("/", "--")
    snaps = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if not snaps.is_dir():
        return None
    dirs = sorted(p for p in snaps.iterdir() if p.is_dir())
    return dirs[-1] if dirs else None


def resolve_target(target: str) -> tuple[Any, Any, list[tuple[Any, ...]], dict[str, Any]]:
    """Build (ref_model, vel_model, input_steps, meta) for a built-in target or `pkg.mod:factory`."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if ":" in target:
        mod_name, fn_name = target.split(":", 1)
        fn = getattr(importlib.import_module(mod_name), fn_name)
        mod, ex = fn()
        step = (ex,) if isinstance(ex, torch.Tensor) else tuple(ex)
        ref_mod = copy.deepcopy(mod).eval()
        vel_mod = mod.eval()
        return ref_mod, vel_mod, [step], {"kind": "custom", "source": target}

    key = target.lower()
    if key == "smollm":
        from transformers.models.llama.configuration_llama import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

        snap = _hf_snapshot("HuggingFaceTB/SmolLM-135M")
        if snap is None:
            raise FileNotFoundError("Cached HuggingFaceTB/SmolLM-135M snapshot not found in ~/.cache/huggingface/hub")
        st = SafetensorsStore.open(snap)
        lcfg = LlamaConfig.from_pretrained(str(snap), local_files_only=True)
        lcfg._attn_implementation = "sdpa"

        class _SmolLayer0(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.l0 = LlamaDecoderLayer(lcfg, layer_idx=0)
                self.rot = LlamaRotaryEmbedding(lcfg)
                with torch.no_grad():
                    self.l0.load_state_dict(
                        {k: torch.from_numpy(st.load(f"model.layers.0.{k}", as_fp32=True)) for k in self.l0.state_dict()},
                        strict=True,
                    )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
                out = self.l0(x, position_embeddings=self.rot(x, pos))
                return out[0] if isinstance(out, tuple) else out

        mod = _SmolLayer0().eval()
        torch.manual_seed(10)
        x = torch.randn(1, 8, lcfg.hidden_size) * 0.2
        return mod, mod, [(x,)], {"kind": "builtin", "source": str(snap)}

    if key == "qwen3.5":
        snap = _hf_snapshot("Qwen/Qwen3.5-2B")
        q_st = SafetensorsStore.open(snap) if snap is not None else None

        class _Qwen35GatedDeltaNetStep(nn.Module):
            def __init__(self, d_model: int = 128, n_heads: int = 4, head_dim: int = 32, conv_k: int = 4) -> None:
                super().__init__()
                self.n_heads, self.head_dim = n_heads, head_dim
                self.qkv_dim = n_heads * head_dim * 3
                self.in_proj_qkv = nn.Linear(d_model, self.qkv_dim, bias=False)
                self.in_proj_z = nn.Linear(d_model, n_heads * head_dim, bias=False)
                self.in_proj_a = nn.Linear(d_model, n_heads, bias=False)
                self.in_proj_b = nn.Linear(d_model, n_heads, bias=False)
                self.conv1d = nn.Conv1d(self.qkv_dim, self.qkv_dim, kernel_size=conv_k, groups=self.qkv_dim, bias=False)
                self.A_log = nn.Parameter(torch.zeros(n_heads))
                self.dt_bias = nn.Parameter(torch.zeros(n_heads))
                self.norm_w = nn.Parameter(torch.ones(head_dim))
                self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
                self.register_buffer("conv_state", torch.zeros(1, self.qkv_dim, conv_k - 1))
                self.register_buffer("rec_state", torch.zeros(n_heads, head_dim, head_dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                qkv_in = self.in_proj_qkv(x).unsqueeze(-1)
                conv_win = torch.cat([self.conv_state, qkv_in], dim=-1)
                self.conv_state.copy_(conv_win[:, :, 1:])
                mixed = F.silu(self.conv1d(conv_win).squeeze(-1))
                q, k, v = mixed.chunk(3, dim=-1)
                q = F.normalize(q.view(self.n_heads, self.head_dim), p=2.0, dim=-1, eps=1e-6) * (self.head_dim ** -0.5)
                k = F.normalize(k.view(self.n_heads, self.head_dim), p=2.0, dim=-1, eps=1e-6)
                v = v.view(self.n_heads, self.head_dim)
                g = -torch.exp(self.A_log) * F.softplus(self.in_proj_a(x).squeeze(0) + self.dt_bias)
                decay = torch.exp(g).view(self.n_heads, 1, 1)
                beta = torch.sigmoid(self.in_proj_b(x).squeeze(0)).view(self.n_heads, 1)
                s_dec = self.rec_state * decay
                sk = torch.bmm(s_dec, k.unsqueeze(-1)).squeeze(-1)
                delta = (v - sk) * beta
                s_new = s_dec + torch.bmm(delta.unsqueeze(-1), k.unsqueeze(1))
                self.rec_state.copy_(s_new)
                out = torch.bmm(s_new, q.unsqueeze(-1)).squeeze(-1)
                out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w
                z = F.silu(self.in_proj_z(x).view(self.n_heads, self.head_dim))
                return self.out_proj((out * z).reshape(1, self.n_heads * self.head_dim))

        def _make() -> nn.Module:
            torch.manual_seed(11)
            m = _Qwen35GatedDeltaNetStep(128, 4, 32, 4).eval()
            if q_st is not None:
                pfx = "model.language_model.layers.0.linear_attn"
                with torch.no_grad():
                    m.in_proj_qkv.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_qkv.weight")[:384, :128]))
                    m.in_proj_z.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_z.weight")[:128, :128]))
                    m.in_proj_a.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_a.weight")[:4, :128]))
                    m.in_proj_b.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.in_proj_b.weight")[:4, :128]))
                    m.conv1d.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.conv1d.weight")[:384, :, :]))
                    m.A_log.copy_(torch.from_numpy(q_st.load(f"{pfx}.A_log")[:4]))
                    m.dt_bias.copy_(torch.from_numpy(q_st.load(f"{pfx}.dt_bias")[:4]))
                    m.norm_w.copy_(torch.from_numpy(q_st.load(f"{pfx}.norm.weight")[:32]))
                    m.out_proj.weight.copy_(torch.from_numpy(q_st.load(f"{pfx}.out_proj.weight")[:128, :128]))
            return m

        torch.manual_seed(12)
        steps = [(torch.randn(1, 128) * 0.5,) for _ in range(4)]
        return _make(), _make(), steps, {"kind": "builtin", "steps": len(steps), "cached_weights": q_st is not None}

    if key == "whisper":
        from transformers.models.whisper.configuration_whisper import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

        snap = _hf_snapshot("openai/whisper-small")
        if snap is None:
            raise FileNotFoundError("Cached openai/whisper-small snapshot not found in ~/.cache/huggingface/hub")
        st = SafetensorsStore.open(snap)
        wcfg = WhisperConfig.from_pretrained(str(snap), local_files_only=True)
        wcfg._attn_implementation = "sdpa"

        class _WhisperEnc0(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = WhisperEncoderLayer(wcfg)
                with torch.no_grad():
                    self.layer.load_state_dict(
                        {k: torch.from_numpy(st.load(f"model.encoder.layers.0.{k}", as_fp32=True)) for k in self.layer.state_dict()},
                        strict=True,
                    )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.layer(x, attention_mask=None)
                return out[0] if isinstance(out, tuple) else out

        mod = _WhisperEnc0().eval()
        torch.manual_seed(14)
        x = torch.randn(1, 8, wcfg.d_model) * 0.2
        return mod, mod, [(x,)], {"kind": "builtin", "source": str(snap)}

    if key == "dit":
        class _DiTAdaLNBlock(nn.Module):
            def __init__(self, d: int = 128, n_heads: int = 4, mlp_ratio: int = 4) -> None:
                super().__init__()
                self.n_heads, self.hd = n_heads, d // n_heads
                self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
                self.qkv = nn.Linear(d, 3 * d)
                self.proj = nn.Linear(d, d)
                self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
                self.fc1 = nn.Linear(d, d * mlp_ratio)
                self.fc2 = nn.Linear(d * mlp_ratio, d)
                self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

            def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
                s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
                h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
                bsz, seq, dim = h.shape
                q, k, v = self.qkv(h).view(bsz, seq, 3, self.n_heads, self.hd).unbind(dim=2)
                attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                x = x + g1.unsqueeze(1) * self.proj(attn.transpose(1, 2).reshape(bsz, seq, dim))
                h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
                return x + g2.unsqueeze(1) * self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))

        torch.manual_seed(15)
        mod = _DiTAdaLNBlock(128, 4, 4).eval()
        x, c = torch.randn(1, 8, 128) * 0.3, torch.randn(1, 128) * 0.3
        return mod, mod, [(x, c)], {"kind": "builtin"}

    if key == "cnn":
        class _VerifyCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.c1 = nn.Conv2d(4, 16, kernel_size=3, padding=1)
                self.c2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
                self.fc = nn.Linear(32 * 2 * 2, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = F.max_pool2d(F.relu(self.c1(x)), kernel_size=2)
                h = F.avg_pool2d(F.gelu(self.c2(h), approximate="tanh"), kernel_size=2)
                return self.fc(h.flatten(1))

        torch.manual_seed(16)
        mod = _VerifyCNN().eval()
        x = torch.randn(1, 4, 8, 8) * 0.5
        return mod, mod, [(x,)], {"kind": "builtin"}

    raise ValueError(f"Unknown target {target!r}; expected one of {BUILTIN_TARGETS} or 'pkg.mod:factory'")


def _flatten_tensors(obj: Any) -> list[np.ndarray]:
    if isinstance(obj, (tuple, list)):
        out: list[np.ndarray] = []
        for item in obj:
            out.extend(_flatten_tensors(item))
        return out
    arr = obj.detach().cpu().float().numpy() if hasattr(obj, "detach") else np.asarray(obj, dtype=np.float32)
    return [arr.reshape(-1)]


def _raw_ulp_diff(raw_a: bytes, raw_b: bytes, dtype: str) -> int:
    if len(raw_a) != len(raw_b):
        raise ValueError(f"Mismatched {dtype} buffer lengths: {len(raw_a)} != {len(raw_b)}")
    if dtype in ("bf16", "fp32"):
        if dtype == "bf16":
            elem_b, u_dt, i_dt = 2, "<u2", np.int32
            sign_m, exp_m, mant_m, sentinel = 0x8000, 0x7F80, 0x007F, 0xFFFF
        else:
            elem_b, u_dt, i_dt = 4, "<u4", np.int64
            sign_m, exp_m, mant_m, sentinel = 0x80000000, 0x7F800000, 0x007FFFFF, 0x7FFFFFFF
        if len(raw_a) % elem_b != 0:
            raise ValueError(f"{dtype} buffer length {len(raw_a)} not divisible by {elem_b}")
        if not raw_a:
            return 0
        a = np.frombuffer(raw_a, dtype=u_dt).astype(i_dt)
        b = np.frombuffer(raw_b, dtype=u_dt).astype(i_dt)
        a_exp1, b_exp1 = (a & exp_m) == exp_m, (b & exp_m) == exp_m
        if np.any(a_exp1 & ((a & mant_m) != 0)) or np.any(b_exp1 & ((b & mant_m) != 0)):
            return sentinel
        a_inf, b_inf = a_exp1 & ((a & mant_m) == 0), b_exp1 & ((b & mant_m) == 0)
        if np.any(a_inf != b_inf) or np.any((a_inf & b_inf) & ((a & sign_m) != (b & sign_m))):
            return sentinel
        a_ord = np.where((a & sign_m) != 0, sign_m - a, a)
        b_ord = np.where((b & sign_m) != 0, sign_m - b, b)
        return int(np.max(np.abs(a_ord - b_ord)))
    return 0 if raw_a == raw_b else 1


def output_slices_for_graph(cg: CompiledGraph) -> list[tuple[str, int, int, str]]:
    slices: list[tuple[str, int, int, str]] = []
    seen_spans: set[tuple[int, int, str]] = set()
    for nm in cg.fused_graph.outputs:
        addr, shape, dt = cg.output_addrs.get(nm, cg.io_addrs[nm])
        nbytes = int(math.prod(shape)) * (2 if dt == "bf16" else 4)
        span = (addr, nbytes, dt)
        if span not in seen_spans:
            seen_spans.add(span)
            slices.append((nm, addr, nbytes, dt))
    for st in cg.fused_graph.states:
        if st not in cg.io_addrs:
            continue
        addr, shape, dt = cg.io_addrs[st]
        nbytes = int(math.prod(shape)) * (2 if dt == "bf16" else 4)
        span = (addr, nbytes, dt)
        if span not in seen_spans:
            seen_spans.add(span)
            slices.append((st, addr, nbytes, dt))
    return slices


def _read_output_raws(cg: CompiledGraph, backend: Any) -> list[tuple[bytes, str]]:
    return [(backend.read_dram(addr, nbytes), dt) for _nm, addr, nbytes, dt in output_slices_for_graph(cg)]


def verify_target(
    target: str,
    *,
    fmt: str = "bf16",
    cfg: TileConfig = RTL_EXACT_CFG,
    verilator_bin: str | Path | None = None,
    dram_mode: str = "fixed",
    cos_tol: float = 0.99,
    max_abs_tol: float | None = None,
    use_native: bool = True,
) -> VerifyReport:
    """Compile, sanitize, profile, and verify a target against PyTorch FP32 (+ optional Verilator RTL)."""
    import torch
    from velta.torch_frontend import compile as velta_compile

    ref_mod, vel_mod, input_steps, meta = resolve_target(target)
    vm = velta_compile(vel_mod, input_steps[0], cfg=cfg, linear_fmt=fmt)
    cg = vm.compiled

    with torch.no_grad():
        ref_outs = [ref_mod(*step) for step in input_steps]

    sim_outs: list[Any] = []
    sim_raws: list[list[tuple[bytes, str]]] = []
    runtime_conflicts = 0
    for step in input_steps:
        sim_outs.append(vm(*step))
        if vm.last_result is not None:
            runtime_conflicts += vm.last_result.bank_conflicts
        sim_raws.append(_read_output_raws(cg, vm.backend))

    min_cos = 1.0
    max_abs = 0.0
    for r_out, s_out in zip(ref_outs, sim_outs):
        for ra, sa in zip(_flatten_tensors(r_out), _flatten_tensors(s_out)):
            if not (np.all(np.isfinite(ra)) and np.all(np.isfinite(sa))):
                max_abs = float("inf")
                min_cos = 0.0
                continue
            ra64, sa64 = ra.astype(np.float64), sa.astype(np.float64)
            diff = float(np.max(np.abs(ra64 - sa64))) if ra64.size else 0.0
            if not math.isfinite(diff):
                max_abs = float("inf")
                min_cos = 0.0
                continue
            max_abs = max(max_abs, diff)
            denom = float(np.linalg.norm(ra64) * np.linalg.norm(sa64))
            cos = float(np.dot(ra64, sa64) / denom) if denom > 0.0 else (1.0 if diff == 0.0 else 0.0)
            if not math.isfinite(cos):
                cos = 0.0
            min_cos = min(min_cos, cos)

    # Build clean initial step-0 DRAM image for profiler & hardware sanitizer
    dram0 = bytearray(max(cg.dram_used, 64))
    for addr, blob in cg.dram_images:
        dram0[addr : addr + len(blob)] = blob
    for nm, t in zip(vm._input_names, input_steps[0]):
        addr, shape, dt = cg.io_addrs[nm]
        raw = _encode_typed(t.detach().cpu().numpy().reshape(shape), dt)
        dram0[addr : addr + len(raw)] = raw
    out_slices = output_slices_for_graph(cg)
    prof = profile_compiled(vm, input_steps[0], cfg=cfg)
    san = sanitize_program(cg.program, dram0, cfg, output_slices=out_slices)

    tags: list[str] = ["[sim]"]
    max_ulp: int | None = None
    details: dict[str, Any] = {
        "meta": meta,
        "insts": prof.insts,
        "dram_used_bytes": cg.dram_used,
        "icache_misses": prof.icache_misses,
        "sanitizer_errors": sum(1 for f in san.findings if f.severity == "ERROR"),
        "sanitizer_warns": sum(1 for f in san.findings if f.severity == "WARN"),
    }

    verilator_ok = True
    if verilator_bin is not None:
        need_mb = max(16, math.ceil((cg.dram_used + len(cg.program) + 65536) / (1024 * 1024)) + 4)
        vbe = (
            NativeBackend(kind="verilator", verilator_bin=verilator_bin, dram_mode=dram_mode, dram_mb=need_mb, cfg=cfg)
            if use_native
            else VerilatorAXIBackend(axi_bin=verilator_bin, dram_mb=need_mb, cfg=cfg)
        )
        try:
            cg.load_into(vbe)
            ulp_hi = 0
            v_conflicts = 0
            last_vres = None
            for step_idx, step in enumerate(input_steps):
                for nm, t in zip(vm._input_names, step):
                    addr, shape, dt = cg.io_addrs[nm]
                    vbe.write_dram(addr, _encode_typed(t.detach().cpu().numpy().reshape(shape), dt))
                last_vres = vbe.execute(cg.program, cg.dram_used)
                v_conflicts += last_vres.bank_conflicts
                v_raws = _read_output_raws(cg, vbe)
                for (sb, dt), (vb, _) in zip(sim_raws[step_idx], v_raws):
                    ulp_hi = max(ulp_hi, _raw_ulp_diff(sb, vb, dt))
            max_ulp = ulp_hi
            runtime_conflicts += v_conflicts
            tags.append(vbe.tag)
            if last_vres is not None:
                details["verilator"] = {
                    "tag": last_vres.tag,
                    "cycles": last_vres.cycles,
                    "insts": last_vres.insts,
                    "dma_cycles": last_vres.dma_cycles,
                    "overlap_cycles": last_vres.overlap_cycles,
                    "icache_misses": last_vres.icache_misses,
                    "bank_conflicts": v_conflicts,
                    "max_ulp": ulp_hi,
                }
            verilator_ok = (v_conflicts == 0) and (ulp_hi == 0)
        finally:
            if hasattr(vbe, "close"):
                vbe.close()

    static_conflicts = sum(1 for v in cg.bank_proof.conflicts if v.kind in ("dma_vs_comp", "comp_vs_dma"))
    passed = (
        static_conflicts == 0
        and runtime_conflicts == 0
        and san.passed
        and min_cos >= cos_tol
        and (max_abs_tol is None or max_abs <= max_abs_tol)
        and verilator_ok
    )
    return VerifyReport(
        target=target,
        passed=passed,
        fmt=fmt,
        cfg_name=cfg.name,
        tags=tuple(tags),
        cosine=min_cos,
        max_abs_err=max_abs,
        max_ulp=max_ulp,
        bank_conflicts_static=static_conflicts,
        bank_conflicts_runtime=runtime_conflicts,
        sanitizer_passed=san.passed,
        cycles=prof.cycles,
        dram_bw_gbs=prof.dram_bw_gbs,
        dram_bw_pct=prof.dram_bw_pct_roofline,
        details=details,
    )
