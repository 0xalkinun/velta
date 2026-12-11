"""Minimal data-driven autoregressive LLM runner for Velta (pure-NumPy core)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np

from velta.compiler import CompiledGraph, _check_backend_cfg, compile_graph
from velta.ir import IRGraph
from velta.runtime import ExecResult, SimBackend, VeltaBackend
from velta.sim import EDGE_LPDDR5X_CFG, TileConfig
from velta.weights import SafetensorsStore, resolve_model_path

_align = lambda n: ((n + 63) // 64) * 64


@dataclass(frozen=True)
class _ModelSpec:
    arch: str; prefix: str; hidden_size: int; num_layers: int; vocab_size: int
    rms_norm_eps: float; tie_word_embeddings: bool; num_attention_heads: int
    num_key_value_heads: int; head_dim: int; rope_theta: float; rot_dim: int
    layer_types: tuple[str, ...]; eos_token_ids: frozenset[int]
    lin_nk: int = 0; lin_nv: int = 0; lin_dk: int = 0; lin_dv: int = 0; conv_k: int = 4


def _parse_spec(model_dir: Path, st: SafetensorsStore, n_layers: int | None) -> _ModelSpec:
    raw = json.loads((model_dir / "config.json").read_text())
    mtype = raw.get("model_type", "")
    if mtype == "qwen3_5" and isinstance(raw.get("text_config"), dict):
        cfg, arch = raw["text_config"], "qwen3_5"
    elif mtype == "qwen3_5_text":
        cfg, arch = raw, "qwen3_5"
    elif mtype in ("llama", "qwen2", "qwen3", "mistral"):
        cfg, arch = raw, "llama"
    else:
        raise ValueError(f"Unsupported model_type {mtype!r} in {model_dir / 'config.json'}")
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."
    d, n_tot = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    nl = n_tot if n_layers is None else int(n_layers)
    if not (1 <= nl <= n_tot):
        raise ValueError(f"n_layers must be in 1..{n_tot}, got {nl}")
    n_h = int(cfg["num_attention_heads"])
    n_kv, hd = int(cfg.get("num_key_value_heads", n_h)), int(cfg.get("head_dim", d // n_h))
    rp = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else {}
    theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    rot_dim = int(round(hd * float(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))))
    ltypes = tuple(cfg["layer_types"][:nl]) if arch == "qwen3_5" else ("full_attention",) * nl
    raw_eos = cfg.get("eos_token_id", raw.get("eos_token_id"))
    eos = frozenset(int(x) for x in (raw_eos if isinstance(raw_eos, list) else ([] if raw_eos is None else [raw_eos])))
    return _ModelSpec(
        arch, prefix, d, nl, int(cfg["vocab_size"]), float(cfg.get("rms_norm_eps", 1e-5)),
        bool(cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
        n_h, n_kv, hd, theta, rot_dim, ltypes, eos,
        int(cfg.get("linear_num_key_heads", 0)), int(cfg.get("linear_num_value_heads", 0)),
        int(cfg.get("linear_key_head_dim", 0)), int(cfg.get("linear_value_head_dim", 0)),
        int(cfg.get("linear_conv_kernel_dim", 4)),
    )


def _rope_part(g: IRGraph, x: str, cos: str, sin: str, rot_dim: int, hd: int) -> str:
    return g.rope(x, cos, sin, out_dtype="bf16") if rot_dim == hd else g.cat([g.rope(g.slice(x, -1, 0, rot_dim), cos, sin, out_dtype="bf16"), g.slice(x, -1, rot_dim, hd)], axis=-1)


def _l2norm(g: IRGraph, x: str, eps: float = 1e-6) -> str:
    s2 = g.reduce("sum", g.alu("mul", x, x, out_dtype="fp32"), axis=-1, keepdim=True, out_dtype="fp32")
    return g.alu("mul", x, g.sfu("rsqrt", g.alu("add", s2, g.scalar(eps, "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32")


def _mlp_tail(g: IRGraph, x1: str, st: SafetensorsStore, lp: str, norm_off: float, eps: float, fmt: str) -> str:
    h2 = g.rmsnorm(x1, g.const("post_norm", st.load(lp + "post_attention_layernorm.weight") + norm_off, "fp32"), eps=eps, out_dtype="bf16")
    wg, wu, wd = (g.weight(n, st.load(lp + k), fmt) for n, k in (("wg", "mlp.gate_proj.weight"), ("wu", "mlp.up_proj.weight"), ("wd", "mlp.down_proj.weight")))
    return g.alu("add", x1, g.swiglu(h2, wg, wu, wd, fmt=fmt, out_dtype="bf16"), out_dtype="bf16")


def _build_attn_layer(spec: _ModelSpec, st: SafetensorsStore, idx: int, fmt: str, max_ctx: int) -> IRGraph:
    lp, is_q35 = f"{spec.prefix}layers.{idx}.", spec.arch == "qwen3_5"
    off, d, n_h, n_kv, hd, eps = (1.0 if is_q35 else 0.0), spec.hidden_size, spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim, spec.rms_norm_eps
    g = IRGraph(f"layer_{idx}_attn")
    x, cos, sin, mask = g.input("x", (1, d), "bf16"), g.input("cos", (1, 1, spec.rot_dim // 2), "fp32"), g.input("sin", (1, 1, spec.rot_dim // 2), "fp32"), g.input("mask", (1, 1, max_ctx), "fp32")
    kc, vc = g.state("k_cache", np.zeros((n_kv, max_ctx, hd), np.float32), "bf16"), g.state("v_cache", np.zeros((n_kv, max_ctx, hd), np.float32), "bf16")
    h = g.rmsnorm(x, g.const("in_norm", st.load(lp + "input_layernorm.weight") + off, "fp32"), eps=eps, out_dtype="bf16")
    wq, wk, wv, wo = (g.weight(n, st.load(lp + k), fmt) for n, k in (("wq", "self_attn.q_proj.weight"), ("wk", "self_attn.k_proj.weight"), ("wv", "self_attn.v_proj.weight"), ("wo", "self_attn.o_proj.weight")))
    bq, bk, bv, bo = (g.const(n, st.load(lp + k), "fp32") if (lp + k) in st else None for n, k in (("bq", "self_attn.q_proj.bias"), ("bk", "self_attn.k_proj.bias"), ("bv", "self_attn.v_proj.bias"), ("bo", "self_attn.o_proj.bias")))
    gate: str | None = None
    if is_q35:
        qg = g.view(g.linear(h, wq, bias=bq, fmt=fmt, out_dtype="bf16"), (n_h, 2, hd))
        q, gate = g.view(g.slice(qg, 1, 0, 1), (n_h, 1, hd)), g.view(g.slice(qg, 1, 1, 2), (1, n_h * hd))
        q = g.rmsnorm(q, g.const("q_norm", st.load(lp + "self_attn.q_norm.weight") + 1.0, "fp32"), eps=eps, out_dtype="bf16")
    else:
        q = g.view(g.linear(h, wq, bias=bq, fmt=fmt, out_dtype="bf16"), (n_h, 1, hd))
        if (lp + "self_attn.q_norm.weight") in st:
            q = g.rmsnorm(q, g.const("q_norm", st.load(lp + "self_attn.q_norm.weight"), "fp32"), eps=eps, out_dtype="bf16")
    k = g.view(g.linear(h, wk, bias=bk, fmt=fmt, out_dtype="bf16"), (n_kv, 1, hd))
    if (lp + "self_attn.k_norm.weight") in st:
        k = g.rmsnorm(k, g.const("k_norm", st.load(lp + "self_attn.k_norm.weight") + off, "fp32"), eps=eps, out_dtype="bf16")
    v = g.view(g.linear(h, wv, bias=bv, fmt=fmt, out_dtype="bf16"), (n_kv, 1, hd))
    q, k = _rope_part(g, q, cos, sin, spec.rot_dim, hd), _rope_part(g, k, cos, sin, spec.rot_dim, hd)
    g.write_state_row(kc, k, axis=1)
    g.write_state_row(vc, v, axis=1)
    attn = g.view(g.sdpa(q, kc, vc, attn_mask=mask, out_dtype="bf16"), (1, n_h * hd))
    if gate is not None:
        attn = g.alu("mul", attn, g.sigmoid(gate, out_dtype="fp32"), out_dtype="bf16")
    g.mark_output(_mlp_tail(g, g.alu("add", x, g.linear(attn, wo, bias=bo, fmt=fmt, out_dtype="bf16"), out_dtype="bf16"), st, lp, off, eps, fmt))
    return g


def _build_gdn_layer(spec: _ModelSpec, st: SafetensorsStore, idx: int, fmt: str) -> IRGraph:
    lp, eps = f"{spec.prefix}layers.{idx}.", spec.rms_norm_eps
    nk, nv, dk, dv, ck = spec.lin_nk, spec.lin_nv, spec.lin_dk, spec.lin_dv, spec.conv_k
    k_dim, v_dim, conv_dim = nk * dk, nv * dv, 2 * nk * dk + nv * dv
    g = IRGraph(f"layer_{idx}_gdn")
    x = g.input("x", (1, spec.hidden_size), "bf16")
    conv_st, rec_st = g.state("conv_st", np.zeros((ck - 1, conv_dim), np.float32), "bf16"), g.state("rec_st", np.zeros((nv, dv, dk), np.float32), "fp32")
    h = g.rmsnorm(x, g.const("in_norm", st.load(lp + "input_layernorm.weight") + 1.0, "fp32"), eps=eps, out_dtype="bf16")
    qkv_raw = g.linear(h, g.weight("wqkv", st.load(lp + "linear_attn.in_proj_qkv.weight"), fmt), fmt=fmt, out_dtype="bf16")
    z = g.view(g.linear(h, g.weight("wz", st.load(lp + "linear_attn.in_proj_z.weight"), fmt), fmt=fmt, out_dtype="bf16"), (nv, dv))
    b = g.linear(h, g.weight("wb", st.load(lp + "linear_attn.in_proj_b.weight"), "bf16"), fmt="bf16", out_dtype="fp32")
    a = g.linear(h, g.weight("wa", st.load(lp + "linear_attn.in_proj_a.weight"), "bf16"), fmt="bf16", out_dtype="fp32")
    cw, c_sl, acc = st.load(lp + "linear_attn.conv1d.weight")[:, 0, :], [g.slice(conv_st, 0, i, i + 1) for i in range(ck - 1)], None
    for i, term_in in enumerate((*c_sl, qkv_raw)):
        prod = g.alu("mul", term_in, g.const(f"cw{i}", cw[:, i].reshape(1, conv_dim), "fp32"), out_dtype="fp32")
        acc = prod if acc is None else g.alu("add", acc, prod, out_dtype="fp32")
    assert acc is not None
    qkv = g.silu(acc, out_dtype="fp32")
    g.update_state(conv_st, g.cat([*c_sl[1:], qkv_raw], axis=0))
    q, k, v = g.view(g.slice(qkv, 1, 0, k_dim), (nk, 1, dk)), g.view(g.slice(qkv, 1, k_dim, 2 * k_dim), (nk, 1, dk)), g.view(g.slice(qkv, 1, 2 * k_dim, conv_dim), (nv, dv, 1))
    if nv != nk:
        rep = nv // nk
        q = g.view(g.cat([g.view(q, (nk, 1, 1, dk))] * rep, axis=1), (nv, 1, dk))
        k = g.view(g.cat([g.view(k, (nk, 1, 1, dk))] * rep, axis=1), (nv, 1, dk))
    q, k = g.alu("mul", _l2norm(g, q), g.scalar(float(dk**-0.5), "fp32"), out_dtype="fp32"), _l2norm(g, k)
    beta = g.view(g.sigmoid(b, out_dtype="fp32"), (nv, 1, 1))
    neg_a = -np.exp(st.load(lp + "linear_attn.A_log").astype(np.float64)).astype(np.float32)
    dt_b = st.load(lp + "linear_attn.dt_bias").astype(np.float32)
    decay = g.view(g.exp(g.alu("mul", g.const("neg_a", neg_a.reshape(1, nv), "fp32"), g.softplus(g.alu("add", a, g.const("dt_b", dt_b.reshape(1, nv), "fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32"), out_dtype="fp32"), (nv, 1, 1))
    s_dec = g.alu("mul", rec_st, decay, out_dtype="fp32")
    kv_mem = g.view(g.gemm(k, s_dec, transpose_b=True, out_dtype="fp32"), (nv, dv, 1))
    s_new = g.alu("add", s_dec, g.alu("mul", g.alu("mul", g.alu("sub", v, kv_mem, out_dtype="fp32"), beta, out_dtype="fp32"), k, out_dtype="fp32"), out_dtype="fp32")
    g.update_state(rec_st, s_new)
    o_norm = g.rmsnorm(g.view(g.gemm(q, s_new, transpose_b=True, out_dtype="fp32"), (nv, dv)), g.const("gnorm", st.load(lp + "linear_attn.norm.weight"), "fp32"), eps=eps, out_dtype="fp32")
    o_gated = g.view(g.alu("mul", o_norm, g.silu(z, out_dtype="fp32"), out_dtype="bf16"), (1, v_dim))
    x1 = g.alu("add", x, g.linear(o_gated, g.weight("wo", st.load(lp + "linear_attn.out_proj.weight"), fmt), fmt=fmt, out_dtype="bf16"), out_dtype="bf16")
    g.mark_output(_mlp_tail(g, x1, st, lp, 1.0, eps, fmt))
    return g


def _build_head_graph(spec: _ModelSpec, st: SafetensorsStore, embed_w: np.ndarray, fmt: str) -> IRGraph:
    g = IRGraph("lm_head")
    x = g.input("x", (1, spec.hidden_size), "bf16")
    h = g.rmsnorm(x, g.const("fnorm", st.load(spec.prefix + "norm.weight") + (1.0 if spec.arch == "qwen3_5" else 0.0), "fp32"), eps=spec.rms_norm_eps, out_dtype="bf16")
    lm_w = embed_w if (spec.tie_word_embeddings or "lm_head.weight" not in st) else st.load("lm_head.weight")
    g.mark_output(g.linear(h, g.weight("lm_head", lm_w, fmt), fmt=fmt, out_dtype="fp32"))
    return g


def _agg_exec(results: list[ExecResult], cfg: TileConfig) -> ExecResult:
    tot_cyc = sum(r.cycles for r in results)
    eff_bw = (sum(r.eff_dram_bw_gbs * r.cycles for r in results) / tot_cyc) if tot_cyc else 0.0
    rd_b, wr_b = sum(r.axi_bursts for r in results), sum(r.axi_wr_bursts for r in results)
    return ExecResult(
        results[0].tag if results else "", tot_cyc, sum(r.insts for r in results), sum(r.dma_cycles for r in results),
        sum(r.overlap_cycles for r in results), sum(r.bank_conflicts for r in results), eff_bw,
        (100.0 * eff_bw / cfg.dram_bw_gbs) if cfg.dram_bw_gbs else 0.0, sum(r.energy_mj for r in results),
        rd_b, (sum(r.axi_avg_beats * r.axi_bursts for r in results) / rd_b) if rd_b else 0.0,
        sum(r.mac_cycles for r in results), sum(r.vec_cycles for r in results), sum(r.icache_misses for r in results),
        wr_b, (sum(r.axi_wr_avg_beats * r.axi_wr_bursts for r in results) / wr_b) if wr_b else 0.0,
    )


class VeltaModel:
    """Compiled autoregressive LLM executing on a shared-DRAM VeltaBackend."""

    def __init__(
        self, model_id: str, model_dir: Path, spec: _ModelSpec, fmt: str, max_ctx: int,
        embed_weight: np.ndarray, layers: list[tuple[str, CompiledGraph]], head: CompiledGraph | None,
        backend: VeltaBackend, dram_top: int,
    ) -> None:
        self.model_id, self.model_dir, self.spec, self.arch, self.fmt, self.max_ctx = model_id, model_dir, spec, spec.arch, fmt, max_ctx
        self.hidden_size, self.vocab_size, self.num_layers, self.eos_token_ids = spec.hidden_size, spec.vocab_size, spec.num_layers, spec.eos_token_ids
        self.embed_weight, self.layers, self.head, self.backend, self.cfg, self.dram_top, self.pos = embed_weight, layers, head, backend, backend.cfg, dram_top, 0
        freqs = np.outer(np.arange(max_ctx, dtype=np.float64), 1.0 / (spec.rope_theta ** (np.arange(0, spec.rot_dim, 2, dtype=np.float64) / spec.rot_dim)))
        self._cos, self._sin = np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)
        for _, cg in self.layers:
            cg.load_into(self.backend)
        if self.head is not None:
            self.head.load_into(self.backend)

    @property
    def bank_proof_verified(self) -> bool:
        return all(cg.bank_proof.verified for _, cg in self.layers) and (self.head is None or self.head.bank_proof.verified)

    def reset(self) -> None:
        self.pos = 0
        for _, cg in self.layers:
            cg.reset_states(self.backend)

    def step(self, token_id: int) -> tuple[np.ndarray, ExecResult]:
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}")
        tid = int(token_id)
        if not (0 <= tid < self.vocab_size):
            raise IndexError(f"token_id {tid} out of range [0, {self.vocab_size})")
        if self.pos >= self.max_ctx:
            raise IndexError(f"Sequence length exceeded max_ctx={self.max_ctx}")
        x, cos, sin = self.embed_weight[tid : tid + 1], self._cos[self.pos].reshape(1, 1, -1), self._sin[self.pos].reshape(1, 1, -1)
        mask = np.full((1, 1, self.max_ctx), -1e9, dtype=np.float32)
        mask[0, 0, : self.pos + 1] = 0.0
        results: list[ExecResult] = []
        for ltype, cg in self.layers:
            if ltype == "full_attention":
                cg.set_pos(self.pos)
                outs, r = cg.execute(self.backend, {"x": x, "cos": cos, "sin": sin, "mask": mask}, dram_top=self.dram_top)
            elif ltype == "linear_attention":
                outs, r = cg.execute(self.backend, {"x": x}, dram_top=self.dram_top)
            else:
                raise ValueError(f"Unsupported layer_type {ltype!r}")
            x, _ = outs[cg.plan.qgraph.outputs[0]], results.append(r)
        if self.head is not None:
            outs, r = self.head.execute(self.backend, {"x": x}, dram_top=self.dram_top)
            results.append(r)
            out_arr = outs[self.head.plan.qgraph.outputs[0]].reshape(-1)
        else:
            out_arr = x.reshape(-1)
        self.pos += 1
        return out_arr, _agg_exec(results, self.cfg)

    def generate(self, prompt_ids: Sequence[int], max_new_tokens: int = 8, *, stop_on_eos: bool = True) -> tuple[list[int], list[ExecResult]]:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if self.head is None:
            raise RuntimeError("generate() requires compute_logits=True")
        self.reset()
        step_results, logits, generated = [], np.empty(0, dtype=np.float32), []
        for tid in prompt_ids:
            logits, r = self.step(int(tid))
            step_results.append(r)
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(logits))
            generated.append(nxt)
            if (stop_on_eos and nxt in self.eos_token_ids) or len(generated) >= max_new_tokens or self.pos >= self.max_ctx:
                break
            logits, r = self.step(nxt)
            step_results.append(r)
        return generated, step_results


def load_model(
    model_id: str | Path, *, fmt: str = "mx8", backend: VeltaBackend | None = None, cfg: TileConfig | None = None,
    max_ctx: int = 128, n_layers: int | None = None, compute_logits: bool = True, dram_mb: int | None = None,
) -> VeltaModel:
    """Load a cached HF safetensors model and compile all layers onto a single VeltaBackend."""
    if max_ctx <= 0:
        raise ValueError(f"max_ctx must be positive, got {max_ctx}")
    if dram_mb is not None and (isinstance(dram_mb, bool) or not isinstance(dram_mb, int) or dram_mb <= 0):
        raise ValueError(f"dram_mb must be a positive int, got {dram_mb!r}")
    if backend is not None and cfg is not None:
        _check_backend_cfg(cfg, backend)
    model_dir = resolve_model_path(model_id)
    assert model_dir is not None
    st = SafetensorsStore.open(model_dir)
    spec = _parse_spec(model_dir, st, n_layers)
    eff_cfg = backend.cfg if backend is not None else (cfg or EDGE_LPDDR5X_CFG)
    embed_w = st.load(spec.prefix + "embed_tokens.weight")
    layers, cursor, max_prog = [], 0, 0
    for i, ltype in enumerate(spec.layer_types):
        if ltype == "full_attention":
            g = _build_attn_layer(spec, st, i, fmt, max_ctx)
        elif ltype == "linear_attention":
            g = _build_gdn_layer(spec, st, i, fmt)
        else:
            raise ValueError(f"Unsupported layer_type {ltype!r}")
        cg = compile_graph(g, cfg=eff_cfg, dram_base=cursor)
        layers.append((ltype, cg))
        cursor, max_prog = _align(cg.dram_used), max(max_prog, len(cg.program))
    head = compile_graph(_build_head_graph(spec, st, embed_w, fmt), cfg=eff_cfg, dram_base=cursor) if compute_logits else None
    if head is not None:
        cursor, max_prog = _align(head.dram_used), max(max_prog, len(head.program))
    need_bytes = _align(cursor) + max_prog
    need_mb = math.ceil((need_bytes + 4 * 1024 * 1024) / (1024 * 1024))
    if backend is None:
        if dram_mb is not None and dram_mb * 1024 * 1024 < need_bytes:
            raise MemoryError(f"Requested dram_mb={dram_mb} MB < required {need_bytes / (1024 * 1024):.1f} MB for {model_id}")
        backend = SimBackend(dram_mb=dram_mb or need_mb, cfg=eff_cfg)
    elif (b_sz := getattr(backend, "dram_size", None)) is not None and b_sz < need_bytes:
        raise MemoryError(f"Backend DRAM ({b_sz / (1024 * 1024):.1f} MB) < required {need_bytes / (1024 * 1024):.1f} MB for {model_id}")
    return VeltaModel(str(model_id), model_dir, spec, fmt, max_ctx, embed_w, layers, head, backend, cursor)
