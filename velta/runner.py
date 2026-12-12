"""Run a Hugging Face LLM on Velta, one token at a time (NumPy only).

load_model compiles each decoder layer and the output head into its own program, all in
one shared DRAM. The host does the embedding lookup, RoPE tables, and the mask.
Each attention layer also gets programs that read only the first 16, 32, 64, ... cache
slots. They share the layer's weights and KV cache in DRAM, and step() runs the shortest
one that holds the position, so attention cost follows the position, not max_ctx.
"""

from __future__ import annotations

import contextlib
import json
import math
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from velta.compiler import CompiledGraph, compile_graph
from velta.helpers import align
from velta.ir import IRGraph
from velta.quant import BITS_PER_ELEM, dequantize, quantize
from velta.runtime import ExecResult, SimBackend, VeltaBackend, check_backend_cfg
from velta.sim import RTL_EXACT_CFG, TileConfig
from velta.weights import SafetensorsStore, resolve_model_path

_MB = 1024 * 1024


@dataclass(frozen=True)
class _ModelSpec:
    """The parts of a model's config.json that the layer builders need."""

    arch: str  # "llama" or "qwen3_5"
    prefix: str  # weight name prefix, such as "model."
    hidden_size: int
    num_layers: int
    vocab_size: int
    rms_norm_eps: float
    tie_word_embeddings: bool
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    rot_dim: int  # how many dims of each head RoPE rotates
    layer_types: tuple[str, ...]  # "full_attention" or "linear_attention" per layer
    eos_token_ids: frozenset[int]
    # GatedDeltaNet (linear attention) sizes, Qwen3.5 only.
    lin_nk: int = 0
    lin_nv: int = 0
    lin_dk: int = 0
    lin_dv: int = 0
    conv_k: int = 4


def _prefix(st: SafetensorsStore) -> str:
    """The weight name prefix: "model.language_model." for Qwen3.5, else "model."."""
    return "model.language_model." if "model.language_model.embed_tokens.weight" in st else "model."


def _parse_spec(model_dir: Path, st: SafetensorsStore, n_layers: int | None) -> _ModelSpec:
    raw = json.loads((model_dir / "config.json").read_text())
    mtype = raw.get("model_type", "")
    if mtype == "qwen3_5" and isinstance(raw.get("text_config"), dict):
        cfg, arch = raw["text_config"], "qwen3_5"
    elif mtype == "llama":
        cfg, arch = raw, "llama"
    else:
        raise ValueError(
            f"Unsupported model_type {mtype!r} in {model_dir / 'config.json'}. "
            "Velta runs llama (such as SmolLM-135M) and qwen3_5 (Qwen3.5-0.8B)."
        )
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise ValueError(f"{model_dir / 'config.json'}: linear biases are not supported")
    prefix = _prefix(st)
    hidden = int(cfg["hidden_size"])
    n_total = int(cfg["num_hidden_layers"])
    n_used = n_total if n_layers is None else int(n_layers)
    if not (1 <= n_used <= n_total):
        raise ValueError(f"n_layers is {n_used}, but the model has {n_total} layers")
    n_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    rope = cfg.get("rope_parameters") if isinstance(cfg.get("rope_parameters"), dict) else {}
    theta = float(rope.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    rotary = float(rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    layer_types = tuple(cfg["layer_types"][:n_used]) if arch == "qwen3_5" else ("full_attention",) * n_used
    raw_eos = cfg.get("eos_token_id", raw.get("eos_token_id"))
    if raw_eos is None:
        eos = []
    elif isinstance(raw_eos, list):
        eos = raw_eos
    else:
        eos = [raw_eos]
    tie = cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
    return _ModelSpec(
        arch=arch, prefix=prefix, hidden_size=hidden, num_layers=n_used, vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)), tie_word_embeddings=bool(tie), num_attention_heads=n_heads,
        num_key_value_heads=int(cfg.get("num_key_value_heads", n_heads)), head_dim=head_dim, rope_theta=theta,
        rot_dim=int(round(head_dim * rotary)), layer_types=layer_types, eos_token_ids=frozenset(int(t) for t in eos),
        lin_nk=int(cfg.get("linear_num_key_heads", 0)), lin_nv=int(cfg.get("linear_num_value_heads", 0)),
        lin_dk=int(cfg.get("linear_key_head_dim", 0)), lin_dv=int(cfg.get("linear_value_head_dim", 0)),
        conv_k=int(cfg.get("linear_conv_kernel_dim", 4)),
    )


def _rope_part(g: IRGraph, x: str, cos: str, sin: str, rot_dim: int, hd: int) -> str:
    """RoPE on the first rot_dim dims of each head; the rest pass through."""
    if rot_dim == hd:
        return g.rope(x, cos, sin, out_dtype="bf16")
    rotated = g.rope(g.slice(x, -1, 0, rot_dim), cos, sin, out_dtype="bf16")
    return g.cat([rotated, g.slice(x, -1, rot_dim, hd)], axis=-1)


def _l2norm(g: IRGraph, x: str, eps: float = 1e-6) -> str:
    """x / sqrt(sum(x^2) + eps) over the last dim, in fp32."""
    sq = g.alu("mul", x, x, out_dtype="fp32")
    sum_sq = g.reduce("sum", sq, axis=-1, keepdim=True, out_dtype="fp32")
    sum_eps = g.alu("add", sum_sq, g.scalar(eps, "fp32"), out_dtype="fp32")
    return g.alu("mul", x, g.sfu("rsqrt", sum_eps, out_dtype="fp32"), out_dtype="fp32")


def _mlp_tail(g: IRGraph, x1: str, st: SafetensorsStore, lp: str, norm_off: float, eps: float, fmt: str) -> str:
    """x1 + swiglu(rmsnorm(x1)): the second half of a decoder layer."""
    norm_w = st.load(lp + "post_attention_layernorm.weight") + norm_off
    h2 = g.rmsnorm(x1, g.const("post_norm", norm_w, "fp32"), eps=eps, out_dtype="bf16")
    wg = g.weight("wg", st.load(lp + "mlp.gate_proj.weight"), fmt)
    wu = g.weight("wu", st.load(lp + "mlp.up_proj.weight"), fmt)
    wd = g.weight("wd", st.load(lp + "mlp.down_proj.weight"), fmt)
    mlp = g.swiglu(h2, wg, wu, wd, fmt=fmt, out_dtype="bf16")
    return g.alu("add", x1, mlp, out_dtype="bf16")


def _build_attn_layer(
    spec: _ModelSpec, st: SafetensorsStore, idx: int, fmt: str, max_ctx: int, live: int | None = None
) -> IRGraph:
    """One attention layer for one token. The KV cache is a state, written at set_pos.

    Attention reads the first `live` cache slots (default: all max_ctx of them).
    """
    lp = f"{spec.prefix}layers.{idx}."
    is_q35 = spec.arch == "qwen3_5"
    # Qwen3.5 stores norm weights as offsets from 1.
    off = 1.0 if is_q35 else 0.0
    d, n_h, n_kv = spec.hidden_size, spec.num_attention_heads, spec.num_key_value_heads
    hd, eps = spec.head_dim, spec.rms_norm_eps
    g = IRGraph(f"layer_{idx}_attn")
    x = g.input("x", (1, d), "bf16")
    cos = g.input("cos", (1, 1, spec.rot_dim // 2), "fp32")
    sin = g.input("sin", (1, 1, spec.rot_dim // 2), "fp32")
    live = live or max_ctx
    mask = g.input("mask", (1, 1, live), "fp32")
    kc = g.state("k_cache", np.zeros((n_kv, max_ctx, hd), np.float32), "bf16")
    vc = g.state("v_cache", np.zeros((n_kv, max_ctx, hd), np.float32), "bf16")
    in_norm = g.const("in_norm", st.load(lp + "input_layernorm.weight") + off, "fp32")
    h = g.rmsnorm(x, in_norm, eps=eps, out_dtype="bf16")
    wq = g.weight("wq", st.load(lp + "self_attn.q_proj.weight"), fmt)
    wk = g.weight("wk", st.load(lp + "self_attn.k_proj.weight"), fmt)
    wv = g.weight("wv", st.load(lp + "self_attn.v_proj.weight"), fmt)
    wo = g.weight("wo", st.load(lp + "self_attn.o_proj.weight"), fmt)
    gate: str | None = None
    if is_q35:
        # q_proj gives a query and an output gate per head.
        qg = g.linear(h, wq, fmt=fmt, out_dtype="bf16")
        qg = g.view(qg, (n_h, 2, hd))
        q = g.view(g.slice(qg, 1, 0, 1), (n_h, 1, hd))
        gate = g.view(g.slice(qg, 1, 1, 2), (1, n_h * hd))
        q_norm = g.const("q_norm", st.load(lp + "self_attn.q_norm.weight") + 1.0, "fp32")
        q = g.rmsnorm(q, q_norm, eps=eps, out_dtype="bf16")
    else:
        q = g.view(g.linear(h, wq, fmt=fmt, out_dtype="bf16"), (n_h, 1, hd))
    k = g.view(g.linear(h, wk, fmt=fmt, out_dtype="bf16"), (n_kv, 1, hd))
    if is_q35:
        k_norm = g.const("k_norm", st.load(lp + "self_attn.k_norm.weight") + 1.0, "fp32")
        k = g.rmsnorm(k, k_norm, eps=eps, out_dtype="bf16")
    v = g.view(g.linear(h, wv, fmt=fmt, out_dtype="bf16"), (n_kv, 1, hd))
    q = _rope_part(g, q, cos, sin, spec.rot_dim, hd)
    k = _rope_part(g, k, cos, sin, spec.rot_dim, hd)
    g.write_state_row(kc, k, axis=1)
    g.write_state_row(vc, v, axis=1)
    if live < max_ctx:
        kc, vc = g.slice(kc, 1, 0, live), g.slice(vc, 1, 0, live)
    attn = g.view(g.sdpa(q, kc, vc, attn_mask=mask, out_dtype="bf16"), (1, n_h * hd))
    if gate is not None:
        attn = g.alu("mul", attn, g.sigmoid(gate, out_dtype="fp32"), out_dtype="bf16")
    o = g.linear(attn, wo, fmt=fmt, out_dtype="bf16")
    x1 = g.alu("add", x, o, out_dtype="bf16")
    g.mark_output(_mlp_tail(g, x1, st, lp, off, eps, fmt))
    return g


def _build_gdn_layer(spec: _ModelSpec, st: SafetensorsStore, idx: int, fmt: str) -> IRGraph:
    """One Gated DeltaNet (linear attention) layer for one token, as in Qwen3.5.

    The recurrent state S (one [dv, dk] matrix per value head) decays by exp(-exp(A_log) * softplus(a + dt_bias)), then
    takes a delta-rule update: S += beta * (v - S k) k^T. The output is S q, normed, gated by silu(z).
    """
    lp, eps = f"{spec.prefix}layers.{idx}.", spec.rms_norm_eps
    nk, nv, dk, dv, ck = spec.lin_nk, spec.lin_nv, spec.lin_dk, spec.lin_dv, spec.conv_k
    k_dim, v_dim = nk * dk, nv * dv
    conv_dim = 2 * k_dim + v_dim
    g = IRGraph(f"layer_{idx}_gdn")
    x = g.input("x", (1, spec.hidden_size), "bf16")
    # The last ck - 1 inputs of the causal conv, and the recurrent state.
    conv_st = g.state("conv_st", np.zeros((ck - 1, conv_dim), np.float32), "bf16")
    rec_st = g.state("rec_st", np.zeros((nv, dv, dk), np.float32), "fp32")
    in_norm = g.const("in_norm", st.load(lp + "input_layernorm.weight") + 1.0, "fp32")
    h = g.rmsnorm(x, in_norm, eps=eps, out_dtype="bf16")

    def proj(name: str, key: str, w_fmt: str, out_dtype: str) -> str:
        w = g.weight(name, st.load(lp + "linear_attn." + key), w_fmt)
        return g.linear(h, w, fmt=w_fmt, out_dtype=out_dtype)

    qkv_raw = proj("wqkv", "in_proj_qkv.weight", fmt, "bf16")
    z = g.view(proj("wz", "in_proj_z.weight", fmt, "bf16"), (nv, dv))
    b = proj("wb", "in_proj_b.weight", "bf16", "fp32")
    a = proj("wa", "in_proj_a.weight", "bf16", "fp32")

    # Causal depthwise conv over the last ck inputs, then silu.
    cw = st.load(lp + "linear_attn.conv1d.weight")[:, 0, :]
    history = [g.slice(conv_st, 0, i, i + 1) for i in range(ck - 1)]
    acc = None
    for i, term_in in enumerate((*history, qkv_raw)):
        tap = g.const(f"cw{i}", cw[:, i].reshape(1, conv_dim), "fp32")
        prod = g.alu("mul", term_in, tap, out_dtype="fp32")
        acc = prod if acc is None else g.alu("add", acc, prod, out_dtype="fp32")
    assert acc is not None
    qkv = g.silu(acc, out_dtype="fp32")
    g.update_state(conv_st, g.cat([*history[1:], qkv_raw], axis=0))

    q = g.view(g.slice(qkv, 1, 0, k_dim), (nk, 1, dk))
    k = g.view(g.slice(qkv, 1, k_dim, 2 * k_dim), (nk, 1, dk))
    v = g.view(g.slice(qkv, 1, 2 * k_dim, conv_dim), (nv, dv, 1))
    if nv != nk:
        rep = nv // nk
        q = g.view(g.cat([g.view(q, (nk, 1, 1, dk))] * rep, axis=1), (nv, 1, dk))
        k = g.view(g.cat([g.view(k, (nk, 1, 1, dk))] * rep, axis=1), (nv, 1, dk))
    q = g.alu("mul", _l2norm(g, q), g.scalar(float(dk**-0.5), "fp32"), out_dtype="fp32")
    k = _l2norm(g, k)
    beta = g.view(g.sigmoid(b, out_dtype="fp32"), (nv, 1, 1))

    neg_a = -np.exp(st.load(lp + "linear_attn.A_log").astype(np.float64)).astype(np.float32)
    dt_b = st.load(lp + "linear_attn.dt_bias").astype(np.float32)
    neg_a_c = g.const("neg_a", neg_a.reshape(1, nv), "fp32")
    a_dt = g.alu("add", a, g.const("dt_b", dt_b.reshape(1, nv), "fp32"), out_dtype="fp32")
    log_decay = g.alu("mul", neg_a_c, g.softplus(a_dt, out_dtype="fp32"), out_dtype="fp32")
    decay = g.view(g.exp(log_decay, out_dtype="fp32"), (nv, 1, 1))
    s_dec = g.alu("mul", rec_st, decay, out_dtype="fp32")

    kv_mem = g.view(g.gemm(k, s_dec, transpose_b=True, out_dtype="fp32"), (nv, dv, 1))
    delta = g.alu("mul", g.alu("sub", v, kv_mem, out_dtype="fp32"), beta, out_dtype="fp32")
    s_new = g.alu("add", s_dec, g.alu("mul", delta, k, out_dtype="fp32"), out_dtype="fp32")
    g.update_state(rec_st, s_new)

    o = g.view(g.gemm(q, s_new, transpose_b=True, out_dtype="fp32"), (nv, dv))
    gnorm = g.const("gnorm", st.load(lp + "linear_attn.norm.weight"), "fp32")
    o_norm = g.rmsnorm(o, gnorm, eps=eps, out_dtype="fp32")
    o_gated = g.alu("mul", o_norm, g.silu(z, out_dtype="fp32"), out_dtype="bf16")
    o_gated = g.view(o_gated, (1, v_dim))
    wo = g.weight("wo", st.load(lp + "linear_attn.out_proj.weight"), fmt)
    out = g.linear(o_gated, wo, fmt=fmt, out_dtype="bf16")
    x1 = g.alu("add", x, out, out_dtype="bf16")
    g.mark_output(_mlp_tail(g, x1, st, lp, 1.0, eps, fmt))
    return g


def _build_head_graph(spec: _ModelSpec, st: SafetensorsStore, embed_w: np.ndarray, fmt: str) -> IRGraph:
    """Final norm and the output projection to logits."""
    g = IRGraph("lm_head")
    x = g.input("x", (1, spec.hidden_size), "bf16")
    off = 1.0 if spec.arch == "qwen3_5" else 0.0
    fnorm = g.const("fnorm", st.load(spec.prefix + "norm.weight") + off, "fp32")
    h = g.rmsnorm(x, fnorm, eps=spec.rms_norm_eps, out_dtype="bf16")
    lm_w = embed_w if spec.tie_word_embeddings or "lm_head.weight" not in st else st.load("lm_head.weight")
    g.mark_output(g.linear(h, g.weight("lm_head", lm_w, fmt), fmt=fmt, out_dtype="fp32"))
    return g


def _attn_lens(max_ctx: int) -> list[int]:
    """The context lengths that get an attention program: powers of two from 16 below max_ctx, then max_ctx."""
    return [2**k for k in range(4, max_ctx.bit_length()) if 2**k < max_ctx] + [max_ctx]


def default_head_fmt(fmt: str, head_fmt: str | None = None) -> str:
    """The output head's format: head_fmt if given, else fmt, except mx8 for mx4.

    An MX4 head costs SmolLM-135M much more accuracy than MX4 in the layers (see `velta accuracy`).
    """
    return head_fmt or ("mx8" if fmt == "mx4" else fmt)


def hf_hidden(
    model_dir: Path, ids: Sequence[int], fmt: str | None = None, head_fmt: str | None = None, window: int = 1024
) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """(final hidden states, output head weight) from fp32 Hugging Face transformers, and mean bits per linear weight.

    The logits are hidden @ head.T. ids run in windows of `window` tokens with no overlap, each with an empty context.
    With fmt, each linear weight takes its value after Velta quantizes it, as in load_model: fmt in the layers and
    default_head_fmt(fmt, head_fmt) in the untied output head. The GatedDeltaNet in_proj_a and in_proj_b stay bf16,
    as in _build_gdn_layer. Needs torch and transformers. Tested on SmolLM-135M and Qwen3.5-0.8B.
    """
    import torch
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True).eval()
    head = hf.get_output_embeddings()
    linears = [(name, m) for name, m in hf.named_modules() if isinstance(m, torch.nn.Linear) and m is not head]
    # _build_gdn_layer keeps the GatedDeltaNet decay and beta projections in bf16.
    bf16_names = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")
    fmts = {m: "bf16" if fmt and name.endswith(bf16_names) else fmt for name, m in linears}
    fmts[head] = None if fmt is None else default_head_fmt(fmt, head_fmt)
    bits = numel = 0
    with torch.no_grad():
        head.weight = torch.nn.Parameter(head.weight.clone())  # untie it from the embedding
        for mod, f in fmts.items():
            numel += mod.weight.numel()
            bits += mod.weight.numel() * (32 if f is None else BITS_PER_ELEM[f])
            if f is not None:
                for rows in mod.weight.detach().split(4096):  # in row blocks, to bound memory
                    rows.copy_(torch.from_numpy(dequantize(quantize(rows.numpy(), f))))
        starts = range(0, len(ids), window)
        hidden = [hf.base_model(torch.tensor([list(ids[s : s + window])])).last_hidden_state[0] for s in starts]
        return (torch.cat(hidden).numpy(), head.weight.detach().numpy()), bits / numel


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def accuracy_stats(ref: tuple, out: tuple, ids: Sequence[int], rows: int = 128) -> dict[str, float]:
    """Perplexity of ids under ref and under out, then top-1 agreement and mean KL(ref || out) over all positions.

    ref and out are (hidden, head) pairs from hf_hidden. The logits are made `rows` positions at a time.
    """
    nll = np.zeros(2)
    kl = top1 = 0.0
    nxt = np.asarray(ids[1:])
    for s in range(0, len(ids), rows):
        lp, lq = (_log_softmax(hidden[s : s + rows] @ head.T) for hidden, head in (ref, out))
        t = nxt[s : s + rows]
        nll -= [lg[np.arange(len(t)), t].sum() for lg in (lp, lq)]
        kl += (np.exp(lp) * (lp - lq)).sum()
        top1 += (lp.argmax(-1) == lq.argmax(-1)).sum()
    ref_ppl, ppl = np.exp(nll / (len(ids) - 1))
    return {"ref_ppl": float(ref_ppl), "ppl": float(ppl), "top1": float(top1 / len(ids)), "kl": float(kl / len(ids))}


GPTQ_SEQS, GPTQ_SEQ_LEN = 512, 512  # gptq_model calibrates on this many sequences of this many tokens


class _StopForward(Exception):
    pass


def gptq_model(model_dir: Path, text: str, out_dir: Path) -> int:
    """Copy model_dir to out_dir with each layer's linear weights rounded to MX4 by gptq_mx4. Returns their count.

    The inputs are the first GPTQ_SEQS * GPTQ_SEQ_LEN tokens of text, in fp32 Hugging Face transformers (on CUDA if
    there is a GPU). Layers are rounded in order, each on the inputs that the rounded layers before it produce.
    The embeddings, the output head and the bf16 GatedDeltaNet in_proj_a and in_proj_b keep their weights. out_dir
    gets the top-level files of model_dir; safetensors keep their tensor names and dtypes, with metadata
    {"format": "pt"}. With fmt="mx4", load_model and hf_hidden read the rounded weights unchanged.
    Tested on SmolLM-135M and Qwen3.5-0.8B.
    """
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from velta.quant import gptq_mx4

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = AutoTokenizer.from_pretrained(str(model_dir))(text)["input_ids"]
    if len(ids) < GPTQ_SEQS * GPTQ_SEQ_LEN:
        raise ValueError(f"the calibration text is {len(ids)} tokens, and GPTQ needs {GPTQ_SEQS * GPTQ_SEQ_LEN}")
    calib = torch.tensor(ids[: GPTQ_SEQS * GPTQ_SEQ_LEN], device=dev).view(GPTQ_SEQS, GPTQ_SEQ_LEN)
    hf = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True).to(dev)
    keep = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")  # bf16, as in _build_gdn_layer
    rounded: dict[str, torch.Tensor] = {}

    def stop(*_: object) -> None:
        raise _StopForward

    for i, layer in enumerate(hf.base_model.layers):
        lins = [(n, m) for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith(keep)]
        hs = {m: torch.zeros(m.in_features, m.in_features, device=dev) for _, m in lins}

        def acc(m: torch.nn.Module, inp: tuple, hs: dict = hs) -> None:
            x = inp[0].reshape(-1, m.in_features)
            hs[m] += x.T @ x

        hooks = [m.register_forward_pre_hook(acc) for _, m in lins] + [layer.register_forward_hook(stop)]
        with torch.no_grad():
            for batch in calib.split(16):
                with contextlib.suppress(_StopForward):
                    hf(batch)  # runs up to the end of this layer
        for hook in hooks:
            hook.remove()
        for name, m in lins:
            h = (hs.pop(m) / calib.numel()).double().cpu().numpy()
            q = torch.from_numpy(gptq_mx4(m.weight.detach().cpu().numpy(), h))
            m.weight.data.copy_(q)
            rounded[f"layers.{i}.{name}.weight"] = q
    del hf
    prefix = _prefix(SafetensorsStore.open(model_dir))
    todo = {prefix + k: v for k, v in rounded.items()}
    tmp = out_dir.with_name(out_dir.name + ".tmp")  # renamed to out_dir once complete
    tmp.mkdir(parents=True)
    try:
        for f in filter(Path.is_file, model_dir.iterdir()):
            if f.suffix != ".safetensors":
                shutil.copy(f, tmp / f.name)
                continue
            tensors = load_file(f)
            for key in tensors.keys() & todo.keys():
                q = todo.pop(key).to(tensors[key].dtype)
                if not torch.equal(q.float(), rounded[key.removeprefix(prefix)]):
                    raise ValueError(f"{key}: {q.dtype} cannot hold the MX4 values")
                tensors[key] = q
            save_file(tensors, str(tmp / f.name), metadata={"format": "pt"})
        if todo:
            raise ValueError(f"no tensor {next(iter(todo))} in {model_dir}")
    except BaseException:  # including Ctrl-C
        shutil.rmtree(tmp)
        raise
    tmp.rename(out_dir)
    return len(rounded)


def _agg_exec(results: list[ExecResult]) -> ExecResult:
    """One ExecResult for a token: counts add up, rates are cycle-weighted means."""
    cycles = sum(r.cycles for r in results)
    eff_bw = (sum(r.eff_dram_bw_gbs * r.cycles for r in results) / cycles) if cycles else 0.0
    rd_bursts = sum(r.axi_bursts for r in results)
    wr_bursts = sum(r.axi_wr_bursts for r in results)
    rd_beats = sum(r.axi_avg_beats * r.axi_bursts for r in results)
    wr_beats = sum(r.axi_wr_avg_beats * r.axi_wr_bursts for r in results)
    return ExecResult(
        tag=results[0].tag if results else "", cycles=cycles, insts=sum(r.insts for r in results),
        overlap_cycles=sum(r.overlap_cycles for r in results), bank_conflicts=sum(r.bank_conflicts for r in results),
        eff_dram_bw_gbs=eff_bw, axi_bursts=rd_bursts, axi_avg_beats=(rd_beats / rd_bursts) if rd_bursts else 0.0,
        axi_wr_bursts=wr_bursts, axi_wr_avg_beats=(wr_beats / wr_bursts) if wr_bursts else 0.0,
    )


class VeltaModel:
    """Compiled autoregressive LLM executing on a shared-DRAM VeltaBackend."""

    def __init__(
        self, model_id: str, model_dir: Path, spec: _ModelSpec, fmts: tuple[str, str], max_ctx: int,
        embed_weight: np.ndarray, layers: list[tuple[str, CompiledGraph, dict[int, CompiledGraph]]],
        head: CompiledGraph | None, backend: VeltaBackend, dram_top: int,
    ) -> None:
        self.model_id = model_id
        self.model_dir = model_dir
        self.spec = spec
        self.arch = spec.arch
        self.fmt, self.head_fmt = fmts
        self.max_ctx = max_ctx
        self.hidden_size = spec.hidden_size
        self.vocab_size = spec.vocab_size
        self.num_layers = spec.num_layers
        self.eos_token_ids = spec.eos_token_ids
        self.embed_weight = embed_weight
        # Per layer: its type, its program, and the programs for shorter contexts, by length.
        self.layers = layers
        self.attn_lens = _attn_lens(max_ctx)
        self.head = head
        self.backend = backend
        self.cfg = backend.cfg
        self.dram_top = dram_top
        self.pos = 0
        positions = np.arange(max_ctx, dtype=np.float64)
        dims = np.arange(0, spec.rot_dim, 2, dtype=np.float64)
        freqs = np.outer(positions, 1.0 / (spec.rope_theta ** (dims / spec.rot_dim)))
        self._cos = np.cos(freqs).astype(np.float32)
        self._sin = np.sin(freqs).astype(np.float32)
        for _, cg, _ in self.layers:
            cg.load_into(self.backend)
        if self.head is not None:
            self.head.load_into(self.backend)

    @property
    def bank_proof_verified(self) -> bool:
        head_ok = self.head is None or self.head.bank_proof.verified
        progs = [p for _, cg, short in self.layers for p in (cg, *short.values())]
        return all(p.bank_proof.verified for p in progs) and head_ok

    def reset(self) -> None:
        self.pos = 0
        for _, cg, _ in self.layers:
            cg.reset_states(self.backend)

    def step(self, token_id: int) -> tuple[np.ndarray, ExecResult]:
        """Run one token at the next position. Returns (logits or hidden state, ExecResult)."""
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError(f"token_id must be an int, got {type(token_id).__name__}")
        tid = int(token_id)
        if not (0 <= tid < self.vocab_size):
            raise IndexError(f"token_id {tid} out of range [0, {self.vocab_size})")
        if self.pos >= self.max_ctx:
            raise IndexError(f"Sequence length exceeded max_ctx={self.max_ctx}")
        x = self.embed_weight[tid : tid + 1]
        cos = self._cos[self.pos].reshape(1, 1, -1)
        sin = self._sin[self.pos].reshape(1, 1, -1)
        # Attend to positions 0..pos only, with the shortest program that holds them.
        live = next(n for n in self.attn_lens if n > self.pos)
        mask = np.full((1, 1, live), -1e9, dtype=np.float32)
        mask[0, 0, : self.pos + 1] = 0.0
        results: list[ExecResult] = []
        for ltype, cg, short in self.layers:
            if ltype == "full_attention":
                cg = short.get(live, cg)
                cg.set_pos(self.pos)
                inputs = {"x": x, "cos": cos, "sin": sin, "mask": mask}
            elif ltype == "linear_attention":
                inputs = {"x": x}
            else:
                raise ValueError(f"Unsupported layer_type {ltype!r}")
            outs, r = cg.execute(self.backend, inputs, dram_top=self.dram_top)
            x = outs[cg.plan.qgraph.outputs[0]]
            results.append(r)
        if self.head is not None:
            outs, r = self.head.execute(self.backend, {"x": x}, dram_top=self.dram_top)
            results.append(r)
            out_arr = outs[self.head.plan.qgraph.outputs[0]].reshape(-1)
        else:
            out_arr = x.reshape(-1)
        self.pos += 1
        return out_arr, _agg_exec(results)

    def generate(
        self, prompt_ids: Sequence[int], max_new_tokens: int = 8
    ) -> tuple[list[int], list[ExecResult]]:
        """Greedy decoding from position 0. Returns (new tokens, ExecResult per step)."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if self.head is None:
            raise RuntimeError("generate() requires compute_logits=True")
        self.reset()
        step_results: list[ExecResult] = []
        logits = np.empty(0, dtype=np.float32)
        generated: list[int] = []
        for tid in prompt_ids:
            logits, r = self.step(int(tid))
            step_results.append(r)
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(logits))
            generated.append(nxt)
            if nxt in self.eos_token_ids:
                break
            if len(generated) >= max_new_tokens or self.pos >= self.max_ctx:
                break
            logits, r = self.step(nxt)
            step_results.append(r)
        return generated, step_results


def load_model(
    model_id: str | Path, *, fmt: str = "mx8", backend: VeltaBackend | None = None, cfg: TileConfig | None = None,
    max_ctx: int = 128, n_layers: int | None = None, compute_logits: bool = True, dram_mb: int | None = None,
    head_fmt: str | None = None,
) -> VeltaModel:
    """Load a cached Hugging Face safetensors model and compile all layers onto a single VeltaBackend.

    head_fmt is the output head's weight format. By default it is fmt, except mx8 when fmt is mx4.
    """
    head_fmt = default_head_fmt(fmt, head_fmt)
    if max_ctx <= 0:
        raise ValueError(f"max_ctx must be positive, got {max_ctx}")
    bad_dram_mb = isinstance(dram_mb, bool) or not isinstance(dram_mb, int) or dram_mb <= 0
    if dram_mb is not None and bad_dram_mb:
        raise ValueError(f"dram_mb must be a positive int, got {dram_mb!r}")
    if backend is not None and cfg is not None:
        check_backend_cfg(cfg, backend)
    model_dir = resolve_model_path(model_id)
    assert model_dir is not None
    st = SafetensorsStore.open(model_dir)
    spec = _parse_spec(model_dir, st, n_layers)
    eff_cfg = backend.cfg if backend is not None else (cfg or RTL_EXACT_CFG)
    embed_w = st.load(spec.prefix + "embed_tokens.weight")
    # Programs share DRAM, so each starts where the last one's data ends.
    layers: list[tuple[str, CompiledGraph, dict[int, CompiledGraph]]] = []
    cursor = 0
    max_prog = 0
    for i, ltype in enumerate(spec.layer_types):
        if ltype == "full_attention":
            g = _build_attn_layer(spec, st, i, fmt, max_ctx)
        elif ltype == "linear_attention":
            g = _build_gdn_layer(spec, st, i, fmt)
        else:
            raise ValueError(f"Unsupported layer_type {ltype!r}")
        cg = compile_graph(g, cfg=eff_cfg, dram_base=cursor)
        short = {}
        if ltype == "full_attention":
            for n in _attn_lens(max_ctx)[:-1]:
                short[n] = compile_graph(_build_attn_layer(spec, st, i, fmt, max_ctx, n), cfg=eff_cfg, share=cg)
        layers.append((ltype, cg, short))
        cursor = align(cg.dram_used)
        max_prog = max(max_prog, *(len(p.program) for p in (cg, *short.values())))
    head = None
    if compute_logits:
        head_graph = _build_head_graph(spec, st, embed_w, head_fmt)
        head = compile_graph(head_graph, cfg=eff_cfg, dram_base=cursor)
        cursor = align(head.dram_used)
        max_prog = max(max_prog, len(head.program))
    # The backend puts each program above the data, so leave room for the biggest one.
    need_bytes = align(cursor) + max_prog
    need_mb = math.ceil((need_bytes + 4 * _MB) / _MB)
    if backend is None:
        if dram_mb is not None and dram_mb * _MB < need_bytes:
            raise MemoryError(f"Requested dram_mb={dram_mb} MB < required {need_bytes / _MB:.1f} MB for {model_id}")
        backend = SimBackend(dram_mb=dram_mb or need_mb, cfg=eff_cfg)
    else:
        backend_bytes = getattr(backend, "dram_size", None)
        if backend_bytes is not None and backend_bytes < need_bytes:
            raise MemoryError(
                f"Backend DRAM ({backend_bytes / _MB:.1f} MB) < required {need_bytes / _MB:.1f} MB for {model_id}"
            )
    return VeltaModel(str(model_id), model_dir, spec, (fmt, head_fmt), max_ctx, embed_w, layers, head, backend, cursor)
