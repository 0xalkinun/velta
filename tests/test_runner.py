"""LLM runner: position-patched KV cache, shared DRAM, and real model decode."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from helpers import QWEN35, SMOLLM, align64, cosine
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.runner import _parse_spec, accuracy_stats, default_head_fmt, hf_logits, load_model
from velta.runtime import SimBackend
from velta.sim import KINTEX7_480T_CFG, RTL_EXACT_CFG
from velta.weights import resolve_model_path


def test_softplus_is_stable_from_minus_50_to_50() -> None:
    g = IRGraph("softplus_check")
    x = g.input("x", (1, 16), "fp32")
    y = g.softplus(x, out_dtype="fp32")
    g.mark_output(y)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    vals = np.array(
        [[-50.0, -10.0, -3.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0]], dtype=np.float32
    )
    ref = np.where(vals > 20.0, vals, np.log1p(np.exp(np.minimum(vals, 20.0)))).astype(np.float32)
    outs, res = cg.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": vals})
    assert res.bank_conflicts == 0
    assert float(np.max(np.abs(outs[y] - ref))) < 2e-5


# ---------------------------------------------------------------------------
# KV cache stepped by set_pos, sharing DRAM with a second program
# ---------------------------------------------------------------------------

N_HEADS, N_KV, MAX_CTX, HEAD_DIM = 4, 2, 8, 16


def _kv_step_graph(live: int = MAX_CTX, v_first: bool = False) -> tuple[IRGraph, str]:
    """One attention step: write a row of a MAX_CTX-slot KV cache, then attend to its first `live` slots.

    v_first declares the V cache before the K cache.
    """
    g = IRGraph("kv_step")
    q = g.input("q", (N_HEADS, 1, HEAD_DIM), "bf16")
    k = g.input("k", (N_KV, 1, HEAD_DIM), "bf16")
    v = g.input("v", (N_KV, 1, HEAD_DIM), "bf16")
    mask = g.input("mask", (1, 1, live), "fp32")
    zeros = np.zeros((N_KV, MAX_CTX, HEAD_DIM), dtype=np.float32)
    caches = {nm: g.state(nm, zeros, dtype="bf16") for nm in (("vc", "kc") if v_first else ("kc", "vc"))}
    k_cache, v_cache = caches["kc"], caches["vc"]
    g.write_state_row(k_cache, k, axis=1)
    g.write_state_row(v_cache, v, axis=1)
    if live < MAX_CTX:
        k_cache, v_cache = g.slice(k_cache, 1, 0, live), g.slice(v_cache, 1, 0, live)
    attn = g.sdpa(q, k_cache, v_cache, attn_mask=mask, out_dtype="fp32")
    g.mark_output(attn)
    return g, attn


def _scale_graph(w: float) -> tuple[IRGraph, str]:
    g = IRGraph("peer_scale")
    x = g.input("x", (1, HEAD_DIM), "fp32")
    y = g.alu("mul", x, g.const("w", np.full((1, HEAD_DIM), w, dtype=np.float32), "fp32"), out_dtype="fp32")
    g.mark_output(y)
    return g, y


def _attn_ref(q: np.ndarray, k_hist: list[np.ndarray], v_hist: list[np.ndarray]) -> np.ndarray:
    k_ref = np.repeat(np.concatenate(k_hist, axis=1), N_HEADS // N_KV, axis=0)
    v_ref = np.repeat(np.concatenate(v_hist, axis=1), N_HEADS // N_KV, axis=0)
    scores = (q @ np.swapaxes(k_ref, -1, -2)) / math.sqrt(HEAD_DIM)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return probs / probs.sum(axis=-1, keepdims=True) @ v_ref


@pytest.fixture
def kv_programs():
    """A KV-cache attention step and an unrelated peer program at disjoint DRAM."""
    g, attn = _kv_step_graph()
    kv = compile_graph(g, cfg=RTL_EXACT_CFG, dram_base=0)
    g2, py = _scale_graph(2.5)
    peer = compile_graph(g2, cfg=RTL_EXACT_CFG, dram_base=align64(kv.dram_used))
    return kv, attn, peer, py


def test_kv_program_has_a_patch_per_cache_row_write(kv_programs) -> None:
    kv, _, _, _ = kv_programs
    assert kv.bank_proof.verified
    assert len(kv.pos_patches) == 2 * N_KV


def test_kv_cache_steps_without_reload_or_recompile(kv_programs) -> None:
    kv, attn, peer, py = kv_programs
    rng = np.random.default_rng(7)
    dram_top = align64(peer.dram_used)
    backend = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    assert kv.load_into(backend) is True
    assert peer.load_into(backend) is True

    k_hist, v_hist = [], []
    for pos in range(4):
        q_in = rng.standard_normal((N_HEADS, 1, HEAD_DIM)).astype(np.float32) * 0.3
        k_in = rng.standard_normal((N_KV, 1, HEAD_DIM)).astype(np.float32) * 0.3
        v_in = rng.standard_normal((N_KV, 1, HEAD_DIM)).astype(np.float32) * 0.3
        k_hist.append(k_in)
        v_hist.append(v_in)
        mask = np.full((1, 1, MAX_CTX), -1e9, dtype=np.float32)
        mask[0, 0, : pos + 1] = 0.0
        kv.set_pos(pos)
        inputs = {"q": q_in, "k": k_in, "v": v_in, "mask": mask}
        outs, res = kv.execute(backend, inputs, dram_top=dram_top)
        assert res.bank_conflicts == 0

        # Run the peer program in between; neither program may reload.
        p_in = rng.standard_normal((1, HEAD_DIM)).astype(np.float32)
        peer_outs, peer_res = peer.execute(backend, {"x": p_in}, dram_top=dram_top)
        assert peer_res.bank_conflicts == 0
        assert np.allclose(peer_outs[py], p_in * 2.5, atol=1e-5)
        assert kv.load_into(backend) is False
        assert peer.load_into(backend) is False

        assert cosine(outs[attn], _attn_ref(q_in, k_hist, v_hist)) > 0.999


def test_short_program_runs_on_the_full_programs_kv_cache() -> None:
    full = compile_graph(_kv_step_graph()[0], cfg=RTL_EXACT_CFG)
    short_graph, attn = _kv_step_graph(live=4)
    short = compile_graph(short_graph, cfg=RTL_EXACT_CFG, share=full)
    assert short.owner is full
    assert short.dram_base == full.dram_base and short.dram_used == full.dram_used
    backend = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    rng = np.random.default_rng(3)
    k_hist, v_hist, cycles = [], [], []
    for pos, cg in enumerate([full, short, short]):
        q_in = rng.standard_normal((N_HEADS, 1, HEAD_DIM)).astype(np.float32) * 0.3
        k_hist.append(rng.standard_normal((N_KV, 1, HEAD_DIM)).astype(np.float32) * 0.3)
        v_hist.append(rng.standard_normal((N_KV, 1, HEAD_DIM)).astype(np.float32) * 0.3)
        mask = np.full((1, 1, MAX_CTX if cg is full else 4), -1e9, dtype=np.float32)
        mask[0, 0, : pos + 1] = 0.0
        cg.set_pos(pos)
        outs, res = cg.execute(backend, {"q": q_in, "k": k_hist[-1], "v": v_hist[-1], "mask": mask})
        cycles.append(res.cycles)
        # Neither program reloads the weights or resets the cache.
        assert full.load_into(backend) is False and short.load_into(backend) is False
    assert cosine(outs[attn], _attn_ref(q_in, k_hist, v_hist)) > 0.999
    assert cycles[2] < cycles[0]


def test_share_rejects_a_graph_with_other_data() -> None:
    owner = compile_graph(_scale_graph(2.5)[0], cfg=RTL_EXACT_CFG)
    with pytest.raises(ValueError, match="differs from 'peer_scale'"):
        compile_graph(_scale_graph(3.0)[0], cfg=RTL_EXACT_CFG, share=owner)


def test_share_rejects_states_in_another_order() -> None:
    """Both caches start as zeros, so only the names show that K and V would swap addresses."""
    full = compile_graph(_kv_step_graph()[0], cfg=RTL_EXACT_CFG)
    with pytest.raises(ValueError, match="differs from 'kv_step'"):
        compile_graph(_kv_step_graph(live=4, v_first=True)[0], cfg=RTL_EXACT_CFG, share=full)


def test_share_rejects_a_graph_that_needs_more_dram() -> None:
    owner = compile_graph(_scale_graph(2.5)[0], cfg=RTL_EXACT_CFG)
    g, _ = _scale_graph(2.5)
    z = g.input("z", (64, HEAD_DIM), "fp32")
    g.mark_output(g.alu("add", z, z, out_dtype="fp32"))
    with pytest.raises(ValueError, match="needs more DRAM"):
        compile_graph(g, cfg=RTL_EXACT_CFG, share=owner)


def test_share_rejects_dram_base() -> None:
    owner = compile_graph(_scale_graph(2.5)[0], cfg=RTL_EXACT_CFG)
    with pytest.raises(ValueError, match="dram_base or share"):
        compile_graph(_scale_graph(2.5)[0], cfg=RTL_EXACT_CFG, share=owner, dram_base=4096)


def test_sharing_program_checks_the_backend_config() -> None:
    """The peer is compiled for another config than its owner, so only its own check catches the backend."""
    owner = compile_graph(_scale_graph(2.5)[0], cfg=KINTEX7_480T_CFG)
    peer = compile_graph(_scale_graph(2.5)[0], cfg=RTL_EXACT_CFG, share=owner)
    backend = SimBackend(dram_mb=16, cfg=KINTEX7_480T_CFG)
    with pytest.raises(ValueError, match="differs from compiled config"):
        peer.load_into(backend)
    with pytest.raises(ValueError, match="differs from compiled config"):
        peer.execute(backend, {"x": np.ones((1, HEAD_DIM), dtype=np.float32)})


@pytest.mark.parametrize(
    ("bad_pos", "exc"), [(-1, ValueError), (True, ValueError), (MAX_CTX, IndexError)],
    ids=["negative", "bool", "max-ctx"],
)
def test_set_pos_rejects_bad_position(kv_programs, bad_pos, exc) -> None:
    kv, _, _, _ = kv_programs
    with pytest.raises(exc):
        kv.set_pos(bad_pos)


def test_reset_states_clears_cache_and_position(kv_programs) -> None:
    kv, _, _, _ = kv_programs
    backend = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    ones = np.ones((N_KV, 1, HEAD_DIM), dtype=np.float32)
    inputs = {
        "q": np.ones((N_HEADS, 1, HEAD_DIM), dtype=np.float32),
        "k": ones,
        "v": ones,
        "mask": np.zeros((1, 1, MAX_CTX), dtype=np.float32),
    }
    kv.set_pos(3)
    kv.execute(backend, inputs)
    assert np.any(kv.read_states(backend)["kc"] != 0.0)
    kv.reset_states(backend)
    assert kv.pos == 0
    assert np.all(kv.read_states(backend)["kc"] == 0.0)


def test_state_row_write_happens_after_earlier_reads() -> None:
    # r0 reads the state before write_state_row and must see the old value (1.0);
    # r2 reads it after and must see the new row (9.0).
    g = IRGraph("war_row_write")
    x = g.input("x_in", (2, 1, 8), "fp32")
    state = g.state("st", np.ones((2, 4, 8), dtype=np.float32), dtype="fp32")
    r0 = g.alu("add", state, g.scalar(0.0, "fp32"), out_dtype="fp32")
    g.write_state_row(state, x, axis=1)
    r2 = g.alu("add", state, g.scalar(0.0, "fp32"), out_dtype="fp32")
    g.mark_output(r0, r2)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    backend = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg.set_pos(2)
    outs, res = cg.execute(backend, {"x_in": np.full((2, 1, 8), 9.0, dtype=np.float32)})
    assert res.bank_conflicts == 0
    assert np.allclose(outs[r0], 1.0, atol=1e-6)
    assert np.allclose(outs[r2][:, 2, :], 9.0, atol=1e-6)
    assert np.allclose(outs[r2][:, 0, :], 1.0, atol=1e-6)
    cg.reset_states(backend)
    assert cg.pos == 0


def test_reset_states_resets_position_without_row_writes() -> None:
    g = IRGraph("no_row_write")
    x = g.input("x", (1, 8), "fp32")
    g.mark_output(g.alu("neg", x, out_dtype="fp32"))
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    cg.set_pos(3)
    cg.reset_states(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG))
    assert cg.pos == 0


# ---------------------------------------------------------------------------
# load_model argument checks (one layer of SmolLM-135M)
# ---------------------------------------------------------------------------

ONE_LAYER = {"n_layers": 1, "compute_logits": False}


@pytest.mark.hf(SMOLLM)
@pytest.mark.parametrize("dram_mb", [-10, 0, True])
def test_load_model_rejects_bad_dram_mb(dram_mb) -> None:
    with pytest.raises(ValueError):
        load_model(SMOLLM, dram_mb=dram_mb, **ONE_LAYER)


@pytest.mark.hf(SMOLLM)
def test_load_model_rejects_too_little_dram() -> None:
    with pytest.raises(MemoryError):
        load_model(SMOLLM, fmt="mx8", dram_mb=1, **ONE_LAYER)


@pytest.mark.hf(SMOLLM)
def test_load_model_rejects_too_small_backend() -> None:
    backend = SimBackend(dram_mb=1, cfg=RTL_EXACT_CFG)
    with pytest.raises(MemoryError):
        load_model(SMOLLM, fmt="mx8", backend=backend, **ONE_LAYER)


def test_load_model_rejects_cfg_that_differs_from_backend() -> None:
    backend = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    with pytest.raises(ValueError, match="'Velta-RTL-AXI4'.*'Velta-Kintex7-480T'"):
        load_model(SMOLLM, backend=backend, cfg=KINTEX7_480T_CFG, **ONE_LAYER)


@pytest.mark.hf(SMOLLM)
def test_load_model_defaults_to_rtl_exact_cfg() -> None:
    model = load_model(SMOLLM, fmt="mx8", max_ctx=16, **ONE_LAYER)
    assert model.cfg is RTL_EXACT_CFG
    assert model.backend.cfg is RTL_EXACT_CFG


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3", "mistral", "qwen3_5_text"])
def test_parse_spec_rejects_untested_model_types(tmp_path: Path, model_type: str) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    with pytest.raises(ValueError, match="Velta runs llama"):
        _parse_spec(tmp_path, None, None)


def test_default_head_fmt_is_mx8_for_mx4() -> None:
    assert default_head_fmt("mx4") == "mx8"
    assert default_head_fmt("mx4", "mx4") == "mx4"
    assert default_head_fmt("mx8") == "mx8"
    assert default_head_fmt("bf16") == "bf16"


@pytest.mark.hf(SMOLLM)
@pytest.mark.parametrize(("head_fmt", "expected"), [(None, "mx8"), ("mx4", "mx4")])
def test_mx4_model_head_format(head_fmt, expected) -> None:
    model = load_model(SMOLLM, fmt="mx4", head_fmt=head_fmt, max_ctx=16, n_layers=1)
    assert model.head_fmt == expected
    assert set(model.head.plan.qgraph.linear_fmts.values()) == {expected}
    assert set(model.layers[0][1].plan.qgraph.linear_fmts.values()) == {"mx4"}


@pytest.mark.hf(SMOLLM)
def test_attention_cycles_follow_the_position_not_max_ctx() -> None:
    cycles = []
    for max_ctx, lens in ((64, [16, 32, 64]), (1024, [16, 32, 64, 128, 256, 512, 1024])):
        model = load_model(SMOLLM, fmt="mx8", max_ctx=max_ctx, **ONE_LAYER)
        assert model.attn_lens == lens
        assert sorted(model.layers[0][2]) == lens[:-1]
        cycles.append([model.step(504)[1].cycles for _ in range(17)])
    assert cycles[0] == cycles[1]
    # Positions 0 to 15 run the 16-slot program, and position 16 the 32-slot one.
    assert len(set(cycles[0][:16])) == 1 and cycles[0][16] > cycles[0][15]


@pytest.mark.hf(SMOLLM)
def test_step_rejects_bool_token_id() -> None:
    model = load_model(SMOLLM, fmt="mx8", max_ctx=16, **ONE_LAYER)
    with pytest.raises(TypeError):
        model.step(True)


# ---------------------------------------------------------------------------
# Full models on the prompt "The capital of France is"
# ---------------------------------------------------------------------------

SMOLLM_PROMPT = [504, 3575, 282, 4649, 314]
SMOLLM_PARIS = 7042
QWEN35_PROMPT = [760, 6511, 314, 9338, 369]
QWEN35_PARIS = 11751


def _decode_prompt(model, prompt: list[int]) -> tuple[list[np.ndarray], list]:
    model.reset()
    logits, results = [], []
    for token in prompt:
        step_logits, res = model.step(token)
        logits.append(step_logits)
        results.append(res)
    return logits, results


@pytest.fixture(scope="module")
def smollm_mx8():
    model = load_model(SMOLLM, fmt="mx8", max_ctx=64)
    logits, results = _decode_prompt(model, SMOLLM_PROMPT)
    return model, logits, results


@pytest.mark.slow
@pytest.mark.hf(SMOLLM)
def test_smollm_loads_30_layers(smollm_mx8) -> None:
    model, _, _ = smollm_mx8
    assert model.num_layers == 30
    assert model.bank_proof_verified


@pytest.mark.slow
@pytest.mark.hf(SMOLLM)
def test_smollm_mx8_predicts_paris(smollm_mx8) -> None:
    _, logits, results = smollm_mx8
    assert all(res.bank_conflicts == 0 for res in results)
    assert int(np.argmax(logits[-1])) == SMOLLM_PARIS


@pytest.mark.slow
@pytest.mark.hf(SMOLLM)
def test_smollm_mx8_generate_starts_with_paris(smollm_mx8) -> None:
    model, _, _ = smollm_mx8
    generated, results = model.generate(SMOLLM_PROMPT, max_new_tokens=4)
    assert generated[0] == SMOLLM_PARIS
    assert len(generated) == 4
    assert all(res.bank_conflicts == 0 for res in results)


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(SMOLLM)
def test_smollm_mx8_matches_transformers(smollm_mx8) -> None:
    transformers = pytest.importorskip("transformers")
    import torch

    model, logits, _ = smollm_mx8
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        str(model.model_dir), dtype=torch.float32, local_files_only=True
    ).eval()
    with torch.no_grad():
        hf_logits = hf_model(torch.tensor([SMOLLM_PROMPT])).logits[0].numpy()
    assert int(np.argmax(logits[-1])) == int(np.argmax(hf_logits[-1]))
    assert cosine(logits[-1], hf_logits[-1]) > 0.99
    top1_matches = sum(int(np.argmax(v)) == int(np.argmax(h)) for v, h in zip(logits, hf_logits))
    assert top1_matches >= 4


# ---------------------------------------------------------------------------
# Accuracy on a 519-token text (tests/accuracy_text.json), against fp32 transformers
# ---------------------------------------------------------------------------

TEXT_IDS = json.loads((Path(__file__).parent / "accuracy_text.json").read_text(encoding="utf-8"))["ids"]


def test_accuracy_files_hold_the_same_text():
    texts = [
        json.loads((Path(__file__).parent / f).read_text(encoding="utf-8"))["text"]
        for f in ("accuracy_text.json", "accuracy_text_qwen.json")
    ]
    assert texts[0] == texts[1]


@pytest.fixture(scope="module")
def fp32_text_logits() -> np.ndarray:
    pytest.importorskip("transformers")
    return hf_logits(resolve_model_path(SMOLLM), TEXT_IDS)[0]


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(SMOLLM)
@pytest.mark.parametrize(
    ("fmt", "head_fmt", "bits", "max_ppl_ratio", "min_top1", "max_kl"),
    [
        # Top-1 bounds sit about 3 points below the values in the README, 1.5 to 3 standard errors on 519 tokens.
        ("mx8", None, 8.25, 1.02, 0.93, 0.01),
        ("mx4", None, 5.09, 1.35, 0.74, 0.26),
        ("mx4", "mx4", 4.25, 1.95, 0.49, 0.70),
    ],
)
def test_smollm_accuracy_on_text(fp32_text_logits, fmt, head_fmt, bits, max_ppl_ratio, min_top1, max_kl) -> None:
    ref = fp32_text_logits
    logits, bits_per_weight = hf_logits(resolve_model_path(SMOLLM), TEXT_IDS, fmt, head_fmt)
    stats = accuracy_stats(ref, logits, TEXT_IDS)
    assert bits_per_weight == pytest.approx(bits, abs=0.005)
    assert stats["ppl"] <= max_ppl_ratio * accuracy_stats(ref, ref, TEXT_IDS)["ppl"]
    assert stats["top1"] >= min_top1
    assert stats["kl"] <= max_kl


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(QWEN35)
def test_qwen35_mx4_accuracy_on_text() -> None:
    """The same text in Qwen3.5 token ids (tests/accuracy_text_qwen.json), with MX4 layers and an MX8 head."""
    pytest.importorskip("transformers.models.qwen3_5", reason="this transformers version has no Qwen3.5 support")
    ids = json.loads((Path(__file__).parent / "accuracy_text_qwen.json").read_text(encoding="utf-8"))["ids"]
    model_dir = resolve_model_path(QWEN35)
    ref, _ = hf_logits(model_dir, ids)
    logits, bits_per_weight = hf_logits(model_dir, ids, "mx4")
    stats = accuracy_stats(ref, logits, ids)
    # 5.61, not 5.60: the GatedDeltaNet in_proj_a and in_proj_b stay bf16, as in load_model.
    assert bits_per_weight == pytest.approx(5.61, abs=0.005)
    # Bounds sit about 3 points of top-1 below the README values (ppl 11.61 vs 9.88, top-1 80.1%, KL 0.124).
    assert stats["ppl"] <= 1.22 * accuracy_stats(ref, ref, ids)["ppl"]
    assert stats["top1"] >= 0.77
    assert stats["kl"] <= 0.15


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(SMOLLM)
def test_smollm_simulator_matches_transformers_with_the_same_weights() -> None:
    """TileSim against fp32 transformers with Velta's MX8 weights, on the first 64 tokens of the text."""
    pytest.importorskip("transformers")
    ids = TEXT_IDS[:64]
    model = load_model(SMOLLM, fmt="mx8", max_ctx=64)
    sim = np.stack([model.step(t)[0] for t in ids])
    fast, _ = hf_logits(model.model_dir, ids, "mx8")
    assert np.mean([cosine(a, b) for a, b in zip(sim, fast)]) >= 0.999
    assert np.mean(sim.argmax(-1) == fast.argmax(-1)) >= 0.9


@pytest.fixture(scope="module")
def qwen35_mx8():
    model = load_model(QWEN35, fmt="mx8", max_ctx=64)
    logits, results = _decode_prompt(model, QWEN35_PROMPT)
    return model, logits, results


@pytest.mark.slow
@pytest.mark.hf(QWEN35)
def test_qwen35_loads_24_layers(qwen35_mx8) -> None:
    model, _, _ = qwen35_mx8
    assert model.num_layers == 24
    assert model.bank_proof_verified


@pytest.mark.slow
@pytest.mark.hf(QWEN35)
def test_qwen35_mx8_predicts_paris(qwen35_mx8) -> None:
    _, logits, results = qwen35_mx8
    assert all(res.bank_conflicts == 0 for res in results)
    assert int(np.argmax(logits[-1])) == QWEN35_PARIS


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(QWEN35)
def test_qwen35_mx8_matches_transformers(qwen35_mx8) -> None:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.qwen3_5", reason="this transformers version has no Qwen3.5 support")
    import torch

    model, logits, _ = qwen35_mx8
    hf_model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model.model_dir), dtype=torch.float32, local_files_only=True
    ).eval()
    with torch.no_grad():
        hf_logits = hf_model(input_ids=torch.tensor([QWEN35_PROMPT])).logits[0].numpy()
    for pos, (velta_row, hf_row) in enumerate(zip(logits, hf_logits)):
        assert int(np.argmax(velta_row)) == int(np.argmax(hf_row)), f"top-1 differs at {pos}"
        assert cosine(velta_row, hf_row) > 0.99, f"cosine too low at {pos}"
