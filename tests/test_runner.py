"""End-to-end tests for Velta autoregressive runner, zero-recompile KV-cache, and `velta run` CLI."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import subprocess
import sys
import numpy as np

from velta.compiler import compile_graph
from velta.ir import CANONICAL_OPS, IRGraph
from velta.isa import ISA_VERSION
from velta.runner import load_model
from velta.runtime import SimBackend
from velta.sim import RTL_EXACT_CFG
from velta.weights import resolve_model_path


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / d) if d > 0 else 1.0


def test_zero_recompile_kv_cache_and_shared_dram() -> None:
    """Verify write_state_row/set_pos zero-recompile KV-cache, softplus accuracy, and multi-graph shared DRAM."""
    assert len(CANONICAL_OPS) == 10 and ISA_VERSION == "v0.2"
    rng = np.random.default_rng(7)

    # 1. Softplus numerical stability and accuracy over [-50, 50]
    gs = IRGraph("softplus_check")
    xs = gs.input("x", (1, 16), "fp32")
    ys = gs.softplus(xs, out_dtype="fp32")
    gs.mark_output(ys)
    cgs = compile_graph(gs, cfg=RTL_EXACT_CFG)
    assert cgs.bank_proof.verified
    vals = np.array([[-50.0, -10.0, -3.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0]], dtype=np.float32)
    ref_sp = np.where(vals > 20.0, vals, np.log1p(np.exp(np.minimum(vals, 20.0)))).astype(np.float32)
    be = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    out_sp, res_sp = cgs.execute(be, {"x": vals})
    assert res_sp.bank_conflicts == 0 and float(np.max(np.abs(out_sp[ys] - ref_sp))) < 2e-5

    # 2. Zero-recompile pos-stepped KV-cache attention + peer graph on shared DRAM
    n_h, n_kv, max_ctx, hd = 4, 2, 8, 16
    g = IRGraph("kv_step")
    q_in = g.input("q", (n_h, 1, hd), "bf16")
    k_in = g.input("k", (n_kv, 1, hd), "bf16")
    v_in = g.input("v", (n_kv, 1, hd), "bf16")
    mask = g.input("mask", (1, 1, max_ctx), "fp32")
    kc = g.state("kc", np.zeros((n_kv, max_ctx, hd), dtype=np.float32), dtype="bf16")
    vc = g.state("vc", np.zeros((n_kv, max_ctx, hd), dtype=np.float32), dtype="bf16")
    g.write_state_row(kc, k_in, axis=1)
    g.write_state_row(vc, v_in, axis=1)
    attn = g.sdpa(q_in, kc, vc, attn_mask=mask, out_dtype="fp32")
    g.mark_output(attn)

    cg1 = compile_graph(g, cfg=RTL_EXACT_CFG, dram_base=0)
    assert cg1.bank_proof.verified and len(cg1.pos_patches) == 2 * n_kv

    # Peer graph at non-overlapping dram_base on the SAME backend
    g2 = IRGraph("peer_scale")
    px = g2.input("x", (1, hd), "fp32")
    pw = g2.const("w", np.full((1, hd), 2.5, dtype=np.float32), "fp32")
    py = g2.alu("mul", px, pw, out_dtype="fp32")
    g2.mark_output(py)
    base2 = ((cg1.dram_used + 63) // 64) * 64
    cg2 = compile_graph(g2, cfg=RTL_EXACT_CFG, dram_base=base2)
    dram_top = ((cg2.dram_used + 63) // 64) * 64

    be2 = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    assert cg1.load_into(be2) is True
    assert cg2.load_into(be2) is True

    k_hist, v_hist = [], []
    for pos in range(4):
        qn = rng.standard_normal((n_h, 1, hd)).astype(np.float32) * 0.3
        kn = rng.standard_normal((n_kv, 1, hd)).astype(np.float32) * 0.3
        vn = rng.standard_normal((n_kv, 1, hd)).astype(np.float32) * 0.3
        k_hist.append(kn); v_hist.append(vn)
        m = np.full((1, 1, max_ctx), -1e9, dtype=np.float32)
        m[0, 0, : pos + 1] = 0.0
        cg1.set_pos(pos)
        outs1, r1 = cg1.execute(be2, {"q": qn, "k": kn, "v": vn, "mask": m}, dram_top=dram_top)
        assert r1.bank_conflicts == 0
        # Interleave peer graph execution — neither graph reloads!
        p_in = rng.standard_normal((1, hd)).astype(np.float32)
        outs2, r2 = cg2.execute(be2, {"x": p_in}, dram_top=dram_top)
        assert r2.bank_conflicts == 0 and np.allclose(outs2[py], p_in * 2.5, atol=1e-5)
        assert cg1.load_into(be2) is False and cg2.load_into(be2) is False

        # NumPy reference SDPA over 0..pos
        k_ref = np.repeat(np.concatenate(k_hist, axis=1), n_h // n_kv, axis=0)
        v_ref = np.repeat(np.concatenate(v_hist, axis=1), n_h // n_kv, axis=0)
        sc = (qn @ np.swapaxes(k_ref, -1, -2)) / math.sqrt(hd)
        pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
        pr /= pr.sum(axis=-1, keepdims=True)
        assert _cos(outs1[attn], pr @ v_ref) > 0.999

    # Bounds & reset checks
    for bad_pos, exc in ((-1, ValueError), (True, ValueError), (max_ctx, IndexError)):
        try:
            cg1.set_pos(bad_pos)  # type: ignore[arg-type]
        except exc:
            pass
        else:
            raise AssertionError(f"Expected {exc.__name__} for pos={bad_pos!r}")
    cg1.reset_states(be2)
    assert cg1.pos == 0 and np.all(cg1.read_states(be2)["kc"] == 0.0)


def test_smollm_135m_full_model_decode() -> None:
    """Real 30-layer SmolLM-135M MX8 multi-token decode accuracy vs PyTorch FP32 (pure-NumPy safe)."""
    path = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if path is None:
        return
    vm = load_model("HuggingFaceTB/SmolLM-135M", fmt="mx8", max_ctx=64)
    assert vm.num_layers == 30 and vm.bank_proof_verified
    # "The capital of France is" -> [504, 3575, 282, 4649, 314], next token 7042 (' Paris')
    pids = [504, 3575, 282, 4649, 314]
    vm.reset()
    v_logits, step_res = [], []
    for tid in pids:
        lg, r = vm.step(tid)
        assert r.bank_conflicts == 0
        v_logits.append(lg); step_res.append(r)
    assert int(np.argmax(v_logits[-1])) == 7042
    gen, gres = vm.generate(pids, max_new_tokens=4)
    assert gen[0] == 7042 and len(gen) == 4 and all(r.bank_conflicts == 0 for r in gres)

    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None:
        import torch
        from transformers import AutoModelForCausalLM
        pt = AutoModelForCausalLM.from_pretrained(str(vm.model_dir), dtype=torch.float32, local_files_only=True).eval()
        with torch.no_grad():
            pt_logits = pt(torch.tensor([pids])).logits[0].numpy()
        assert int(np.argmax(v_logits[-1])) == int(np.argmax(pt_logits[-1]))
        assert _cos(v_logits[-1], pt_logits[-1]) > 0.99
        assert sum(int(np.argmax(v)) == int(np.argmax(p)) for v, p in zip(v_logits, pt_logits)) >= 4


def test_qwen35_08b_full_model_decode() -> None:
    """Real 24-layer Qwen3.5-0.8B (18 GatedDeltaNet + 6 Full Attn) MX8 multi-token decode vs PyTorch FP32."""
    path = resolve_model_path("Qwen/Qwen3.5-0.8B", missing_ok=True)
    if path is None:
        return
    vm = load_model("Qwen/Qwen3.5-0.8B", fmt="mx8", max_ctx=64)
    assert vm.num_layers == 24 and vm.bank_proof_verified
    # "The capital of France is" -> [760, 6511, 314, 9338, 369], next token 11751 (' Paris')
    pids = [760, 6511, 314, 9338, 369]
    vm.reset()
    v_logits = []
    for tid in pids:
        lg, r = vm.step(tid)
        assert r.bank_conflicts == 0
        v_logits.append(lg)
    assert int(np.argmax(v_logits[-1])) == 11751

    has_q35 = False
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None:
        try:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as m
            has_q35 = True
        except ImportError:
            has_q35 = False
    if has_q35:
        import torch
        from transformers import Qwen3_5ForConditionalGeneration
        m.chunk_gated_delta_rule = None
        m.fused_recurrent_gated_delta_rule = None
        m.causal_conv1d_fn = None
        m.causal_conv1d_update = None
        m.FusedRMSNormGated = None
        pt = Qwen3_5ForConditionalGeneration.from_pretrained(str(vm.model_dir), dtype=torch.float32, local_files_only=True).eval()
        with torch.no_grad():
            pt_logits = pt(input_ids=torch.tensor([pids])).logits[0].numpy()
        for i, (vl, pl) in enumerate(zip(v_logits, pt_logits)):
            assert int(np.argmax(vl)) == int(np.argmax(pl)), f"Qwen3.5 top1 mismatch at pos={i}"
            assert _cos(vl, pl) > 0.99, f"Qwen3.5 cos={_cos(vl, pl):.4f} at pos={i}"


def test_cli_velta_run_smoke() -> None:
    """Smoke-test `python3 -m velta run` CLI in pure-NumPy --token-ids mode on SmolLM-135M."""
    if resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is None:
        return
    out = subprocess.check_output(
        [sys.executable, "-m", "velta", "run", "HuggingFaceTB/SmolLM-135M", "--token-ids", "504,3575,282,4649,314", "--max-tokens", "4", "--fmt", "mx8"],
        text=True,
    )
    assert "[sim]" in out and "tok/s" in out and "GB/s" in out
    assert "bank_proof=True" in out and "bank_conflicts=0" in out and "7042" in out
    assert "tok/s simulated" in out and "cfg: RTL_EXACT_CFG 250 MHz 3.2 GB/s" in out


def test_cli_velta_run_cfg_option() -> None:
    """`velta run --cfg` selects the timing config and prints it next to the result."""
    from velta.__main__ import RUN_CFGS, _cfg_label, main as cli_main
    from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG

    assert RUN_CFGS["rtl"][1] is RTL_EXACT_CFG
    assert RUN_CFGS["kintex7"][1] is KINTEX7_480T_CFG
    assert RUN_CFGS["edge"][1] is EDGE_LPDDR5X_CFG
    assert _cfg_label(RTL_EXACT_CFG) == "RTL_EXACT_CFG 250 MHz 3.2 GB/s"
    assert _cfg_label(KINTEX7_480T_CFG) == "KINTEX7_480T_CFG (idealized) 200 MHz 12.8 GB/s"
    assert _cfg_label(EDGE_LPDDR5X_CFG) == (
        "EDGE_LPDDR5X_CFG (hypothetical, idealized) 1000 MHz 68 GB/s"
    )
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            cli_main(["run", "x", "--cfg", "asic"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("Expected argparse to reject --cfg asic")

    if resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is None:
        return
    cycles = {}
    for key in RUN_CFGS:
        out = subprocess.check_output(
            [
                sys.executable, "-m", "velta", "run", "HuggingFaceTB/SmolLM-135M",
                "--token-ids", "504", "--max-tokens", "1", "--layers", "1", "--cfg", key,
            ],
            text=True,
        )
        assert f"cfg: {_cfg_label(RUN_CFGS[key][1])}" in out
        assert "tok/s simulated" in out and "bank_conflicts=0" in out
        cycles[key] = out.split(" cyc/tok")[0].rsplit("| ", 1)[1]
    assert len(set(cycles.values())) == 3, cycles




def test_adversarial_war_and_validation() -> None:
    """Regression tests for WAR read-before-write on write_state_row, dram_mb/dram_size validation, and bool token_id."""
    # 1. WAR read-before-write: r0 reads pre-write (1.0), write_state_row updates row, r2 reads post-write (9.0)
    g = IRGraph("war_row_write")
    x_in = g.input("x_in", (2, 1, 8), "fp32")
    st = g.state("st", np.ones((2, 4, 8), dtype=np.float32), dtype="fp32")
    r0 = g.alu("add", st, g.scalar(0.0, "fp32"), out_dtype="fp32")
    g.write_state_row(st, x_in, axis=1)
    r2 = g.alu("add", st, g.scalar(0.0, "fp32"), out_dtype="fp32")
    g.mark_output(r0, r2)

    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg.set_pos(2)
    outs, res = cg.execute(be, {"x_in": np.full((2, 1, 8), 9.0, dtype=np.float32)})
    assert res.bank_conflicts == 0
    assert np.allclose(outs[r0], 1.0, atol=1e-6), f"WAR violated: r0 saw {outs[r0][:, 2, 0]}"
    assert np.allclose(outs[r2][:, 2, :], 9.0, atol=1e-6) and np.allclose(outs[r2][:, 0, :], 1.0, atol=1e-6)
    cg.reset_states(be)
    assert cg.pos == 0

    # Unconditional reset_states pos=0 even when pos_patches is empty
    g0 = IRGraph("no_row_write")
    x0 = g0.input("x", (1, 8), "fp32")
    g0.mark_output(g0.alu("neg", x0, out_dtype="fp32"))
    cg0 = compile_graph(g0, cfg=RTL_EXACT_CFG)
    cg0.set_pos(3)
    cg0.reset_states(be)
    assert cg0.pos == 0

    # 2. dram_mb / undersized backend / bool token_id validation
    if resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is not None:
        for bad_mb in (-10, 0, True):
            try:
                load_model("HuggingFaceTB/SmolLM-135M", n_layers=1, compute_logits=False, dram_mb=bad_mb)  # type: ignore[arg-type]
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for dram_mb={bad_mb!r}")
        try:
            load_model("HuggingFaceTB/SmolLM-135M", fmt="mx8", n_layers=1, compute_logits=False, dram_mb=1)
        except MemoryError:
            pass
        else:
            raise AssertionError("Expected MemoryError for undersized dram_mb=1")
        try:
            load_model("HuggingFaceTB/SmolLM-135M", fmt="mx8", n_layers=1, compute_logits=False, backend=SimBackend(dram_mb=1, cfg=RTL_EXACT_CFG))
        except MemoryError:
            pass
        else:
            raise AssertionError("Expected MemoryError for undersized explicit backend")
        vm = load_model("HuggingFaceTB/SmolLM-135M", fmt="mx8", n_layers=1, compute_logits=False, max_ctx=16)
        try:
            vm.step(True)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError("Expected TypeError for bool token_id")


TESTS = [
    test_zero_recompile_kv_cache_and_shared_dram,
    test_smollm_135m_full_model_decode,
    test_qwen35_08b_full_model_decode,
    test_cli_velta_run_smoke,
    test_cli_velta_run_cfg_option,
    test_adversarial_war_and_validation,
]
