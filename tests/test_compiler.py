"""Pure-NumPy compiler, 10-op IR, Belady SRAM, @velta.kernel, and SmolLM tests."""

from __future__ import annotations

import math
import numpy as np

from velta.compiler import compile_graph, verify_zero_bank_conflicts
from velta.ir import CANONICAL_OPS, IRGraph
from velta.isa import GemmFmt, dma_load, gemm, halt
from velta.kernel import kernel
from velta.quant import dequantize, quantize
from velta.runtime import SimBackend
from velta.sim import RTL_EXACT_CFG, TileConfig
from velta.weights import SafetensorsStore, resolve_model_path


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def _expect_exc(exc_type: type[BaseException], fn) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_ir_10_ops_and_multi_format_weights() -> None:
    assert CANONICAL_OPS == ("linear", "gemm", "alu", "sfu", "reduce", "gather", "view", "slice", "permute", "cat")
    assert len(CANONICAL_OPS) == 10
    rng = np.random.default_rng(10)
    g = IRGraph("multi_fmt")
    x = g.input("x", (2, 64), "bf16")
    w = g.weight("w", rng.standard_normal((64, 64)).astype(np.float32) * 0.1, fmt="mx4")
    # Same weight tensor used with mx4 and mx8 formats!
    y4 = g.linear(x, w, fmt="mx4", name="y4")
    y8 = g.linear(x, w, fmt="mx8", name="y8")
    z = g.alu("add", y4, y8)
    g.mark_output(y4, y8, z)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified and cg.bank_proof.conflicts == 0
    be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    xin = rng.standard_normal((2, 64)).astype(np.float32)
    outs, res = cg.execute(be, {"x": xin})
    assert res.bank_conflicts == 0
    ref = xin @ g.weights["w"].T
    assert _cos(outs[y4], ref) > 0.985
    assert _cos(outs[y8], ref) > 0.9995
    assert _cos(outs[z], 2.0 * ref) > 0.995
    # Validation checks
    _expect_exc(ValueError, lambda: g.view(x, (3, 64)))
    _expect_exc(ValueError, lambda: g.permute(x, (0, 0)))
    _expect_exc(ValueError, lambda: g.gather(w, x))  # x is bf16, not u32


def test_composable_helpers_accuracy() -> None:
    rng = np.random.default_rng(11)
    g = IRGraph("helpers")
    x = g.input("x", (2, 32), "fp32")
    w_norm = g.const("wn", rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32), "fp32")
    b_norm = g.const("bn", rng.uniform(-0.2, 0.2, size=(32,)).astype(np.float32), "fp32")
    o_exp = g.exp(x, out_dtype="fp32")
    o_sig = g.sigmoid(x, out_dtype="fp32")
    o_silu = g.silu(x, out_dtype="fp32")
    o_tanh = g.tanh(x, out_dtype="fp32")
    o_gelu = g.gelu(x, out_dtype="fp32")
    o_rms = g.rmsnorm(x, w_norm, eps=1e-5, out_dtype="fp32")
    o_ln = g.layernorm(x, w_norm, b_norm, eps=1e-5, out_dtype="fp32")
    o_sm = g.softmax(x, axis=-1, out_dtype="fp32")
    cos_c = g.const("rc", np.cos(np.linspace(0, 1, 16, dtype=np.float32)).reshape(1, 16), "fp32")
    sin_c = g.const("rs", np.sin(np.linspace(0, 1, 16, dtype=np.float32)).reshape(1, 16), "fp32")
    o_rope = g.rope(x, cos_c, sin_c, out_dtype="fp32")
    # GQA causal SDPA: Hq=4, Hkv=2, S=4, D=16
    q = g.input("q", (1, 4, 4, 16), "bf16")
    k = g.input("k", (1, 2, 4, 16), "bf16")
    v = g.input("v", (1, 2, 4, 16), "bf16")
    o_sdpa = g.sdpa(q, k, v, is_causal=True, out_dtype="fp32")
    # Non-last-axis reduce
    o_red0 = g.reduce("sum", x, axis=0, keepdim=False, out_dtype="fp32")
    g.mark_output(o_exp, o_sig, o_silu, o_tanh, o_gelu, o_rms, o_ln, o_sm, o_rope, o_sdpa, o_red0)
    assert all(nd.op in CANONICAL_OPS for nd in g.nodes)

    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    xin = rng.standard_normal((2, 32)).astype(np.float32) * 0.8
    qin = rng.standard_normal((1, 4, 4, 16)).astype(np.float32) * 0.5
    kin = rng.standard_normal((1, 2, 4, 16)).astype(np.float32) * 0.5
    vin = rng.standard_normal((1, 2, 4, 16)).astype(np.float32) * 0.5
    outs, res = cg.execute(be, {"x": xin, "q": qin, "k": kin, "v": vin})
    assert res.bank_conflicts == 0

    wn, bn = g.consts["wn"], g.consts["bn"]
    assert _cos(outs[o_exp], np.exp(xin)) > 0.99999
    assert _cos(outs[o_sig], 1.0 / (1.0 + np.exp(-xin))) > 0.99999
    assert _cos(outs[o_silu], xin / (1.0 + np.exp(-xin))) > 0.99999
    assert _cos(outs[o_tanh], np.tanh(xin)) > 0.99999
    gelu_ref = 0.5 * xin * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (xin + 0.044715 * xin**3)))
    assert _cos(outs[o_gelu], gelu_ref) > 0.99999
    rms_ref = xin / np.sqrt(np.mean(xin * xin, axis=-1, keepdims=True) + 1e-5) * wn
    assert _cos(outs[o_rms], rms_ref) > 0.99999
    xc = xin - np.mean(xin, axis=-1, keepdims=True)
    ln_ref = xc / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + 1e-5) * wn + bn
    assert _cos(outs[o_ln], ln_ref) > 0.99999
    ex = np.exp(xin - np.max(xin, axis=-1, keepdims=True))
    assert _cos(outs[o_sm], ex / np.sum(ex, axis=-1, keepdims=True)) > 0.99999
    c0, s0 = g.consts["rc"], g.consts["rs"]
    rope_ref = np.concatenate([xin[:, :16] * c0 - xin[:, 16:] * s0, xin[:, 16:] * c0 + xin[:, :16] * s0], axis=-1)
    assert _cos(outs[o_rope], rope_ref) > 0.99999
    # SDPA reference
    k_rep = np.repeat(kin, 2, axis=1)
    v_rep = np.repeat(vin, 2, axis=1)
    sc = (qin @ np.swapaxes(k_rep, -1, -2)) / math.sqrt(16)
    sc += np.triu(np.full((1, 1, 4, 4), -1e9, dtype=np.float32), k=1)
    pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
    pr /= pr.sum(axis=-1, keepdims=True)
    assert _cos(outs[o_sdpa], pr @ v_rep) > 0.999
    assert _cos(outs[o_red0], xin.sum(axis=0)) > 0.99999


def test_conv2d_variants() -> None:
    rng = np.random.default_rng(12)
    def np_conv2d(x, w, b, stride=(1, 1), padding=(0, 0), groups=1):
        B, Cin, H, W = x.shape
        Cout, Cg, Kh, Kw = w.shape
        sh, sw, ph, pw = stride[0], stride[1], padding[0], padding[1]
        xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        Ho, Wo = (H + 2 * ph - Kh) // sh + 1, (W + 2 * pw - Kw) // sw + 1
        out = np.zeros((B, Cout, Ho, Wo), dtype=np.float32)
        cog = Cout // groups
        for g_i in range(groups):
            for oc in range(cog):
                for oy in range(Ho):
                    for ox in range(Wo):
                        patch = xp[:, g_i * Cg : (g_i + 1) * Cg, oy * sh : oy * sh + Kh, ox * sw : ox * sw + Kw]
                        out[:, g_i * cog + oc, oy, ox] = np.sum(patch * w[g_i * cog + oc], axis=(1, 2, 3))
        return out + b.reshape(1, Cout, 1, 1)

    for label, cin, cout, kh, kw, stride, pad, groups in [
        ("std_strided_pad", 4, 8, 3, 3, (2, 2), (1, 1), 1),
        ("depthwise", 8, 8, 3, 3, (2, 1), (1, 1), 8),
        ("grouped", 8, 12, 3, 3, (1, 1), (1, 1), 4),
    ]:
        g = IRGraph(label)
        xin = rng.standard_normal((1, cin, 6, 6)).astype(np.float32)
        w = rng.standard_normal((cout, cin // groups, kh, kw)).astype(np.float32) * 0.2
        b = rng.standard_normal((cout,)).astype(np.float32) * 0.1
        x = g.input("x", xin.shape, "bf16")
        bc = g.const("b", b, "fp32")
        y = g.conv2d(x, w, bc, stride=stride, padding=pad, groups=groups, fmt="bf16", out_dtype="fp32")
        g.mark_output(y)
        cg = compile_graph(g, cfg=RTL_EXACT_CFG)
        assert cg.bank_proof.verified
        be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
        outs, res = cg.execute(be, {"x": xin})
        assert res.bank_conflicts == 0
        ref = np_conv2d(xin, w, b, stride=stride, padding=pad, groups=groups)
        assert _cos(outs[y], ref) > 0.999, f"{label} cos too low"


def test_belady_spilling_and_large_k_n_tiling() -> None:
    # 1. Force real Belady MIN spilling under tight 32 KB SRAM (4 KB / bank)
    tight_cfg = TileConfig(name="Velta-Tight-32KB", clock_ghz=0.25, dram_bw_gbs=4.0, sram_kb=32)
    rng = np.random.default_rng(13)
    g = IRGraph("belady_diamond")
    x = g.input("x", (4, 256), "fp32")  # 4 KB
    # Create 6 simultaneous live 4 KB branches exceeding 20 KB activation SRAM -> MUST spill!
    branches = []
    for i in range(6):
        c = g.const(f"c{i}", rng.uniform(0.5, 1.5, size=(1, 256)).astype(np.float32), "fp32")
        branches.append(g.alu("mul", x, c, out_dtype="fp32"))
    acc = branches[0]
    for br in branches[1:]:
        acc = g.alu("add", acc, br, out_dtype="fp32")
    g.mark_output(acc)
    cg = compile_graph(g, cfg=tight_cfg)
    assert cg.bank_proof.verified and cg.stats()["spills"] > 0 and cg.stats()["reloads"] > 0
    be = SimBackend(dram_mb=8, cfg=tight_cfg)
    xin = rng.standard_normal((4, 256)).astype(np.float32)
    outs, res = cg.execute(be, {"x": xin})
    assert res.bank_conflicts == 0
    ref = sum(xin * g.consts[f"c{i}"] for i in range(6))
    assert _cos(outs[acc], ref) > 0.99999

    # 2. Large K > 4095 (K=4224) + N-tiling linear with double-buffered weight overlap!
    g2 = IRGraph("large_kn_linear")
    x2 = g2.input("x", (2, 4224), "bf16")
    w2 = g2.weight("w", rng.standard_normal((256, 4224)).astype(np.float32) * 0.05, fmt="mx8")
    y2 = g2.linear(x2, w2, fmt="mx8", out_dtype="fp32")
    g2.mark_output(y2)
    cg2 = compile_graph(g2, cfg=RTL_EXACT_CFG)
    assert cg2.bank_proof.verified and cg2.bank_proof.overlap_pairs > 0
    be2 = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    x2_in = rng.standard_normal((2, 4224)).astype(np.float32)
    outs2, res2 = cg2.execute(be2, {"x": x2_in})
    assert res2.bank_conflicts == 0 and res2.overlap_cycles > 0
    assert _cos(outs2[y2], x2_in @ g2.weights["w"].T) > 0.999


def test_gather_stateful_and_resident_cache() -> None:
    rng = np.random.default_rng(14)
    g = IRGraph("gather_state")
    tbl = g.weight("emb", rng.standard_normal((32, 16)).astype(np.float32), fmt="bf16", dtype="bf16")
    idx = g.input("idx", (4,), "u32")
    st = g.state("acc", np.zeros((4, 16), dtype=np.float32), dtype="fp32")
    old_view = g.view(st, (4, 16))
    emb = g.gather(tbl, idx)
    nxt = g.alu("add", st, emb, out_dtype="fp32")
    g.update_state(st, nxt)
    g.mark_output(old_view, nxt)

    cg = compile_graph(g, cfg=RTL_EXACT_CFG, dram_base=0)
    assert cg.bank_proof.verified
    be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)

    # OOB gather index must fail BEFORE DRAM execution!
    _expect_exc(IndexError, lambda: cg.execute(be, {"idx": np.array([0, 1, 32, 3], dtype=np.int64)}))
    _expect_exc(IndexError, lambda: cg.execute(be, {"idx": np.array([-1, 1, 2, 3], dtype=np.int64)}))

    # Multi-step stateful execution + verify old_view wasn't clobbered by update_state!
    i0 = np.array([1, 5, 9, 13], dtype=np.uint32)
    i1 = np.array([2, 6, 10, 14], dtype=np.uint32)
    o0, r0 = cg.execute(be, {"idx": i0})
    assert r0.bank_conflicts == 0
    assert np.allclose(o0[old_view], 0.0, atol=1e-6)
    e0 = g.weights["emb"][i0]
    assert _cos(o0[nxt], e0) > 0.9999
    o1, r1 = cg.execute(be, {"idx": i1})
    assert r1.bank_conflicts == 0
    assert _cos(o1[old_view], e0) > 0.9999
    assert _cos(o1[nxt], e0 + g.weights["emb"][i1]) > 0.9999

    # Non-overlapping resident cache: load second graph at higher dram_base, first stays resident!
    g2 = IRGraph("peer")
    px = g2.input("x", (1, 16), "bf16")
    py = g2.alu("neg", px)
    g2.mark_output(py)
    cg2 = compile_graph(g2, cfg=RTL_EXACT_CFG, dram_base=((cg.dram_used + 63) // 64) * 64)
    assert cg2.load_into(be) is True
    assert cg.load_into(be) is False  # STILL resident (non-overlapping)!
    assert cg2.load_into(be) is False
    # External write_dram invalidates cache safely
    be.write_dram(cg2.dram_used, b"\x00" * 64)
    assert cg2.load_into(be) is True


def test_kernel_edsl_and_negative_bank_proof() -> None:
    # 1. Overlapped double-buffered MX4 SwiGLU kernel with @velta.kernel
    @kernel
    def mx4_swiglu_kernel(k, m=4, h=128, inter=128):
        x_a = k.arg("x", (m, h), "bf16")
        wg_a = k.arg("wg", (inter, h), "bf16", fmt="mx4")
        wu_a = k.arg("wu", (inter, h), "bf16", fmt="mx4")
        wd_a = k.arg("wd", (h, inter), "bf16", fmt="mx4")
        c_a = k.arg("consts", (4,), "fp32")  # [log2e, 1.0, -126.0, 126.0]
        y_a = k.arg("y", (m, h), "bf16", is_output=True)
        sx = k.sram((m, h), bank=0)
        sc = k.sram((4,), bank=0, dtype="fp32")
        sg = k.sram((m, inter), bank=1, dtype="fp32")
        su = k.sram((m, inter), bank=2, dtype="bf16")
        st = k.sram((m, inter), bank=3, dtype="fp32")
        sb = k.sram((m, inter), bank=6, dtype="bf16")
        sy = k.sram((m, h), bank=7, dtype="bf16")
        wp = k.sram(wg_a.nbytes, bank=4)
        wq = k.sram(wu_a.nbytes, bank=5)
        k.load(sx, x_a, slot=0)
        k.load(sc, c_a, slot=0)
        k.load(wp, wg_a, slot=0)
        k.wait_dma(1 << 0)
        # Overlap loading wu (bank 5) with gate GEMM (bank 4)!
        k.load(wq, wu_a, slot=1)
        k.gemm(sg, sx, wp, m, inter, h, fmt="mx4", out_fp32=True)
        k.wait_comp()
        k.wait_dma(1 << 1)
        # Overlap loading wd (bank 4) with up GEMM (bank 5) + SiLU!
        k.load(wp, wd_a, slot=0)
        k.gemm(su, sx, wq, m, inter, h, fmt="mx4")
        k.neg(st, sg, rows=m, cols=inter)
        k.mul(st, st, sc, rows=m, cols=inter, bcast="scalar")
        k.exp2(st, st, rows=m, cols=inter)
        k.add(st, st, sc.offset(4), rows=m, cols=inter, bcast="scalar")
        k.recip(st, st, rows=m, cols=inter)
        k.mul(st, sg, st, rows=m, cols=inter)
        k.mul(sb, st, su, rows=m, cols=inter)
        k.wait_dma(1 << 0)
        k.gemm(sy, sb, wp, m, h, inter, fmt="mx4")
        k.wait_comp()
        k.store(sy, y_a, slot=0)
        k.wait_dma(1 << 0)

    ck = mx4_swiglu_kernel()
    assert ck.bank_proof.verified and ck.bank_proof.conflicts == 0 and ck.bank_proof.overlap_pairs >= 2
    be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    rng = np.random.default_rng(15)
    x = rng.standard_normal((4, 128)).astype(np.float32)
    wg = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    wu = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    wd = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    consts = np.array([1.0 / math.log(2.0), 1.0, -126.0, 126.0], dtype=np.float32)
    outs, res = ck.run(be, x=x, wg=quantize(wg, "mx4"), wu=quantize(wu, "mx4"), wd=quantize(wd, "mx4"), consts=consts)
    assert res.bank_conflicts == 0 and res.overlap_cycles > 0
    g0 = x @ wg.T
    ref = ((g0 / (1.0 + np.exp(-g0))) * (x @ wu.T)) @ wd.T
    qg0 = x @ dequantize(quantize(wg, "mx4")).T
    qref = ((qg0 / (1.0 + np.exp(-qg0))) * (x @ dequantize(quantize(wu, "mx4")).T)) @ dequantize(quantize(wd, "mx4")).T
    assert _cos(outs["y"], qref) > 0.999 and _cos(outs["y"], ref) > 0.98

    # 2. Loop kernel test
    @kernel
    def loop_add_kernel(k):
        xa = k.arg("x", (1, 16), "fp32")
        ya = k.arg("y", (1, 16), "fp32", is_output=True)
        sx = k.sram((1, 16), bank=0, dtype="fp32")
        k.load(sx, xa, slot=0)
        k.wait_dma(1 << 0)
        with k.loop(3):
            k.add(sx, sx, sx, rows=1, cols=16)
        k.wait_comp()
        k.store(sx, ya, slot=0)
        k.wait_dma(1 << 0)

    lk = loop_add_kernel()
    assert lk.bank_proof.verified
    v = np.arange(1, 17, dtype=np.float32).reshape(1, 16)
    lout, lres = lk.run(be, x=v)
    assert lres.bank_conflicts == 0 and np.allclose(lout["y"], v * 8.0)

    # 3. Negative test: intentional same-bank DMA + GEMM conflict MUST fail static verification!
    bad_prog = [
        dma_load(0, 0, 1024, slot=0),
        gemm(0, 0, 2048, 4, 32, 32, GemmFmt.BF16),  # Same bank 0 while DMA slot 0 still active!
        halt(),
    ]
    bad_proof = verify_zero_bank_conflicts(bad_prog, RTL_EXACT_CFG)
    assert not bad_proof.verified and bad_proof.conflicts >= 1


def test_smollm_135m_layer_weights_compiled() -> None:
    path = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if path is None:
        return
    st = SafetensorsStore.open(path)
    p = "model.layers.0."
    w_n1 = st.load(p + "input_layernorm.weight")
    w_n2 = st.load(p + "post_attention_layernorm.weight")
    wq, wk, wv, wo = (st.load(p + f"self_attn.{k}_proj.weight") for k in ("q", "k", "v", "o"))
    wg, wu, wd = (st.load(p + f"mlp.{k}_proj.weight") for k in ("gate", "up", "down"))
    h, hq, hkv, hd = 576, 9, 3, 64
    xin = st.load("model.embed_tokens.weight")[[1, 504, 198, 281]][None, :, :].astype(np.float32)

    # NumPy FP32 golden reference for full SmolLM-135M Transformer layer 0
    def rms(a, w):
        return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-5) * w

    h1 = rms(xin, w_n1)
    q_r = (h1 @ wq.T).reshape(1, 4, hq, hd).transpose(0, 2, 1, 3)
    k_r = np.repeat((h1 @ wk.T).reshape(1, 4, hkv, hd).transpose(0, 2, 1, 3), hq // hkv, axis=1)
    v_r = np.repeat((h1 @ wv.T).reshape(1, 4, hkv, hd).transpose(0, 2, 1, 3), hq // hkv, axis=1)
    sc = (q_r @ np.swapaxes(k_r, -1, -2)) / math.sqrt(hd) + np.triu(np.full((1, 1, 4, 4), -1e9, dtype=np.float32), k=1)
    pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
    pr /= pr.sum(axis=-1, keepdims=True)
    ao = (pr @ v_r).transpose(0, 2, 1, 3).reshape(1, 4, h) @ wo.T
    res1 = xin + ao
    h2 = rms(res1, w_n2)
    g0 = h2 @ wg.T
    ref = res1 + ((g0 / (1.0 + np.exp(-g0))) * (h2 @ wu.T)) @ wd.T

    for label, fmt, ov, min_cos in (
        ("mx8", "mx8", None, 0.999),
        ("mx4_mixed", "mx4", {"wo": "mx8", "wd": "mx8"}, 0.99),
        ("mx4_pure", "mx4", None, 0.985),
    ):
        g = IRGraph(f"smollm_layer0_{label}")
        x = g.input("x", xin.shape, "bf16")
        x1 = g.rmsnorm(x, g.const("n1", w_n1, "fp32"), eps=1e-5, out_dtype="bf16")
        q = g.permute(g.view(g.linear(x1, g.weight("wq", wq, fmt)), (1, 4, hq, hd)), (0, 2, 1, 3))
        k = g.permute(g.view(g.linear(x1, g.weight("wk", wk, fmt)), (1, 4, hkv, hd)), (0, 2, 1, 3))
        v = g.permute(g.view(g.linear(x1, g.weight("wv", wv, fmt)), (1, 4, hkv, hd)), (0, 2, 1, 3))
        att = g.view(g.permute(g.sdpa(q, k, v, is_causal=True, out_dtype="bf16"), (0, 2, 1, 3)), (1, 4, h))
        r1 = g.alu("add", x, g.linear(att, g.weight("wo", wo, fmt)), out_dtype="bf16")
        x2 = g.rmsnorm(r1, g.const("n2", w_n2, "fp32"), eps=1e-5, out_dtype="bf16")
        mlp = g.swiglu(x2, g.weight("wg", wg, fmt), g.weight("wu", wu, fmt), g.weight("wd", wd, fmt), fmt=fmt)
        out = g.alu("add", r1, mlp, out_dtype="fp32")
        g.mark_output(out)
        cg = compile_graph(g, cfg=RTL_EXACT_CFG, fmt_overrides=ov)
        assert cg.bank_proof.verified and cg.bank_proof.conflicts == 0
        be = SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG)
        outs, res = cg.execute(be, {"x": xin})
        assert res.bank_conflicts == 0 and res.overlap_cycles > 0
        c = _cos(outs[out], ref)
        assert c > min_cos, f"SmolLM {label} cos={c:.6f} <= {min_cos}"



def test_adversarial_p0_p1_p2_compiler_regressions() -> None:
    from velta.isa import loop
    from velta.kernel import KernelBuilder

    rng = np.random.default_rng(42)

    # [P0-1] Dirty SRAM table & dirty SRAM indices feeding gather must stay live and flush cleanly
    g1 = IRGraph("p0_1_dirty_gather")
    t_in = g1.input("t", (8, 16), "fp32")
    i_in = g1.input("idx", (6,), "u32")
    tbl = g1.alu("add", t_in, g1.scalar(1.5, "fp32"), out_dtype="fp32")
    idx_sl = g1.slice(i_in, 0, 1, 5)
    out1 = g1.gather(tbl, idx_sl)
    g1.mark_output(out1)
    cg1 = compile_graph(g1, cfg=RTL_EXACT_CFG)
    assert cg1.bank_proof.verified
    be = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    t_arr = rng.standard_normal((8, 16)).astype(np.float32)
    i_arr = np.array([7, 2, 5, 0, 3, 6], dtype=np.uint32)
    o1, r1 = cg1.execute(be, {"t": t_arr, "idx": i_arr})
    assert r1.bank_conflicts == 0 and np.allclose(o1[out1], (t_arr + 1.5)[i_arr[1:5]], atol=1e-5)

    # [P0-2] Tight 32 KB SRAM: asymmetric BF16/FP32 sizes in wide ALU, sub_swap, and reduce
    tight = TileConfig(name="Velta-Tight-32KB", clock_ghz=0.25, dram_bw_gbs=4.0, sram_kb=32)
    g2 = IRGraph("p0_2_tight_alu_red")
    a2 = g2.input("a", (16, 512), "bf16")  # 16 KB > max_res -> DRAM-streamed
    b2 = g2.input("b", (1, 512), "bf16")
    y2_add = g2.alu("add", a2, b2, out_dtype="fp32")
    y2_sub = g2.alu("sub", g2.scalar(2.0, "bf16"), a2, out_dtype="fp32")
    y2_red = g2.reduce("sum", a2, axis=-1, keepdim=False, out_dtype="fp32")
    g2.mark_output(y2_add, y2_sub, y2_red)
    cg2 = compile_graph(g2, cfg=tight)
    assert cg2.bank_proof.verified
    be_t = SimBackend(dram_mb=16, cfg=tight)
    a2_np = rng.standard_normal((16, 512)).astype(np.float32)
    b2_np = rng.standard_normal((1, 512)).astype(np.float32)
    o2, r2 = cg2.execute(be_t, {"a": a2_np, "b": b2_np})
    assert r2.bank_conflicts == 0
    assert _cos(o2[y2_add], a2_np + b2_np) > 0.9999
    assert _cos(o2[y2_sub], 2.0 - a2_np) > 0.9999
    assert _cos(o2[y2_red], a2_np.sum(axis=-1)) > 0.9999

    # [P0-3] State-swap WAR hazard when states are DRAM-resident (oversized for tight 32KB SRAM)
    g3 = IRGraph("p0_3_state_swap")
    s0_init = np.arange(4096, dtype=np.float32).reshape(16, 256)
    s1_init = (np.arange(4096, dtype=np.float32) + 10000.0).reshape(16, 256)
    s0 = g3.state("s0", s0_init, "fp32")
    s1 = g3.state("s1", s1_init, "fp32")
    g3.update_state(s0, s1)
    g3.update_state(s1, s0)
    g3.mark_output(s0, s1)
    cg3 = compile_graph(g3, cfg=tight)
    assert cg3.bank_proof.verified
    o3, r3 = cg3.execute(be_t, {})
    assert r3.bank_conflicts == 0
    assert np.array_equal(o3[s0], s0_init) and np.array_equal(o3[s1], s1_init)
    st3 = cg3.read_states(be_t)
    assert np.array_equal(st3["s0"], s1_init) and np.array_equal(st3["s1"], s0_init)

    # [P0-4] Bit-exact 32-bit u32 & fp32 through DRAM/SRAM copy, slice, permute, cat (incl. 0x3F807F81 & 32641..32703)
    g4 = IRGraph("p0_4_bitexact_32b")
    u_in = g4.input("u", (2, 4), "u32")
    u_p = g4.permute(u_in, (1, 0))
    u_s = g4.slice(u_p, 0, 1, 3)
    u_c = g4.cat([u_s, u_s], axis=1)
    f_in = g4.input("f", (16, 256), "fp32")  # DRAM-streamed on tight 32 KB SRAM
    f_s = g4.slice(f_in, 1, 10, 20)
    g4.mark_output(u_c, f_s)
    cg4 = compile_graph(g4, cfg=tight)
    assert cg4.bank_proof.verified
    u_vals = np.array([[0x3F807F81, 32641, 32655, 32703], [0x7F800001, 0, 123456789, 0xFFFFFFFF]], dtype=np.uint32)
    f_vals = np.frombuffer(np.full(16 * 256, 0x3F807F81, dtype=np.uint32).tobytes(), dtype=np.float32).reshape(16, 256)
    o4, r4 = cg4.execute(be_t, {"u": u_vals, "f": f_vals})
    assert r4.bank_conflicts == 0
    u_ref = np.concatenate([u_vals.T[1:3], u_vals.T[1:3]], axis=1)
    assert np.array_equal(o4[u_c], u_ref)
    assert np.array_equal(o4[f_s].view(np.uint32), f_vals[:, 10:20].view(np.uint32))

    # [P1-5] Tight SRAM FP32-input linear + K=1 N=512 FP32-B gemm
    g5 = IRGraph("p1_5_fp32_tile")
    x5 = g5.input("x", (2, 512), "fp32")
    w5 = g5.weight("w", rng.standard_normal((64, 512)).astype(np.float32) * 0.1, fmt="mx8")
    y5_lin = g5.linear(x5, w5, fmt="mx8", out_dtype="fp32")
    ga5 = g5.input("ga", (2, 1), "bf16")
    gb5 = g5.input("gb", (1, 512), "fp32")
    y5_gemm = g5.gemm(ga5, gb5, transpose_b=False, out_dtype="fp32")
    g5.mark_output(y5_lin, y5_gemm)
    cg5 = compile_graph(g5, cfg=tight)
    assert cg5.bank_proof.verified
    x5_np, ga5_np, gb5_np = rng.standard_normal((2, 512)).astype(np.float32), rng.standard_normal((2, 1)).astype(np.float32), rng.standard_normal((1, 512)).astype(np.float32)
    o5, r5 = cg5.execute(be_t, {"x": x5_np, "ga": ga5_np, "gb": gb5_np})
    assert r5.bank_conflicts == 0
    assert _cos(o5[y5_lin], x5_np @ g5.weights["w"].T) > 0.999
    assert _cos(o5[y5_gemm], ga5_np @ gb5_np) > 0.999

    # [P1-6] Gather bounds through view() and slice() aliases (both const and input)
    g6c = IRGraph("p1_6_const_view")
    t6 = g6c.weight("t", np.zeros((4, 8), dtype=np.float32), fmt="bf16")
    ci6 = g6c.const("ci", np.array([[0, 4]], dtype=np.uint32), "u32")
    g6c.mark_output(g6c.gather(t6, g6c.view(ci6, (2,))))
    _expect_exc(IndexError, lambda: compile_graph(g6c, cfg=RTL_EXACT_CFG))

    g6i = IRGraph("p1_6_input_view")
    t6i = g6i.weight("t", np.ones((4, 8), dtype=np.float32), fmt="bf16")
    ii6 = g6i.input("idx", (2, 2), "u32")
    g6i.mark_output(g6i.gather(t6i, g6i.slice(g6i.view(ii6, (4,)), 0, 0, 2)))
    cg6i = compile_graph(g6i, cfg=RTL_EXACT_CFG)
    _expect_exc(IndexError, lambda: cg6i.execute(be, {"idx": np.array([[0, 1], [2, 9]], dtype=np.uint32)}))

    # [P1-7] Static verifier rejects empty program, missing HALT, forward LOOP, and >4 nested loops
    assert not verify_zero_bank_conflicts([], RTL_EXACT_CFG).verified
    assert not verify_zero_bank_conflicts([dma_load(0, 0, 64, slot=0)], RTL_EXACT_CFG).verified
    assert not verify_zero_bank_conflicts([loop(1, 2), halt()], RTL_EXACT_CFG).verified
    deep = [dma_load(0, 0, 0, slot=0), loop(0, 2), loop(0, 2), loop(0, 2), loop(0, 2), loop(0, 2), halt()]
    assert not verify_zero_bank_conflicts(deep, RTL_EXACT_CFG).verified

    # [P1-8] Invalid execute input must NOT clobber persistent state; unknown write_states raises KeyError
    g8 = IRGraph("p1_8_state_preserve")
    x8 = g8.input("x", (1, 8), "fp32")
    st8 = g8.state("s", np.zeros((1, 8), dtype=np.float32), "fp32")
    n8 = g8.alu("add", st8, x8, out_dtype="fp32")
    g8.update_state(st8, n8)
    g8.mark_output(n8)
    cg8 = compile_graph(g8, cfg=RTL_EXACT_CFG)
    be8 = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    cg8.execute(be8, {"x": np.ones((1, 8), dtype=np.float32)})
    _expect_exc(ValueError, lambda: cg8.execute(be8, {"x": np.ones((2, 4), dtype=np.float32)}))
    assert np.allclose(cg8.read_states(be8)["s"], 1.0)
    _expect_exc(KeyError, lambda: cg8.write_states(be8, {"nope": np.zeros((1, 8))}))

    # [P1-9] 3D causal SDPA + [P2-13] IR guards + [P2-14] KernelBuilder guards
    g9 = IRGraph("p1_9_3d_sdpa")
    q9 = g9.input("q", (2, 2, 16), "bf16")
    k9 = g9.input("k", (2, 4, 16), "bf16")
    v9 = g9.input("v", (2, 4, 16), "bf16")
    o9 = g9.sdpa(q9, k9, v9, is_causal=True, out_dtype="fp32")
    g9.mark_output(o9)
    cg9 = compile_graph(g9, cfg=RTL_EXACT_CFG)
    assert cg9.bank_proof.verified
    q9n, k9n, v9n = rng.standard_normal((2, 2, 16)).astype(np.float32), rng.standard_normal((2, 4, 16)).astype(np.float32), rng.standard_normal((2, 4, 16)).astype(np.float32)
    o9_out, r9 = cg9.execute(be8, {"q": q9n, "k": k9n, "v": v9n})
    assert r9.bank_conflicts == 0
    sc9 = (q9n @ np.swapaxes(k9n, -1, -2)) / math.sqrt(16) + np.triu(np.full((1, 2, 4), -1e9, dtype=np.float32), k=1)
    pr9 = np.exp(sc9 - sc9.max(axis=-1, keepdims=True))
    pr9 /= pr9.sum(axis=-1, keepdims=True)
    assert _cos(o9_out[o9], pr9 @ v9n) > 0.999

    _expect_exc(ValueError, lambda: g9.alu("neg", q9, out_dtype="u32"))
    _expect_exc(ValueError, lambda: g9.permute(q9, (0, 1, 5)))
    _expect_exc(ValueError, lambda: g9.conv2d(g9.input("img", (1, 2, 4, 4)), np.zeros((2, 2, 3, 3), dtype=np.float32), stride=(0, 1)))
    kb = KernelBuilder(RTL_EXACT_CFG)
    _expect_exc(ValueError, lambda: kb.arg("bad", (4,), dtype="int8"))
    _expect_exc(ValueError, lambda: kb.sram(0, bank=0))
    _expect_exc(MemoryError, lambda: kb.sram(RTL_EXACT_CFG.sram_bank_bytes + 64, bank=0))
    assert kb._bank_cursor[0] == 0  # cursor not mutated on failed OOB alloc!

TESTS = [
    test_ir_10_ops_and_multi_format_weights,
    test_composable_helpers_accuracy,
    test_conv2d_variants,
    test_belady_spilling_and_large_k_n_tiling,
    test_gather_stateful_and_resident_cache,
    test_kernel_edsl_and_negative_bank_proof,
    test_smollm_135m_layer_weights_compiled,
    test_adversarial_p0_p1_p2_compiler_regressions,
]
