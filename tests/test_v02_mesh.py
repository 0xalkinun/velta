"""End-to-end pure-NumPy tests for Velta v0.2 declarative Tensor-Parallel Compiler & MeshBackend."""

from __future__ import annotations

import math
import numpy as np

from velta import (
    IRGraph, RTL_EXACT_CFG, SimBackend, SimMeshBackend, compile_mesh,
)
from velta.weights import SafetensorsStore, resolve_model_path


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    return 1.0 if (na == 0.0 and nb == 0.0) else float(np.dot(af, bf) / (na * nb))


def _rope_tables(seq: int, hd: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    ang = np.arange(seq, dtype=np.float32)[:, None] * inv[None, :]
    return np.cos(ang).reshape(1, seq, hd // 2).astype(np.float32), np.sin(ang).reshape(1, seq, hd // 2).astype(np.float32)


def _load_smollm_block_weights() -> dict[str, np.ndarray]:
    path = resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True)
    if path is not None:
        st = SafetensorsStore.open(path)
        l0, l1 = "model.layers.0.", "model.layers.1."
        wk = np.concatenate([st.load(l0 + "self_attn.k_proj.weight"), st.load(l1 + "self_attn.k_proj.weight")[:64, :]], axis=0)
        wv = np.concatenate([st.load(l0 + "self_attn.v_proj.weight"), st.load(l1 + "self_attn.v_proj.weight")[:64, :]], axis=0)
        return {
            "in_norm": st.load(l0 + "input_layernorm.weight"),
            "post_norm": st.load(l0 + "post_attention_layernorm.weight"),
            "wq": st.load(l0 + "self_attn.q_proj.weight")[:512, :],
            "wk": wk,
            "wv": wv,
            "wo": st.load(l0 + "self_attn.o_proj.weight")[:, :512],
            "wg": st.load(l0 + "mlp.gate_proj.weight"),
            "wu": st.load(l0 + "mlp.up_proj.weight"),
            "wd": st.load(l0 + "mlp.down_proj.weight"),
        }
    rng = np.random.default_rng(135)
    return {
        "in_norm": np.ones((576,), np.float32),
        "post_norm": np.ones((576,), np.float32),
        "wq": (rng.standard_normal((512, 576)) * 0.04).astype(np.float32),
        "wk": (rng.standard_normal((256, 576)) * 0.04).astype(np.float32),
        "wv": (rng.standard_normal((256, 576)) * 0.04).astype(np.float32),
        "wo": (rng.standard_normal((576, 512)) * 0.04).astype(np.float32),
        "wg": (rng.standard_normal((1536, 576)) * 0.04).astype(np.float32),
        "wu": (rng.standard_normal((1536, 576)) * 0.04).astype(np.float32),
        "wd": (rng.standard_normal((576, 1536)) * 0.04).astype(np.float32),
    }


def build_smollm_swiglu_graph(w: dict[str, np.ndarray], *, seq: int = 1, fmt: str = "mx8") -> tuple[IRGraph, str, dict[str, str]]:
    g = IRGraph(f"smollm_swiglu_{fmt}_s{seq}")
    x = g.input("x", (seq, 576), "bf16")
    wg, wu, wd = g.weight("wg", w["wg"], fmt), g.weight("wu", w["wu"], fmt), g.weight("wd", w["wd"], fmt)
    y = g.swiglu(x, wg, wu, wd, fmt=fmt, out_dtype="bf16")
    g.mark_output(y)
    return g, y, {"wg": "col", "wu": "col", "wd": "row"}


def build_smollm_transformer_block(w: dict[str, np.ndarray], *, seq: int = 4, fmt: str = "mx4") -> tuple[IRGraph, str, dict[str, str]]:
    n_h, n_kv, hd = 8, 4, 64
    g = IRGraph(f"smollm_block_{fmt}_s{seq}")
    x = g.input("x", (seq, 576), "bf16")
    cos_t, sin_t = _rope_tables(seq, hd)
    cos = g.const("rope_cos", cos_t, "fp32")
    sin = g.const("rope_sin", sin_t, "fp32")
    h1 = g.rmsnorm(x, g.const("in_norm", w["in_norm"], "fp32"), eps=1e-5, out_dtype="bf16")
    wq = g.weight("wq", w["wq"], fmt)
    wk = g.weight("wk", w["wk"], fmt)
    wv = g.weight("wv", w["wv"], fmt)
    wo = g.weight("wo", w["wo"], fmt)
    q = g.rope(g.permute(g.view(g.linear(h1, wq, fmt=fmt, out_dtype="bf16"), (seq, n_h, hd)), (1, 0, 2)), cos, sin, out_dtype="bf16")
    k = g.rope(g.permute(g.view(g.linear(h1, wk, fmt=fmt, out_dtype="bf16"), (seq, n_kv, hd)), (1, 0, 2)), cos, sin, out_dtype="bf16")
    v = g.permute(g.view(g.linear(h1, wv, fmt=fmt, out_dtype="bf16"), (seq, n_kv, hd)), (1, 0, 2))
    attn = g.view(g.permute(g.sdpa(q, k, v, is_causal=True, out_dtype="bf16"), (1, 0, 2)), (seq, n_h * hd))
    x1 = g.alu("add", x, g.linear(attn, wo, fmt=fmt, out_dtype="bf16"), out_dtype="bf16")
    h2 = g.rmsnorm(x1, g.const("post_norm", w["post_norm"], "fp32"), eps=1e-5, out_dtype="bf16")
    wg, wu, wd = g.weight("wg", w["wg"], fmt), g.weight("wu", w["wu"], fmt), g.weight("wd", w["wd"], fmt)
    y = g.alu("add", x1, g.swiglu(h2, wg, wu, wd, fmt=fmt, out_dtype="bf16"), out_dtype="bf16")
    g.mark_output(y)
    shard = {"wq": "col", "wk": "col", "wv": "col", "wo": "row", "wg": "col", "wu": "col", "wd": "row"}
    return g, y, shard


def test_mesh_smollm_swiglu_1x_2x_4x() -> None:
    w = _load_smollm_block_weights()
    x_in = (np.random.default_rng(7).standard_normal((1, 576)) * 0.5).astype(np.float32)
    # Exact FP32 reference SwiGLU
    gate_ref = x_in @ w["wg"].T
    silu_ref = gate_ref / (1.0 + np.exp(-gate_ref))
    y_fp32 = (silu_ref * (x_in @ w["wu"].T)) @ w["wd"].T

    for fmt, min_fp32_cos in (("mx8", 0.999), ("mx4", 0.97)):
        g, y, shard = build_smollm_swiglu_graph(w, seq=1, fmt=fmt)
        cm1 = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
        assert cm1.bank_proof_verified and cm1.num_allreduces == 0
        o1, r1 = cm1.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": x_in})
        o1_m, r1_m = cm1.execute(SimMeshBackend(1, dram_mb=16, cfg=RTL_EXACT_CFG), {"x": x_in})
        assert np.array_equal(o1[y].view(np.uint32), o1_m[y].view(np.uint32))
        assert r1.bank_conflicts == 0 and r1_m.bank_conflicts == 0

        for nt in (2, 4):
            cm = compile_mesh(g, nt, shard, cfg=RTL_EXACT_CFG)
            assert cm.bank_proof_verified and cm.num_allreduces == 1 and cm.n_tiles == nt
            om, rm = cm.execute(SimMeshBackend(nt, dram_mb=16, cfg=RTL_EXACT_CFG), {"x": x_in})
            assert rm.tag == f"[sim-mesh-{nt}x]" and rm.bank_conflicts == 0 and rm.noc_cycles == 576 * (4 * nt - 1) + 1
            assert rm.cycles < r1.cycles, f"Expected {nt}x cycles {rm.cycles} < 1x {r1.cycles}"
            cos_1x = _cosine(o1[y], om[y])
            cos_ref = _cosine(y_fp32, om[y])
            assert cos_1x > 0.9999, f"SwiGLU {fmt} {nt}x cos vs 1x = {cos_1x:.6f}"
            assert cos_ref > min_fp32_cos, f"SwiGLU {fmt} {nt}x cos vs FP32 = {cos_ref:.6f}"


def test_mesh_smollm_transformer_block_1x_2x_4x() -> None:
    w = _load_smollm_block_weights()
    seq = 4
    x_in = (np.random.default_rng(19).standard_normal((seq, 576)) * 0.4).astype(np.float32)
    g, y, shard = build_smollm_transformer_block(w, seq=seq, fmt="mx4")

    cm1 = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    assert cm1.bank_proof_verified and cm1.num_allreduces == 0
    o1, r1 = cm1.execute(SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert r1.bank_conflicts == 0

    for nt in (2, 4):
        cm = compile_mesh(g, nt, shard, cfg=RTL_EXACT_CFG)
        assert cm.bank_proof_verified and cm.num_allreduces == 2 and len(cm.stages) == 3
        om, rm = cm.execute(SimMeshBackend(nt, dram_mb=32, cfg=RTL_EXACT_CFG), {"x": x_in})
        assert rm.tag == f"[sim-mesh-{nt}x]" and rm.bank_conflicts == 0
        assert rm.noc_cycles == 2 * (seq * 576 * (4 * nt - 1) + 1)
        assert rm.cycles < r1.cycles
        cos_1x = _cosine(o1[y], om[y])
        assert cos_1x > 0.9995, f"Transformer block {nt}x cos vs 1x = {cos_1x:.6f}"


def test_mesh_bias_and_fmt_overrides() -> None:
    rng = np.random.default_rng(31)
    w1_a = (rng.standard_normal((128, 64)) * 0.2).astype(np.float32)
    b1_a = (rng.standard_normal((128,)) * 0.3).astype(np.float32)
    w2_a = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    b2_a = (rng.standard_normal((64,)) * 0.5).astype(np.float32)
    x_in = (rng.standard_normal((2, 64)) * 0.5).astype(np.float32)

    g = IRGraph("mlp_bias")
    x = g.input("x", (2, 64), "bf16")
    w1, b1 = g.weight("w1", w1_a, "mx8"), g.const("b1", b1_a, "fp32")
    w2, b2 = g.weight("w2", w2_a, "mx8"), g.const("b2", b2_a, "fp32")
    h = g.silu(g.linear(x, w1, bias=b1, fmt="mx8", out_dtype="bf16"), out_dtype="bf16")
    y = g.linear(h, w2, bias=b2, fmt="mx8", out_dtype="bf16")
    g.mark_output(y)

    shard = {"w1": "col", "w2": "row"}
    cm1 = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG, fmt_overrides={"w2": "bf16"})
    o1, _ = cm1.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})

    for nt in (2, 4):
        cm = compile_mesh(g, nt, shard, cfg=RTL_EXACT_CFG, fmt_overrides={"w2": "bf16"})
        assert cm.bank_proof_verified and cm.num_allreduces == 1
        # Verify tile 0 has more instructions than tile 1 (only tile 0 adds row-sharded bias)
        assert len(cm.stages[0].insts[0]) > len(cm.stages[0].insts[1])
        om, rm = cm.execute(SimMeshBackend(nt, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
        assert rm.bank_conflicts == 0
        cos = _cosine(o1[y], om[y])
        max_abs = float(np.max(np.abs(o1[y] - om[y])))
        assert cos > 0.9999 and max_abs < 0.05, f"Bias {nt}x mismatch: cos={cos:.6f}, max_abs={max_abs:.4f}"


def test_mesh_negative_validation() -> None:
    def _expect_val_err(fn, msg: str) -> None:
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for: {msg}")

    rng = np.random.default_rng(5)
    w_ok = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)

    # 1. Invalid n_tiles / shard key / mode / non-divisible dim
    g = IRGraph("neg_base")
    x = g.input("x", (1, 64), "bf16")
    w = g.weight("w", w_ok, "bf16")
    g.mark_output(g.linear(x, w, fmt="bf16"))
    _expect_val_err(lambda: compile_mesh(g, 3, {"w": "col"}), "n_tiles=3")
    _expect_val_err(lambda: compile_mesh(g, 2, {"missing": "col"}), "unknown weight")
    _expect_val_err(lambda: compile_mesh(g, 2, {"w": "diag"}), "bad shard mode")

    g_odd = IRGraph("neg_odd")
    xo = g_odd.input("x", (1, 64), "bf16")
    wo = g_odd.weight("wo", np.zeros((62, 64), np.float32), "bf16")
    g_odd.mark_output(g_odd.linear(xo, wo, fmt="bf16"))
    _expect_val_err(lambda: compile_mesh(g_odd, 4, {"wo": "col"}), "62 not divisible by 4")

    # 2. Row-sharded MX4 K//n_tiles not divisible by 32
    g_mx = IRGraph("neg_mx")
    xm = g_mx.input("x", (1, 64), "bf16")
    w1m = g_mx.weight("w1", np.zeros((64, 64), np.float32), "mx4")
    w2m = g_mx.weight("w2", np.zeros((64, 64), np.float32), "mx4")
    g_mx.mark_output(g_mx.linear(g_mx.linear(xm, w1m, fmt="mx4"), w2m, fmt="mx4"))
    _expect_val_err(lambda: compile_mesh(g_mx, 4, {"w1": "col", "w2": "row"}), "MX4 shard K=16 % 32 != 0")

    # 3. Reduce (rmsnorm) across sharded axis
    g_red = IRGraph("neg_red")
    xr = g_red.input("x", (1, 64), "bf16")
    wr = g_red.weight("w", w_ok, "bf16")
    g_red.mark_output(g_red.rmsnorm(g_red.linear(xr, wr, fmt="bf16")))
    _expect_val_err(lambda: compile_mesh(g_red, 2, {"w": "col"}), "reduce across sharded axis")

    # 4. Slice along sharded axis
    g_sl = IRGraph("neg_sl")
    xs = g_sl.input("x", (1, 64), "bf16")
    ws = g_sl.weight("w", w_ok, "bf16")
    g_sl.mark_output(g_sl.slice(g_sl.linear(xs, ws, fmt="bf16"), 1, 0, 32))
    _expect_val_err(lambda: compile_mesh(g_sl, 2, {"w": "col"}), "slice along sharded axis")

    # 5. Cat along sharded axis
    g_cat = IRGraph("neg_cat")
    xc = g_cat.input("x", (1, 64), "bf16")
    wc = g_cat.weight("w", w_ok, "bf16")
    hc = g_cat.linear(xc, wc, fmt="bf16")
    g_cat.mark_output(g_cat.cat([hc, hc], axis=1))
    _expect_val_err(lambda: compile_mesh(g_cat, 2, {"w": "col"}), "cat along sharded axis")

    # 6. Invalid view merging outer non-1 dim with sharded dim
    g_vw = IRGraph("neg_vw")
    xv = g_vw.input("x", (2, 64), "bf16")
    wv = g_vw.weight("w", w_ok, "bf16")
    g_vw.mark_output(g_vw.view(g_vw.linear(xv, wv, fmt="bf16"), (1, 128)))
    _expect_val_err(lambda: compile_mesh(g_vw, 2, {"w": "col"}), "view breaks shard alignment")

    # 7. Row-sharded linear without sharded input / with fp32 output
    g_r1 = IRGraph("neg_row_unsh")
    xr1 = g_r1.input("x", (1, 64), "bf16")
    wr1 = g_r1.weight("w", w_ok, "bf16")
    g_r1.mark_output(g_r1.linear(xr1, wr1, fmt="bf16"))
    _expect_val_err(lambda: compile_mesh(g_r1, 2, {"w": "row"}), "row linear on unsharded input")

    g_r2 = IRGraph("neg_row_fp32")
    xr2 = g_r2.input("x", (1, 64), "bf16")
    w1r2 = g_r2.weight("w1", w_ok, "bf16")
    w2r2 = g_r2.weight("w2", w_ok, "bf16")
    g_r2.mark_output(g_r2.linear(g_r2.linear(xr2, w1r2, fmt="bf16"), w2r2, fmt="bf16", out_dtype="fp32"))
    _expect_val_err(lambda: compile_mesh(g_r2, 2, {"w1": "col", "w2": "row"}), "row linear with fp32 output")

    # 8. Col-sharded linear on already sharded input
    g_cc = IRGraph("neg_col_col")
    xcc = g_cc.input("x", (1, 64), "bf16")
    w1c = g_cc.weight("w1", w_ok, "bf16")
    w2c = g_cc.weight("w2", w_ok, "bf16")
    g_cc.mark_output(g_cc.linear(g_cc.linear(xcc, w1c, fmt="bf16"), w2c, fmt="bf16"))
    _expect_val_err(lambda: compile_mesh(g_cc, 2, {"w1": "col", "w2": "col"}), "double col-sharding")

    # 9. Stateful graph with n_tiles > 1
    g_st = IRGraph("neg_state")
    xst = g_st.input("x", (1, 64), "bf16")
    st_t = g_st.state("s", np.zeros((1, 64), np.float32), "bf16")
    y_st = g_st.alu("add", xst, st_t, out_dtype="bf16")
    g_st.update_state(st_t, y_st)
    g_st.mark_output(y_st)
    _expect_val_err(lambda: compile_mesh(g_st, 2, {}), "stateful graph on n_tiles > 1")



def test_mesh_adversarial_regressions() -> None:
    """Regressions for SRAM config parity, row-bias fmt_overrides/shape, gather_bounds, and bool/int guards."""
    from velta import EDGE_LPDDR5X_CFG, TileConfig, VerilatorMeshBackend

    def _expect(exc_t, fn, msg: str) -> None:
        try:
            fn()
        except exc_t:
            return
        raise AssertionError(f"Expected {exc_t.__name__} for: {msg}")

    rng = np.random.default_rng(2026)
    w1_a = (rng.standard_normal((128, 64)) * 0.2).astype(np.float32)
    w2_a = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    b2_a = (rng.standard_normal((64,)) * 0.4).astype(np.float32)

    # 1. [P1] SRAM TileConfig compatibility in CompiledMesh.execute & VerilatorMeshBackend.__init__
    g = IRGraph("cfg_chk")
    x = g.input("x", (1, 64), "bf16")
    y = g.linear(g.linear(x, g.weight("w1", w1_a, "mx8"), fmt="mx8"), g.weight("w2", w2_a, "mx8"), fmt="mx8")
    g.mark_output(y)
    cm2 = compile_mesh(g, 2, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG)
    _expect(ValueError, lambda: cm2.execute(SimMeshBackend(2, dram_mb=8, cfg=EDGE_LPDDR5X_CFG), {"x": np.zeros((1, 64), np.float32)}), "mismatched sram_kb on 2x")
    bad_banks_cfg = TileConfig(sram_kb=RTL_EXACT_CFG.sram_kb, sram_banks=4)
    _expect(ValueError, lambda: cm2.execute(SimMeshBackend(2, dram_mb=8, cfg=bad_banks_cfg), {"x": np.zeros((1, 64), np.float32)}), "mismatched sram_banks on 2x")
    cm1 = compile_mesh(g, 1, {}, cfg=RTL_EXACT_CFG)
    _expect(ValueError, lambda: cm1.execute(SimBackend(dram_mb=8, cfg=EDGE_LPDDR5X_CFG), {"x": np.zeros((1, 64), np.float32)}), "mismatched sram_kb on 1x")
    _expect(ValueError, lambda: VerilatorMeshBackend("/bin/sh", n_tiles=2, cfg=EDGE_LPDDR5X_CFG), "VerilatorMeshBackend non-RTL sram_kb")
    _expect(ValueError, lambda: VerilatorMeshBackend("/bin/sh", n_tiles=2, cfg=bad_banks_cfg), "VerilatorMeshBackend non-RTL sram_banks")

    # 2. [P1] Fused bias + fmt_overrides keyed on bias output name & on linear output vs weight
    gb = IRGraph("bias_ovr")
    xb = gb.input("x", (2, 64), "bf16")
    h = gb.linear(xb, gb.weight("w1", w1_a, "mx8"), fmt="mx8", out_dtype="bf16")
    lin_o = gb.linear(h, gb.weight("w2", w2_a, "mx8"), fmt="mx8", out_dtype="bf16", name="lin_w2")
    yb = gb.alu("add", lin_o, gb.const("b2", b2_a, "fp32"), out_dtype="bf16", name="bias_out")
    gb.mark_output(yb)
    # Keyed on bias_out (should NOT alter tile 1 format!) AND keyed on lin_w2 vs w2 (both tiles must use mx4!)
    ovr = {"lin_w2": "mx4", "w2": "bf16", "bias_out": "bf16"}
    cm_b1 = compile_mesh(gb, 1, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG, fmt_overrides=ovr)
    cm_b2 = compile_mesh(gb, 2, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG, fmt_overrides=ovr)
    # Confirm tile 0 and tile 1 have identical static blob size for w2 (both quantized as mx4, not tile 1 as bf16!)
    t0_w2 = [len(b) for _, b in cm_b2.static_writes[0] if len(b) in (64 * 64 * 2, 64 * 2 * 17)]
    t1_w2 = [len(b) for _, b in cm_b2.static_writes[1] if len(b) in (64 * 64 * 2, 64 * 2 * 17)]
    assert t0_w2 == [64 * 2 * 17] and t1_w2 == [64 * 2 * 17], f"Cross-tile w2 quantization diverged: t0={t0_w2} t1={t1_w2}"
    xb_in = (rng.standard_normal((2, 64)) * 0.5).astype(np.float32)
    o_b1, _ = cm_b1.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": xb_in})
    o_b2, _ = cm_b2.execute(SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": xb_in})
    assert _cosine(o_b1[yb], o_b2[yb]) > 0.9999

    # 2b. [P1] 1D input (64,) + (1, 64) bias broadcasts shape (64,) -> (1, 64): must NOT mis-fuse across tiles
    g1d = IRGraph("bias_1d_bcast")
    x1d = g1d.input("x", (64,), "bf16")
    h1d = g1d.linear(x1d, g1d.weight("w1", w1_a, "bf16"), fmt="bf16", out_dtype="bf16")
    y1d = g1d.linear(h1d, g1d.weight("w2", w2_a, "bf16"), bias=g1d.const("b2_2d", b2_a.reshape(1, 64), "fp32"), fmt="bf16", out_dtype="bf16")
    g1d.mark_output(y1d)
    cm1d_1 = compile_mesh(g1d, 1, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG)
    cm1d_2 = compile_mesh(g1d, 2, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG)
    x1d_in = (rng.standard_normal((64,)) * 0.5).astype(np.float32)
    o1d_1, _ = cm1d_1.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x1d_in})
    o1d_2, _ = cm1d_2.execute(SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x1d_in})
    assert o1d_2[y1d].shape == (1, 64) and _cosine(o1d_1[y1d], o1d_2[y1d]) > 0.9999

    # 3. [P1] gather_bounds validation on n_tiles > 1 (direct and view-ed u32 input)
    gg = IRGraph("mesh_gather")
    idx = gg.input("idx", (1, 2), "u32")
    tbl = gg.weight("emb", (rng.standard_normal((16, 64)) * 0.3).astype(np.float32), "bf16")
    em = gg.gather(tbl, gg.view(idx, (2,)))
    yg = gg.linear(gg.linear(em, gg.weight("w1", w1_a, "bf16"), fmt="bf16"), gg.weight("w2", w2_a, "bf16"), fmt="bf16")
    gg.mark_output(yg)
    cmg1 = compile_mesh(gg, 1, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG)
    cmg2 = compile_mesh(gg, 2, {"w1": "col", "w2": "row"}, cfg=RTL_EXACT_CFG)
    be2 = SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG)
    _expect(IndexError, lambda: cmg2.execute(be2, {"idx": np.array([[0, 16]], np.int64)}), "gather idx >= V")
    _expect(IndexError, lambda: cmg2.execute(be2, {"idx": np.array([[-1, 2]], np.int64)}), "gather idx < 0")
    _expect(TypeError, lambda: cmg2.execute(be2, {"idx": np.array([[0.0, 1.0]], np.float32)}), "gather float idx")
    _expect(TypeError, lambda: cmg2.execute(be2, {"idx": np.array([[True, False]], np.bool_)}), "gather bool idx")
    og1, _ = cmg1.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"idx": np.array([[3, 11]], np.int64)})
    og2, _ = cmg2.execute(be2, {"idx": np.array([[3, 11]], np.int64)})
    assert _cosine(og1[yg], og2[yg]) > 0.9999

    # 4. [P2] Reject bool / non-int for n_tiles and dram_mb
    for bad in (True, False, 2.0, "2"):
        _expect(ValueError, lambda b=bad: compile_mesh(g, b, {}), f"compile_mesh n_tiles={bad!r}")
        _expect(ValueError, lambda b=bad: SimMeshBackend(n_tiles=b), f"SimMeshBackend n_tiles={bad!r}")
        _expect(ValueError, lambda b=bad: VerilatorMeshBackend("/bin/sh", n_tiles=b), f"VerilatorMeshBackend n_tiles={bad!r}")
    for bad_mb in (True, False, 8.0):
        _expect(ValueError, lambda b=bad_mb: SimMeshBackend(n_tiles=2, dram_mb=b), f"SimMeshBackend dram_mb={bad_mb!r}")


TESTS = [
    test_mesh_smollm_swiglu_1x_2x_4x,
    test_mesh_smollm_transformer_block_1x_2x_4x,
    test_mesh_bias_and_fmt_overrides,
    test_mesh_negative_validation,
    test_mesh_adversarial_regressions,
]
