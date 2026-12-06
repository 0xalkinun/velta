"""`@velta.kernel` Python eDSL compilation, overlap, and fault-injection tests."""

from __future__ import annotations

import math
import numpy as np

import velta
from velta.quant import bf16_round, dequantize, quantize
from velta.runtime import SimBackend
from velta.sim import EDGE_LPDDR5X_CFG, RTL_EXACT_CFG


def test_velta_kernel_dsl() -> None:
    """VEL-20: Minimal `@velta.kernel` Python eDSL — 3 custom kernels, hardware loop, & compile-time fault catches [sim]."""
    import velta
    from velta.isa import Op
    from velta.quant import bf16_round, dequantize, quantize
    from velta.runtime import SimBackend
    from velta.sim import EDGE_LPDDR5X_CFG, RTL_EXACT_CFG

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # --- 1. Fused MX4 SwiGLU MLP Tile (double-buffered ping/pong weights in banks 4..5 & 6..7) ---
    @velta.kernel
    def fused_mx4_swiglu(k: velta.KernelCtx, d: int = 128, inter: int = 256, n_tile: int = 64) -> None:
        d_x = k.arg("x", (1, d), "bf16")
        d_wg = k.arg("w_gate", (inter, d), "mx4")
        d_wu = k.arg("w_up", (inter, d), "mx4")
        d_wd = k.arg("w_down", (d, inter), "mx4")
        d_y = k.arg("y", (1, d), "bf16", output=True)

        s_x = k.sram((1, d), "bf16", bank=0)
        s_y = k.sram((1, d), "bf16", bank=0)
        s_act = k.sram((1, inter), "bf16", bank=1)
        s_g = k.sram((1, n_tile), "bf16", bank=1)
        s_u = k.sram((1, n_tile), "bf16", bank=1)
        s_w = (
            k.sram((n_tile, max(d, inter)), "mx4", bank=(4, 5)),
            k.sram((n_tile, max(d, inter)), "mx4", bank=(6, 7)),
        )

        # Build sequential tile schedule: gate[t], up[t] for each inter tile, then down[t] for each d tile
        jobs: list[tuple[velta.DramBuf, str, int]] = []
        for t in range(inter // n_tile):
            jobs.append((d_wg.row_slice(t * n_tile, n_tile), "gate", t))
            jobs.append((d_wu.row_slice(t * n_tile, n_tile), "up", t))
        for t in range(d // n_tile):
            jobs.append((d_wd.row_slice(t * n_tile, n_tile), "down", t))

        k.load(s_x, d_x, slot=2)
        k.load(s_w[0].view(0, jobs[0][0].shape, "mx4"), jobs[0][0], slot=0)
        k.wait_dma(slot=2)

        for idx, (w_dram, kind, t) in enumerate(jobs):
            cur = idx & 1
            nxt = cur ^ 1
            k.wait_dma(slot=cur)
            if idx + 1 < len(jobs):
                nw = jobs[idx + 1][0]
                k.load(s_w[nxt].view(0, nw.shape, "mx4"), nw, slot=nxt)
            w_view = s_w[cur].view(0, w_dram.shape, "mx4")
            if kind == "gate":
                k.matmul(s_x, w_view, s_g)
                k.wait_comp()
                k.silu(s_g, s_g)
                k.wait_comp()
            elif kind == "up":
                k.matmul(s_x, w_view, s_u)
                k.wait_comp()
                k.mul(s_g, s_u, s_act.view(t * n_tile * 2, (1, n_tile), "bf16"))
                k.wait_comp()
            else:
                k.matmul(s_act, w_view, s_y.view(t * n_tile * 2, (1, n_tile), "bf16"))
                k.wait_comp()

        k.add(s_x, s_y, s_y)
        k.wait_comp()
        k.store(d_y, s_y, slot=2)
        k.wait_dma(slot=2)

    rng = np.random.default_rng(2020)
    d_m, inter_m = 128, 256
    x_mlp = bf16_round((rng.standard_normal((1, d_m)) * 0.5).astype(np.float32))
    wg_f = (rng.standard_normal((inter_m, d_m)) * (1.0 / math.sqrt(d_m))).astype(np.float32)
    wu_f = (rng.standard_normal((inter_m, d_m)) * (1.0 / math.sqrt(d_m))).astype(np.float32)
    wd_f = (rng.standard_normal((d_m, inter_m)) * (1.0 / math.sqrt(inter_m))).astype(np.float32)
    wg_q = quantize(wg_f, "mx4")

    ck_mlp = fused_mx4_swiglu.compile(d=d_m, inter=inter_m, n_tile=64, cfg=EDGE_LPDDR5X_CFG)
    assert ck_mlp.bank_proof.verified and ck_mlp.to_program() == ck_mlp.program
    assert ck_mlp.outputs == ("y",) and set(ck_mlp.io_addrs) == {"x", "w_gate", "w_up", "w_down", "y"}

    be_mlp = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_mlp, res_mlp = ck_mlp.run(be_mlp, x=x_mlp, w_gate=wg_q, w_up=wu_f, w_down=wd_f)
    assert res_mlp.bank_conflicts == 0, f"SwiGLU bank conflicts: {res_mlp.bank_conflicts}"
    assert res_mlp.overlap_cycles > 0, f"SwiGLU expected DMA/compute overlap > 0, got {res_mlp.overlap_cycles}"
    g_ref = x_mlp @ wg_f.T
    u_ref = x_mlp @ wu_f.T
    y_mlp_ref = x_mlp + ((g_ref / (1.0 + np.exp(-g_ref))) * u_ref) @ wd_f.T
    cos_mlp = _cos(out_mlp["y"], y_mlp_ref)
    assert cos_mlp > 0.985, f"Fused MX4 SwiGLU cos={cos_mlp:.6f} <= 0.985"
    g_dq = x_mlp @ dequantize(wg_q).T
    u_dq = x_mlp @ dequantize(quantize(wu_f, "mx4")).T
    y_mlp_dq = x_mlp + ((g_dq / (1.0 + np.exp(-g_dq))) * u_dq) @ dequantize(quantize(wd_f, "mx4")).T
    assert _cos(out_mlp["y"], y_mlp_dq) > 0.9999

    # --- 2. Fused FP32 Gated DeltaNet Recurrent Step (multi-step recurrence with FP32 state) ---
    @velta.kernel
    def fused_fp32_deltanet(k: velta.KernelCtx, steps: int = 4, dk: int = 32, dv: int = 32) -> None:
        d_q = k.arg("q", (steps, dk), "bf16")
        d_k = k.arg("k", (steps, dk), "bf16")
        d_v = k.arg("v", (steps, dv), "bf16")
        d_a = k.arg("alpha", (steps, 4), "fp32")
        d_b = k.arg("beta", (steps, 4), "fp32")
        d_st = k.arg("state", (dk, dv), "fp32", in_out=True)
        d_o = k.arg("o", (steps, dv), "fp32", output=True)

        s_q = k.sram((steps, dk), "bf16", bank=0)
        s_k = k.sram((steps, dk), "bf16", bank=0)
        s_v = k.sram((steps, dv), "bf16", bank=0)
        s_a = k.sram((steps, 4), "fp32", bank=0)
        s_b = k.sram((steps, 4), "fp32", bank=0)
        s_st = k.sram((dk, dv), "fp32", bank=1)
        s_vp = k.sram((1, dv), "fp32", bank=2)
        s_dl = k.sram((1, dv), "fp32", bank=2)
        s_o = k.sram((steps, dv), "fp32", bank=2)

        k.load(s_q, d_q, slot=0)
        k.load(s_k, d_k, slot=0)
        k.load(s_v, d_v, slot=0)
        k.load(s_a, d_a, slot=0)
        k.load(s_b, d_b, slot=0)
        k.load(s_st, d_st, slot=1)
        k.wait_dma()

        for t in range(steps):
            qt = s_q.row_slice(t, 1)
            kt = s_k.row_slice(t, 1)
            vt = s_v.row_slice(t, 1)
            at = s_a.row_slice(t, 1).view(0, (1,), "fp32")
            bt = s_b.row_slice(t, 1).view(0, (1,), "fp32")
            ot = s_o.row_slice(t, 1)

            k.scale(s_st, at, s_st)
            k.wait_comp()
            k.matmul(kt, s_st, s_vp, transpose_b=True)
            k.wait_comp()
            k.sub(vt, s_vp, s_dl)
            k.wait_comp()
            k.scale(s_dl, bt, s_dl)
            k.wait_comp()
            k.matmul(kt.view(0, (dk, 1), "bf16"), s_dl.view(0, (dv, 1), "fp32"), s_st, accumulate=True)
            k.wait_comp()
            k.matmul(qt, s_st, ot, transpose_b=True)
            k.wait_comp()

        k.store(d_st, s_st, slot=0)
        k.store(d_o, s_o, slot=1)
        k.wait_dma()

    steps, dk, dv = 4, 32, 32
    q_dn = bf16_round((rng.standard_normal((steps, dk)) * 0.3).astype(np.float32))
    k_dn = bf16_round((rng.standard_normal((steps, dk)) * 0.3).astype(np.float32))
    v_dn = bf16_round((rng.standard_normal((steps, dv)) * 0.3).astype(np.float32))
    alpha_dn = np.zeros((steps, 4), dtype=np.float32)
    beta_dn = np.zeros((steps, 4), dtype=np.float32)
    alpha_dn[:, 0] = np.array([0.92, 0.88, 0.95, 0.90], dtype=np.float32)
    beta_dn[:, 0] = np.array([0.25, 0.35, 0.20, 0.30], dtype=np.float32)
    st0_dn = (rng.standard_normal((dk, dv)) * 0.1).astype(np.float32)

    ck_dn = fused_fp32_deltanet.compile(steps=steps, dk=dk, dv=dv, cfg=EDGE_LPDDR5X_CFG)
    assert ck_dn.bank_proof.verified and ck_dn.outputs == ("state", "o")
    be_dn = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_dn, res_dn = ck_dn.run(be_dn, q=q_dn, k=k_dn, v=v_dn, alpha=alpha_dn, beta=beta_dn, state=st0_dn)
    assert res_dn.bank_conflicts == 0

    st_ref = st0_dn.copy()
    o_ref = np.zeros((steps, dv), dtype=np.float32)
    for t in range(steps):
        st_ref = st_ref * alpha_dn[t, 0]
        v_pred = k_dn[t : t + 1] @ st_ref
        delta = (v_dn[t : t + 1] - v_pred) * beta_dn[t, 0]
        st_ref = st_ref + k_dn[t : t + 1].T @ delta
        o_ref[t : t + 1] = q_dn[t : t + 1] @ st_ref
    assert _cos(out_dn["o"], o_ref) > 0.99999, f"DeltaNet o cos={_cos(out_dn['o'], o_ref):.8f}"
    assert _cos(out_dn["state"], st_ref) > 0.99999, f"DeltaNet state cos={_cos(out_dn['state'], st_ref):.8f}"

    # --- 3. Fused FlashAttention Tile (multi-head KV ping/pong across banks 1 & 2) ---
    @velta.kernel
    def fused_flash_attn(k: velta.KernelCtx, n_heads: int = 4, seq_q: int = 4, seq_kv: int = 32, hd: int = 32) -> None:
        d_q = k.arg("q", (n_heads, seq_q, hd), "bf16")
        d_k = k.arg("k", (n_heads, seq_kv, hd), "bf16")
        d_v = k.arg("v", (n_heads, seq_kv, hd), "bf16")
        d_o = k.arg("o", (n_heads, seq_q, hd), "bf16", output=True)
        d_sc = k.const(np.array([1.0 / math.sqrt(hd)], dtype=np.float32), "bf16")

        s_q = k.sram((n_heads, seq_q, hd), "bf16", bank=0)
        s_o = k.sram((n_heads, seq_q, hd), "bf16", bank=0)
        s_sc = k.sram((1,), "bf16", bank=0)
        s_scores = k.sram((seq_q, seq_kv), "bf16", bank=0)
        s_probs = k.sram((seq_q, seq_kv), "bf16", bank=0)
        s_kv = (
            (k.sram((seq_kv, hd), "bf16", bank=1), k.sram((seq_kv, hd), "bf16", bank=1)),
            (k.sram((seq_kv, hd), "bf16", bank=2), k.sram((seq_kv, hd), "bf16", bank=2)),
        )

        k.load(s_q, d_q, slot=2)
        k.load(s_sc, d_sc, slot=2)
        k.load(s_kv[0][0], d_k.slice_outer(0), slot=0)
        k.load(s_kv[0][1], d_v.slice_outer(0), slot=0)
        k.wait_dma(slot=2)

        for h in range(n_heads):
            cur = h & 1
            nxt = cur ^ 1
            k.wait_dma(slot=cur)
            if h + 1 < n_heads:
                k.load(s_kv[nxt][0], d_k.slice_outer(h + 1), slot=nxt)
                k.load(s_kv[nxt][1], d_v.slice_outer(h + 1), slot=nxt)
            k.matmul(s_q.slice_outer(h), s_kv[cur][0], s_scores)
            k.wait_comp()
            k.scale(s_scores, s_sc, s_scores)
            k.wait_comp()
            k.softmax(s_scores, s_probs)
            k.wait_comp()
            k.matmul(s_probs, s_kv[cur][1], s_o.slice_outer(h), transpose_b=True)
            k.wait_comp()

        k.store(d_o, s_o, slot=2)
        k.wait_dma(slot=2)

    nh, sq, skv, hd = 4, 4, 32, 32
    q_fa = bf16_round((rng.standard_normal((nh, sq, hd)) * 0.4).astype(np.float32))
    k_fa = bf16_round((rng.standard_normal((nh, skv, hd)) * 0.4).astype(np.float32))
    v_fa = bf16_round((rng.standard_normal((nh, skv, hd)) * 0.4).astype(np.float32))

    ck_fa = fused_flash_attn.compile(n_heads=nh, seq_q=sq, seq_kv=skv, hd=hd, cfg=EDGE_LPDDR5X_CFG)
    assert ck_fa.bank_proof.verified
    be_fa = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    out_fa, res_fa = ck_fa.run(be_fa, q=q_fa, k=k_fa, v=v_fa)
    assert res_fa.bank_conflicts == 0 and res_fa.overlap_cycles > 0

    o_fa_ref = np.zeros((nh, sq, hd), dtype=np.float32)
    for h in range(nh):
        sc = (q_fa[h] @ k_fa[h].T) / math.sqrt(hd)
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        pr = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
        o_fa_ref[h] = pr @ v_fa[h]
    cos_fa = _cos(out_fa["o"], o_fa_ref)
    assert cos_fa > 0.9999, f"FlashAttention cos={cos_fa:.6f} <= 0.9999"

    # --- 4. Hardware `with k.loop(count):` (nested 2-deep loop) + misc ops smoke ---
    @velta.kernel
    def hw_loop_accum(k: velta.KernelCtx, n: int = 16, outer: int = 3, inner: int = 4) -> None:
        d_acc = k.arg("acc", (n,), "fp32", in_out=True)
        d_inc = k.arg("inc", (n,), "fp32")
        s_acc = k.sram((n,), "fp32", bank=0)
        s_inc = k.sram((n,), "fp32", bank=1)
        k.load(s_acc, d_acc, slot=0)
        k.load(s_inc, d_inc, slot=1)
        k.wait_dma()
        with k.loop(outer):
            with k.loop(inner):
                k.add(s_acc, s_inc, s_acc)
                k.wait_comp()
        k.store(d_acc, s_acc, slot=0)
        k.wait_dma(slot=0)

    ck_lp = hw_loop_accum.compile(n=16, outer=3, inner=4, cfg=EDGE_LPDDR5X_CFG)
    assert ck_lp.bank_proof.verified
    assert sum(1 for i in ck_lp.insts if i.op == Op.LOOP) == 2
    be_lp = SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG)
    acc0 = np.ones((16,), dtype=np.float32) * 1.5
    inc0 = np.arange(1, 17, dtype=np.float32) * 0.25
    out_lp, res_lp = ck_lp.run(be_lp, acc=acc0, inc=inc0)
    assert res_lp.bank_conflicts == 0
    assert np.allclose(out_lp["acc"], acc0 + 12.0 * inc0, atol=1e-6)

    # Smoke coverage for rmsnorm, reduce, rope, load_2d, gather, conv_step, ssm_step, resize_pool
    @velta.kernel
    def misc_ops_smoke(k: velta.KernelCtx) -> None:
        d_x = k.arg("x", (2, 16), "bf16")
        d_w = k.arg("w", (16,), "bf16")
        d_cs = k.arg("cs", (2, 8), "bf16")
        d_tbl = k.arg("tbl", (4, 16), "bf16")
        d_idx = k.arg("idx", (2,), "u32")
        d_y = k.arg("y", (2, 16), "bf16", output=True)
        s_x = k.sram((2, 16), "bf16", bank=0)
        s_w = k.sram((16,), "bf16", bank=0)
        s_cs = k.sram((2, 8), "bf16", bank=0)
        s_idx = k.sram((2,), "u32", bank=0)
        s_g = k.sram((2, 16), "bf16", bank=1)
        s_r = k.sram((2, 16), "bf16", bank=1)
        s_s = k.sram((2,), "bf16", bank=1)
        s_p = k.sram((1, 8), "bf16", bank=1)
        k.load_2d(s_x, d_x, rows=2, cols_bytes=32, stride_bytes=32, slot=0)
        k.load(s_w, d_w, slot=0)
        k.load(s_cs, d_cs, slot=0)
        k.load(s_idx, d_idx, slot=0)
        k.wait_dma(slot=0)
        k.gather(s_g, d_tbl, s_idx, row_bytes=32, slot=1)
        k.wait_dma(slot=1)
        k.rmsnorm(s_g, s_w, s_r, eps_exp=6)
        k.wait_comp()
        k.rope(s_r, s_cs, s_r)
        k.wait_comp()
        k.reduce("sum", s_r, s_s)
        k.wait_comp()
        k.resize_pool("avgpool", s_r, s_p, factor=2)
        k.wait_comp()
        k.store(d_y, s_r, slot=0)
        k.wait_dma(slot=0)

    ck_misc = misc_ops_smoke.compile(cfg=RTL_EXACT_CFG)
    assert ck_misc.bank_proof.verified

    # --- 5. Compile-Time Fault-Injection Catches ---
    def _expect(exc_types, fn, msg_substr: str = "") -> None:
        try:
            fn()
        except exc_types as e:
            if msg_substr:
                assert msg_substr.lower() in str(e).lower(), f"Expected {msg_substr!r} in {e!r}"
            return
        raise AssertionError(f"Expected {exc_types} ({msg_substr}), but succeeded!")

    # 5a. Bank conflict (concurrent DMA and MATMUL hitting same bank without barrier)
    @velta.kernel
    def bad_bank_conflict(k: velta.KernelCtx) -> None:
        d_a = k.arg("a", (4, 32), "bf16")
        d_b = k.arg("b", (8, 32), "bf16")
        s_a = k.sram((4, 32), "bf16", bank=0)
        s_b = k.sram((8, 32), "bf16", bank=0)
        s_c = k.sram((4, 8), "bf16", bank=1)
        k.load(s_a, d_a, slot=0)
        k.matmul(s_a, s_b, s_c)  # conflicts with live DMA slot 0 on bank 0!

    _expect(RuntimeError, lambda: bad_bank_conflict.compile(), "bank")
    unverified = bad_bank_conflict.compile(verify=False)
    assert not unverified.bank_proof.verified

    # 5b. SRAM OOB (single bank overflow beyond 64B guard tail, bank range overflow, explicit addr near end)
    @velta.kernel
    def bad_bank_oob(k: velta.KernelCtx) -> None:
        k.sram((k.cfg.sram_bank_bytes // 2,), "bf16", bank=0)  # exceeds bank_bytes - 64B guard!

    _expect((MemoryError, ValueError), lambda: bad_bank_oob.compile(cfg=RTL_EXACT_CFG))

    @velta.kernel
    def bad_range_oob(k: velta.KernelCtx) -> None:
        k.sram((k.cfg.sram_bank_bytes,), "bf16", bank=(4, 5))  # 2*bank_bytes > 2*bank_bytes - 64B guard!

    _expect((MemoryError, ValueError), lambda: bad_range_oob.compile(cfg=RTL_EXACT_CFG))

    @velta.kernel
    def bad_addr_oob(k: velta.KernelCtx) -> None:
        k.sram((32,), "bf16", addr=k.cfg.sram_kb * 1024 - 16, align=16)

    _expect((MemoryError, ValueError), lambda: bad_addr_oob.compile(cfg=RTL_EXACT_CFG))

    # 5c. Unaligned 16B address (explicit addr=0x104 and .view(byte_off=6, ...))
    @velta.kernel
    def bad_unaligned_addr(k: velta.KernelCtx) -> None:
        k.sram((8,), "bf16", addr=0x104)

    _expect(ValueError, lambda: bad_unaligned_addr.compile())

    @velta.kernel
    def bad_unaligned_view(k: velta.KernelCtx) -> None:
        s = k.sram((32,), "bf16", bank=0)
        s.view(6, (8,), "bf16")

    _expect(ValueError, lambda: bad_unaligned_view.compile())

    # 5d. dim overflow (M=70000, N=5000, vec auto_chunk=False n_elem=70000)
    @velta.kernel
    def bad_dim_m(k: velta.KernelCtx) -> None:
        a = k.sram((70000, 2), "bf16", bank=0)
        b = k.sram((2, 2), "bf16", bank=1)
        c = k.sram((70000, 2), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_dim_m.compile())

    @velta.kernel
    def bad_dim_n(k: velta.KernelCtx) -> None:
        a = k.sram((1, 2), "bf16", bank=0)
        b = k.sram((5000, 2), "bf16", bank=1)
        c = k.sram((1, 5000), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_dim_n.compile())

    @velta.kernel
    def bad_dim_vec(k: velta.KernelCtx) -> None:
        a = k.sram((70000,), "bf16", bank=0)
        c = k.sram((70000,), "bf16", bank=1)
        k.vec("relu", a, c, auto_chunk=False)

    _expect(ValueError, lambda: bad_dim_vec.compile())

    # 5e. Invalid loop nesting (> 4), invalid eps_exp (> 8), quantized transpose_b, FP32 A matrix, u32 in vec
    @velta.kernel
    def bad_loop_nest(k: velta.KernelCtx) -> None:
        s = k.sram((16,), "bf16", bank=0)
        with k.loop(2):
            with k.loop(2):
                with k.loop(2):
                    with k.loop(2):
                        with k.loop(2):
                            k.relu(s, s)

    _expect(ValueError, lambda: bad_loop_nest.compile(), "depth")

    @velta.kernel
    def bad_eps_exp(k: velta.KernelCtx) -> None:
        x = k.sram((1, 16), "bf16", bank=0)
        w = k.sram((16,), "bf16", bank=0)
        k.rmsnorm(x, w, x, eps_exp=9)

    _expect(ValueError, lambda: bad_eps_exp.compile(), "eps_exp")

    @velta.kernel
    def bad_quant_transpose(k: velta.KernelCtx) -> None:
        a = k.sram((1, 32), "bf16", bank=0)
        b = k.sram((32, 32), "mx4", bank=1)
        c = k.sram((1, 32), "bf16", bank=2)
        k.matmul(a, b, c, transpose_b=True)

    _expect(ValueError, lambda: bad_quant_transpose.compile(), "transpose_b")

    @velta.kernel
    def bad_fp32_a(k: velta.KernelCtx) -> None:
        a = k.sram((1, 32), "fp32", bank=0)
        b = k.sram((8, 32), "bf16", bank=1)
        c = k.sram((1, 8), "bf16", bank=2)
        k.matmul(a, b, c)

    _expect(ValueError, lambda: bad_fp32_a.compile(), "bf16")

    @velta.kernel
    def bad_vec_u32(k: velta.KernelCtx) -> None:
        a = k.sram((16,), "u32", bank=0)
        k.relu(a, a)

    _expect(ValueError, lambda: bad_vec_u32.compile())

    # 5f. Adversarial review regression tests (resize_pool 16b overflow, cross-cfg SRAM guard,
    #     _alloc_in_banks align rollover, load/store strict dtype+size, _norm_shape bool/float, non-str arg)
    @velta.kernel
    def bad_pool_factor256(k: velta.KernelCtx) -> None:
        x = k.sram((256, 256), "bf16", bank=0)
        y = k.sram((1, 1), "bf16", bank=1)
        k.resize_pool("avgpool", x, y, factor=256)

    _expect(ValueError, lambda: bad_pool_factor256.compile(), "factor")

    @velta.kernel
    def bad_bilinear_oh_overflow(k: velta.KernelCtx) -> None:
        x = k.sram((40000, 2), "bf16", bank=0)
        y = k.sram((80000, 4), "bf16", bank=(1, 2))
        k.resize_pool("bilinear", x, y, factor=2)

    _expect(ValueError, lambda: bad_bilinear_oh_overflow.compile(), "oh")

    # Cross-cfg SRAM mismatch guard in CompiledKernel.run (4MB compiled kernel vs 1MB backend)
    be_1mb = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    _expect(ValueError, lambda: ck_mlp.run(be_1mb, x=x_mlp, w_gate=wg_q, w_up=wu_f, w_down=wd_f), "sram")

    # _alloc_in_banks rollover when align=128 pushes start past (b0+1)*bb
    @velta.kernel
    def bank_align_rollover(k: velta.KernelCtx) -> None:
        bb = k.cfg.sram_bank_bytes
        b1 = k.sram((bb - 64) // 2, "bf16", bank=4)
        b2 = k.sram((bb + 128) // 2, "bf16", bank=(4, 6), align=128)
        assert b1.banks == (4,), f"expected b1.banks==(4,), got {b1.banks}"
        assert b2.banks == (5, 6), f"expected b2.banks==(5, 6), got {b2.banks}"
        assert b2.addr == 5 * bb, f"expected b2.addr==0x{5 * bb:x}, got 0x{b2.addr:x}"

    ck_roll = bank_align_rollover.compile(cfg=RTL_EXACT_CFG)
    assert ck_roll.bank_proof.verified

    # k.load / k.store dtype & byte-length mismatch rejected when nbytes is None (explicit nbytes allowed)
    @velta.kernel
    def bad_load_dtype(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "fp32")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d)

    _expect(ValueError, lambda: bad_load_dtype.compile(), "mismatch")

    @velta.kernel
    def bad_load_size(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "bf16")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d)

    _expect(ValueError, lambda: bad_load_size.compile(), "mismatch")

    @velta.kernel
    def bad_store_dtype(k: velta.KernelCtx) -> None:
        d = k.arg("y", (16,), "fp32", output=True)
        s = k.sram((32,), "bf16", bank=0)
        k.store(d, s)

    _expect(ValueError, lambda: bad_store_dtype.compile(), "mismatch")

    @velta.kernel
    def bad_store_size(k: velta.KernelCtx) -> None:
        d = k.arg("y", (32,), "bf16", output=True)
        s = k.sram((16,), "bf16", bank=0)
        k.store(d, s)

    _expect(ValueError, lambda: bad_store_size.compile(), "mismatch")

    @velta.kernel
    def ok_explicit_nbytes(k: velta.KernelCtx) -> None:
        d = k.arg("a", (16,), "bf16")
        s = k.sram((32,), "bf16", bank=0)
        k.load(s, d, nbytes=32)
        k.wait_dma()

    assert ok_explicit_nbytes.compile().bank_proof.verified

    # _norm_shape rejects bool / float dims; KernelCtx.arg rejects non-str names
    @velta.kernel
    def bad_shape_bool(k: velta.KernelCtx) -> None:
        k.sram((True, 16), "bf16")

    _expect(ValueError, lambda: bad_shape_bool.compile())

    @velta.kernel
    def bad_shape_float(k: velta.KernelCtx) -> None:
        k.sram((4.0, 16), "bf16")

    _expect(ValueError, lambda: bad_shape_float.compile())

    @velta.kernel
    def bad_arg_nonstr(k: velta.KernelCtx) -> None:
        k.arg(123, (16,), "bf16")  # type: ignore[arg-type]

    _expect(ValueError, lambda: bad_arg_nonstr.compile())

    # 6. CompiledKernel static dram_images upload caching (upload once per backend, upload_constants override)
    c_bias = bf16_round(np.arange(1, 33, dtype=np.float32) * 0.25)

    @velta.kernel
    def add_const_k(k: velta.KernelCtx) -> None:
        x_d = k.arg("x", (32,), "bf16")
        b_d = k.const(c_bias, "bf16")
        y_d = k.arg("y", (32,), "bf16", output=True)
        sx = k.sram((32,), "bf16", bank=0)
        sb = k.sram((32,), "bf16", bank=1)
        sy = k.sram((32,), "bf16", bank=2)
        k.load(sx, x_d, slot=0)
        k.load(sb, b_d, slot=1)
        k.wait_dma()
        k.add(sx, sb, sy)
        k.wait_comp()
        k.store(y_d, sy, slot=0)
        k.wait_dma()

    ck_const = add_const_k.compile(cfg=EDGE_LPDDR5X_CFG)
    assert len(ck_const.dram_images) == 1
    const_addr = ck_const.dram_images[0][0]

    class _SpyBackend:
        def __init__(self, inner: SimBackend) -> None:
            self._inner = inner
            self.cfg = inner.cfg
            self.writes: list[tuple[int, int]] = []

        def write_dram(self, addr: int, data: bytes) -> None:
            self.writes.append((addr, len(data)))
            self._inner.write_dram(addr, data)

        def read_dram(self, addr: int, size: int) -> bytes:
            return self._inner.read_dram(addr, size)

        def execute(self, program: bytes, dram_used: int):
            return self._inner.execute(program, dram_used)

    spy = _SpyBackend(SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG))
    x1 = bf16_round(np.ones((32,), dtype=np.float32))
    x2 = bf16_round(np.full((32,), 2.0, dtype=np.float32))
    out1, _ = ck_const.run(spy, x=x1)
    assert np.array_equal(out1["y"], bf16_round(x1 + c_bias))
    assert sum(1 for a, _ in spy.writes if a == const_addr) == 1

    # Second run on same backend skips static dram_images upload
    spy.writes.clear()
    out2, _ = ck_const.run(spy, x=x2)
    assert np.array_equal(out2["y"], bf16_round(x2 + c_bias))
    assert sum(1 for a, _ in spy.writes if a == const_addr) == 0

    # Explicit upload_constants=True forces re-upload
    spy.writes.clear()
    out3, _ = ck_const.run(spy, upload_constants=True, x=x1)
    assert np.array_equal(out3["y"], bf16_round(x1 + c_bias))
    assert sum(1 for a, _ in spy.writes if a == const_addr) == 1

    # Explicit upload_constants=False skips upload even on a fresh backend
    spy_fresh = _SpyBackend(SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG))
    ck_const.run(spy_fresh, upload_constants=False, x=x1)
    assert sum(1 for a, _ in spy_fresh.writes if a == const_addr) == 0

    # Non-weakrefable custom backend falls back gracefully without raising TypeError
    class _NoWeakRefBackend:
        __slots__ = ("_inner", "cfg", "const_writes")

        def __init__(self, inner: SimBackend) -> None:
            self._inner = inner
            self.cfg = inner.cfg
            self.const_writes = 0

        def write_dram(self, addr: int, data: bytes) -> None:
            if addr == const_addr:
                self.const_writes += 1
            self._inner.write_dram(addr, data)

        def read_dram(self, addr: int, size: int) -> bytes:
            return self._inner.read_dram(addr, size)

        def execute(self, program: bytes, dram_used: int):
            return self._inner.execute(program, dram_used)

    nw_be = _NoWeakRefBackend(SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG))
    out_nw1, _ = ck_const.run(nw_be, x=x1)
    out_nw2, _ = ck_const.run(nw_be, x=x2)
    assert np.array_equal(out_nw1["y"], bf16_round(x1 + c_bias))
    assert np.array_equal(out_nw2["y"], bf16_round(x2 + c_bias))
    assert nw_be.const_writes == 2

    # Cross-kernel and external write_dram invalidation on a shared SimBackend
    def _make_add_const(val: float):
        c_vec = bf16_round(np.full((32,), val, dtype=np.float32))

        @velta.kernel
        def _k(k: velta.KernelCtx) -> None:
            x_d = k.arg("x", (32,), "bf16")
            b_d = k.const(c_vec, "bf16")
            y_d = k.arg("y", (32,), "bf16", output=True)
            sx = k.sram((32,), "bf16", bank=0)
            sb = k.sram((32,), "bf16", bank=1)
            sy = k.sram((32,), "bf16", bank=2)
            k.load(sx, x_d, slot=0)
            k.load(sb, b_d, slot=1)
            k.wait_dma()
            k.add(sx, sb, sy)
            k.wait_comp()
            k.store(y_d, sy, slot=0)
            k.wait_dma()

        return _k.compile(cfg=EDGE_LPDDR5X_CFG)

    @velta.kernel
    def _no_const_k(k: velta.KernelCtx) -> None:
        a_d = k.arg("a", (32,), "bf16")
        b_d = k.arg("b", (32,), "bf16")
        y_d = k.arg("y", (32,), "bf16", output=True)
        sa = k.sram((32,), "bf16", bank=0)
        sb = k.sram((32,), "bf16", bank=1)
        sy = k.sram((32,), "bf16", bank=2)
        k.load(sa, a_d, slot=0)
        k.load(sb, b_d, slot=1)
        k.wait_dma()
        k.add(sa, sb, sy)
        k.wait_comp()
        k.store(y_d, sy, slot=0)
        k.wait_dma()

    ck_a = _make_add_const(10.0)
    ck_b = _make_add_const(99.0)
    ck_c = _no_const_k.compile(cfg=EDGE_LPDDR5X_CFG)
    assert len(ck_c.dram_images) == 0

    shared_be = SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG)
    ones32 = bf16_round(np.ones((32,), dtype=np.float32))
    exp_11 = bf16_round(np.full((32,), 11.0, dtype=np.float32))
    exp_100 = bf16_round(np.full((32,), 100.0, dtype=np.float32))

    # Scenario 1: ckA(const=10.0) -> ckB(const=99.0) -> ckA on same SimBackend
    out_a1, _ = ck_a.run(shared_be, x=ones32)
    assert np.array_equal(out_a1["y"], exp_11)
    out_b1, _ = ck_b.run(shared_be, x=ones32)
    assert np.array_equal(out_b1["y"], exp_100)
    out_a2, _ = ck_a.run(shared_be, x=ones32)
    assert np.array_equal(out_a2["y"], exp_11)

    # Scenario 2: ckA(const=10.0) -> ckC_no_const(arg=77.0) -> ckA on same SimBackend
    v77 = bf16_round(np.full((32,), 77.0, dtype=np.float32))
    out_c1, _ = ck_c.run(shared_be, a=v77, b=ones32)
    assert np.array_equal(out_c1["y"], bf16_round(v77 + ones32))
    out_a3, _ = ck_a.run(shared_be, x=ones32)
    assert np.array_equal(out_a3["y"], exp_11)

    # Scenario 3: ckA(const=10.0) -> external write_dram(const_addr, zeros) -> ckA
    a_const_addr, a_const_blob = ck_a.dram_images[0]
    shared_be.write_dram(a_const_addr, bytes(len(a_const_blob)))
    out_a4, _ = ck_a.run(shared_be, x=ones32)
    assert np.array_equal(out_a4["y"], exp_11)


TESTS = (
    test_velta_kernel_dsl,
)
