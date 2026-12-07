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

        @property
        def _dram_write_seq(self) -> int:
            return self._inner._dram_write_seq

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




def test_composable_custom_kernel_in_irgraph() -> None:
    """VEL-27 Slice 2: Composable @velta.kernel via IRGraph.custom_kernel [sim]."""
    from velta.compiler import compile_graph
    from velta.ir import IRGraph
    from velta.isa import Inst, Op
    from velta.kernel import CompiledKernel
    from velta.sanitizer import sanitize_compiled
    from velta.sim import FPGA_DDR4_CFG

    rng = np.random.default_rng(2702)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))

    # Helper kernel: y = silu(x) * scale_const + bias_const (uses kernel DRAM constants + hardware loop)
    scale_val = np.full((1, 64), 1.5, dtype=np.float32)
    bias_val = (rng.standard_normal((1, 64)) * 0.25).astype(np.float32)

    @velta.kernel
    def scaled_silu_bias(k: velta.KernelCtx, rows: int = 1, cols: int = 64) -> None:
        d_x = k.arg("x", (rows, cols), "bf16")
        d_y = k.arg("y", (rows, cols), "bf16", output=True)
        d_sc = k.const(np.broadcast_to(scale_val, (rows, cols)).copy(), "bf16")
        d_bi = k.const(np.broadcast_to(bias_val, (rows, cols)).copy(), "bf16")
        s_x = k.sram((rows, cols), "bf16", bank=0)
        s_sc = k.sram((rows, cols), "bf16", bank=1)
        s_bi = k.sram((rows, cols), "bf16", bank=2)
        s_y = k.sram((rows, cols), "bf16", bank=3)
        k.load(s_x, d_x, slot=0)
        k.load(s_sc, d_sc, slot=1)
        k.load(s_bi, d_bi, slot=2)
        k.wait_dma(mask=(1 << 0) | (1 << 1) | (1 << 2))
        k.silu(s_x, s_y)
        k.wait_comp()
        k.mul(s_y, s_sc, s_y)
        k.wait_comp()
        k.add(s_y, s_bi, s_y)
        k.wait_comp()
        k.store(d_y, s_y, slot=0)
        k.wait_dma(mask=1 << 0)

    def _ref_scaled_silu(x: np.ndarray) -> np.ndarray:
        xf = bf16_round(x)
        sig = 1.0 / (1.0 + np.exp(-xf))
        return bf16_round(bf16_round(bf16_round(xf * sig) * bf16_round(scale_val)) + bf16_round(bias_val))

    # 1. linear -> custom_kernel -> rmsnorm -> linear (0 bank conflicts + numerical parity)
    x1 = bf16_round((rng.standard_normal((1, 64)) * 0.4).astype(np.float32))
    w1_q = quantize((rng.standard_normal((64, 64)) * 0.15).astype(np.float32), "mx8")
    nw1 = bf16_round(np.ones((64,), dtype=np.float32))
    w2_q = quantize((rng.standard_normal((32, 64)) * 0.15).astype(np.float32), "mx8")

    g1 = IRGraph("lin_ck_rms_lin")
    tx1 = g1.input("x", (1, 64), "bf16")
    tw1 = g1.weight("w1", w1_q)
    tnw1 = g1.weight("nw", nw1, dtype="bf16")
    tw2 = g1.weight("w2", w2_q)
    h1 = g1.linear(tx1, tw1, fmt="mx8")
    ck1 = g1.custom_kernel(scaled_silu_bias, [h1])
    assert isinstance(ck1, str)
    rn1 = g1.rmsnorm(ck1, tnw1, eps=1e-5)
    y1 = g1.linear(rn1, tw2, fmt="mx8", out_name="y")
    g1.mark_output(y1)

    cg1 = compile_graph(g1, cfg=EDGE_LPDDR5X_CFG, verify_banks=True)
    assert cg1.bank_proof.verified
    assert ck1 in cg1.sram_alloc.dram_only_outputs
    srep1 = sanitize_compiled(cg1, {"x": x1})
    assert srep1.passed and srep1.bank_conflicts == 0, srep1.format_report()
    be1 = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    cg1.load_into(be1)
    out1, res1 = cg1.execute(be1, {"x": x1})
    assert res1.bank_conflicts == 0
    ref_h1 = bf16_round(x1 @ dequantize(w1_q).T)
    ref_ck1 = _ref_scaled_silu(ref_h1)
    ref_rn1 = ref_ck1 / np.sqrt(np.mean(ref_ck1 ** 2, axis=-1, keepdims=True) + 1e-5)
    ref_y1 = ref_rn1 @ dequantize(w2_q).T
    assert _cos(out1["y"], ref_y1) > 0.9999

    # 2. Live SRAM residual tensor surviving across custom_kernel via automatic flush/spill/reload: y = h + ck(h)
    g2 = IRGraph("residual_across_ck")
    tx2 = g2.input("x", (1, 64), "bf16")
    tw2_a = g2.weight("w1", w1_q)
    th2 = g2.linear(tx2, tw2_a, fmt="mx8")
    tck2 = g2.custom_kernel(scaled_silu_bias, [th2])
    assert isinstance(tck2, str)
    ty2 = g2.add(th2, tck2, out_name="y")
    g2.mark_output(ty2)

    cg2 = compile_graph(g2, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert cg2.bank_proof.verified and cg2.sram_alloc.spill_count >= 1 and cg2.sram_alloc.reload_count >= 1
    srep2 = sanitize_compiled(cg2, {"x": x1})
    assert srep2.passed and srep2.bank_conflicts == 0, srep2.format_report()
    be2 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    cg2.load_into(be2)
    out2, res2 = cg2.execute(be2, {"x": x1})
    assert res2.bank_conflicts == 0
    ref_y2 = bf16_round(ref_h1 + ref_ck1)
    assert _cos(out2["y"], ref_y2) > 0.9999 and np.max(np.abs(out2["y"] - ref_y2)) < 0.05

    # 3. in_out custom kernel inside IRGraph proving strict SSA (original x untouched, z = x + ck_inout(x))
    @velta.kernel
    def inout_double_loop(k: velta.KernelCtx) -> None:
        d_buf = k.arg("buf", (1, 64), "bf16", in_out=True)
        d_two = k.const(np.full((1, 64), 2.0, dtype=np.float32), "bf16")
        s_buf = k.sram((1, 64), "bf16", bank=0)
        s_two = k.sram((1, 64), "bf16", bank=1)
        k.load(s_buf, d_buf, slot=0)
        k.load(s_two, d_two, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))
        with k.loop(2):
            k.mul(s_buf, s_two, s_buf)
            k.wait_comp()
        k.store(d_buf, s_buf, slot=0)
        k.wait_dma(mask=1 << 0)

    x3 = bf16_round((rng.standard_normal((1, 64)) * 0.25).astype(np.float32))
    g3 = IRGraph("inout_strict_ssa")
    tx3 = g3.input("x", (1, 64), "bf16")
    ty3 = g3.custom_kernel(inout_double_loop, [tx3], out_names=["y"])
    assert isinstance(ty3, str)
    tz3 = g3.add(tx3, ty3, out_name="z")
    g3.mark_output(ty3)
    g3.mark_output(tz3)

    cg3 = compile_graph(g3, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert cg3.bank_proof.verified
    srep3 = sanitize_compiled(cg3, {"x": x3})
    assert srep3.passed and srep3.bank_conflicts == 0, srep3.format_report()
    be3 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    cg3.load_into(be3)
    out3, res3 = cg3.execute(be3, {"x": x3})
    assert res3.bank_conflicts == 0
    # Strict SSA: y == 4*x (2 loop iterations of *2), original x untouched so z == x + 4*x == 5*x!
    assert np.array_equal(out3["y"], bf16_round(x3 * 4.0))
    assert np.array_equal(out3["z"], bf16_round(x3 + bf16_round(x3 * 4.0)))
    x3_addr, _, _ = cg3.io_addrs["x"]
    assert np.array_equal(be3.read_bf16(x3_addr, (1, 64)), x3), "in_out kernel mutated original IR input!"

    # 4. Multi-output custom kernel inside IRGraph
    @velta.kernel
    def split_add_sub(k: velta.KernelCtx) -> None:
        d_a = k.arg("a", (1, 64), "bf16")
        d_b = k.arg("b", (1, 64), "bf16")
        d_sum = k.arg("sum_out", (1, 64), "bf16", output=True)
        d_dif = k.arg("dif_out", (1, 64), "bf16", output=True)
        s_a = k.sram((1, 64), "bf16", bank=0)
        s_b = k.sram((1, 64), "bf16", bank=1)
        s_sum = k.sram((1, 64), "bf16", bank=2)
        s_dif = k.sram((1, 64), "bf16", bank=3)
        k.load(s_a, d_a, slot=0)
        k.load(s_b, d_b, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))
        k.add(s_a, s_b, s_sum)
        k.sub(s_a, s_b, s_dif)
        k.wait_comp()
        k.store(d_sum, s_sum, slot=0)
        k.store(d_dif, s_dif, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))

    a4 = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    b4 = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    g4 = IRGraph("multi_out_ck")
    ta4 = g4.input("a", (1, 64), "bf16")
    tb4 = g4.input("b", (1, 64), "bf16")
    outs4 = g4.custom_kernel(split_add_sub, [ta4, tb4], out_names=["s", "d"])
    assert isinstance(outs4, tuple) and len(outs4) == 2
    ts4, td4 = outs4
    tprod4 = g4.mul(ts4, td4, out_name="prod")
    g4.mark_output(ts4)
    g4.mark_output(tprod4)

    cg4 = compile_graph(g4, cfg=EDGE_LPDDR5X_CFG, verify_banks=True)
    assert cg4.bank_proof.verified
    srep4 = sanitize_compiled(cg4, {"a": a4, "b": b4})
    assert srep4.passed and srep4.bank_conflicts == 0, srep4.format_report()
    be4 = SimBackend(dram_mb=4, cfg=EDGE_LPDDR5X_CFG)
    cg4.load_into(be4)
    out4, res4 = cg4.execute(be4, {"a": a4, "b": b4})
    assert res4.bank_conflicts == 0
    assert np.array_equal(out4["s"], bf16_round(a4 + b4))
    assert np.array_equal(out4["prod"], bf16_round(bf16_round(a4 + b4) * bf16_round(a4 - b4)))

    # 5. flash_attn before and after custom_kernel proving fa_consts are reloaded cleanly
    n_h, n_kv, hd, pos, max_ctx = 2, 2, 32, 8, 32
    q5 = bf16_round((rng.standard_normal((n_h, hd)) * 0.25).astype(np.float32))
    kn5 = bf16_round((rng.standard_normal((n_kv, hd)) * 0.25).astype(np.float32))
    vn5 = bf16_round((rng.standard_normal((n_kv, hd)) * 0.25).astype(np.float32))
    kc5 = bf16_round((rng.standard_normal((n_kv, max_ctx, hd)) * 0.25).astype(np.float32))
    vc5 = bf16_round((rng.standard_normal((n_kv, max_ctx, hd)) * 0.25).astype(np.float32))

    @velta.kernel
    def clobber_bank0_scale(k: velta.KernelCtx) -> None:
        d_x = k.arg("x", (n_h, hd), "bf16")
        d_y = k.arg("y", (n_h, hd), "bf16", output=True)
        # Deliberately allocate & overwrite Bank 0 (where fa.consts live!)
        d_junk = k.const(np.full((1, 256), 99.0, dtype=np.float32), "bf16")
        s_junk = k.sram((1, 256), "bf16", bank=0)
        s_x = k.sram((n_h, hd), "bf16", bank=1)
        s_y = k.sram((n_h, hd), "bf16", bank=2)
        k.load(s_junk, d_junk, slot=0)
        k.load(s_x, d_x, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))
        k.copy(s_x, s_y)
        k.wait_comp()
        k.store(d_y, s_y, slot=0)
        k.wait_dma(mask=1 << 0)

    g5 = IRGraph("fa_ck_fa")
    tq5 = g5.input("q", (n_h, hd), "bf16")
    tkn5 = g5.input("kn", (n_kv, hd), "bf16")
    tvn5 = g5.input("vn", (n_kv, hd), "bf16")
    tkc5 = g5.state("kc", (n_kv, max_ctx, hd), dtype="bf16", init=kc5, layout="dram")
    tvc5 = g5.state("vc", (n_kv, max_ctx, hd), dtype="bf16", init=vc5, layout="dram")
    fa_a = g5.flash_attn(tq5, tkn5, tvn5, tkc5, tvc5, n_heads=n_h, n_kv_heads=n_kv, head_dim=hd, pos=pos, max_ctx=max_ctx, store_kv=False, out_name="fa_a")
    ck5 = g5.custom_kernel(clobber_bank0_scale, [fa_a])
    assert isinstance(ck5, str)
    fa_b = g5.flash_attn(ck5, tkn5, tvn5, tkc5, tvc5, n_heads=n_h, n_kv_heads=n_kv, head_dim=hd, pos=pos, max_ctx=max_ctx, store_kv=False, out_name="fa_b")
    g5.mark_output(fa_a)
    g5.mark_output(fa_b)

    cg5 = compile_graph(g5, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert cg5.bank_proof.verified and cg5.sram_alloc.fa_consts_clobbered
    srep5 = sanitize_compiled(cg5, {"q": q5, "kn": kn5, "vn": vn5})
    assert srep5.passed and srep5.bank_conflicts == 0, srep5.format_report()
    be5 = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    cg5.load_into(be5)
    out5, res5 = cg5.execute(be5, {"q": q5, "kn": kn5, "vn": vn5})
    assert res5.bank_conflicts == 0
    # Reference for second flash_attn using fa_a as query
    g5_ref = IRGraph("fa_ref")
    r_q = g5_ref.input("q", (n_h, hd), "bf16")
    r_kn = g5_ref.input("kn", (n_kv, hd), "bf16")
    r_vn = g5_ref.input("vn", (n_kv, hd), "bf16")
    r_kc = g5_ref.state("kc", (n_kv, max_ctx, hd), dtype="bf16", init=kc5, layout="dram")
    r_vc = g5_ref.state("vc", (n_kv, max_ctx, hd), dtype="bf16", init=vc5, layout="dram")
    r_o = g5_ref.flash_attn(r_q, r_kn, r_vn, r_kc, r_vc, n_heads=n_h, n_kv_heads=n_kv, head_dim=hd, pos=pos, max_ctx=max_ctx, store_kv=False, out_name="o")
    g5_ref.mark_output(r_o)
    cg5_ref = compile_graph(g5_ref, cfg=FPGA_DDR4_CFG, verify_banks=True)
    be5_ref = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    cg5_ref.load_into(be5_ref)
    out5_ref, _ = cg5_ref.execute(be5_ref, {"q": out5["fa_a"], "kn": kn5, "vn": vn5})
    assert np.array_equal(out5["fa_b"], out5_ref["o"]), "fa_consts were not reloaded cleanly after custom_kernel!"

    # 6. KernelDef auto-compiles for BOTH 4 MB Edge & 1 MB FPGA; mismatched pre-compiled CompiledKernel raises ValueError
    g6_def = IRGraph("kdef_multi_cfg")
    tx6 = g6_def.input("x", (1, 64), "bf16")
    ty6 = g6_def.custom_kernel(scaled_silu_bias, [tx6], out_names=["y"])
    assert isinstance(ty6, str)
    g6_def.mark_output(ty6)

    for target_cfg in (EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG):
        cg6 = compile_graph(g6_def, cfg=target_cfg, verify_banks=True)
        assert cg6.bank_proof.verified
        be6 = SimBackend(dram_mb=4, cfg=target_cfg)
        cg6.load_into(be6)
        o6, r6 = cg6.execute(be6, {"x": x1})
        assert r6.bank_conflicts == 0 and np.array_equal(o6["y"], _ref_scaled_silu(x1))

    ck_edge_only = scaled_silu_bias.compile(cfg=EDGE_LPDDR5X_CFG)
    g6_pre = IRGraph("precompiled_mismatch")
    tx6p = g6_pre.input("x", (1, 64), "bf16")
    ty6p = g6_pre.custom_kernel(ck_edge_only, [tx6p], out_names=["y"])
    assert isinstance(ty6p, str)
    g6_pre.mark_output(ty6p)
    try:
        compile_graph(g6_pre, cfg=FPGA_DDR4_CFG)
        raise AssertionError("Expected ValueError for mismatched pre-compiled CompiledKernel cfg")
    except ValueError as exc:
        assert "incompatible" in str(exc)

    # 7. Reject non-trailing Op.HALT and unrelocatable DRAM addresses cleanly
    bad_halt = CompiledKernel(
        name="bad_halt",
        program=ck_edge_only.program,
        insts=(Inst(Op.HALT), Inst(Op.WAIT), Inst(Op.HALT)),
        dram_used=ck_edge_only.dram_used,
        dram_images=ck_edge_only.dram_images,
        io_addrs=ck_edge_only.io_addrs,
        args=ck_edge_only.args,
        outputs=ck_edge_only.outputs,
        bank_proof=ck_edge_only.bank_proof,
        cfg=EDGE_LPDDR5X_CFG,
        _inputs=ck_edge_only._inputs,
    )
    g_bh = IRGraph("bad_halt_g")
    t_bh = g_bh.custom_kernel(bad_halt, [g_bh.input("x", (1, 64), "bf16")])
    assert isinstance(t_bh, str)
    g_bh.mark_output(t_bh)
    try:
        compile_graph(g_bh, cfg=EDGE_LPDDR5X_CFG)
        raise AssertionError("Expected ValueError for non-trailing Op.HALT")
    except ValueError as exc:
        assert "HALT" in str(exc)

    # 8. Regression (Fix 1): custom_kernel producing u32 gather_idx -> gather_linear
    sel_rows = np.array([2, 0, 3, 1], dtype=np.uint32)

    @velta.kernel
    def emit_gather_indices(k: velta.KernelCtx) -> None:
        d_src = k.const(sel_rows, "u32")
        d_idx = k.arg("idx", (4,), "u32", output=True)
        s_idx = k.sram((4,), "u32", bank=0)
        k.load(s_idx, d_src, slot=0)
        k.wait_dma(slot=0)
        k.store(d_idx, s_idx, slot=0)
        k.wait_dma(slot=0)

    x_gl = bf16_round((rng.standard_normal((1, 64)) * 0.4).astype(np.float32))
    w_gl = quantize((rng.standard_normal((8, 64)) * 0.25).astype(np.float32), "mx8")
    g_gl = IRGraph("ck_u32_gather_linear")
    tx_gl = g_gl.input("x", (1, 64), "bf16")
    tw_gl = g_gl.weight("w_tab", w_gl)
    tidx_gl = g_gl.custom_kernel(emit_gather_indices, [], out_names=["idx"])
    assert isinstance(tidx_gl, str)
    ty_gl = g_gl.gather_linear(tx_gl, tw_gl, tidx_gl, fmt="mx8", out_name="y")
    g_gl.mark_output(ty_gl)

    cg_gl = compile_graph(g_gl, cfg=FPGA_DDR4_CFG, verify_banks=True)
    assert cg_gl.bank_proof.verified
    srep_gl = sanitize_compiled(cg_gl, {"x": x_gl})
    assert srep_gl.passed and srep_gl.bank_conflicts == 0 and srep_gl.uninit_reads == 0, srep_gl.format_report()
    be_gl = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
    cg_gl.load_into(be_gl)
    out_gl, res_gl = cg_gl.execute(be_gl, {"x": x_gl})
    assert res_gl.bank_conflicts == 0
    ref_gl = x_gl @ dequantize(w_gl)[sel_rows, :].T
    assert _cos(out_gl["y"], ref_gl) > 0.9999 and np.max(np.abs(out_gl["y"] - ref_gl)) < 0.05

    # 9. Regression (Fix 2): Deferred KernelDef with swapped or wrong output arg names raises ValueError
    for bad_outs in (
        [("dif_out", (1, 64), "bf16"), ("sum_out", (1, 64), "bf16")],
        [("wrong_a", (1, 64), "bf16"), ("wrong_b", (1, 64), "bf16")],
    ):
        g_sw = IRGraph("deferred_bad_out_names")
        ta_sw = g_sw.input("a", (1, 64), "bf16")
        tb_sw = g_sw.input("b", (1, 64), "bf16")
        o_sw = g_sw.custom_kernel(split_add_sub, [ta_sw, tb_sw], outputs=bad_outs)
        assert isinstance(o_sw, tuple)
        g_sw.mark_output(o_sw[0])
        try:
            compile_graph(g_sw, cfg=FPGA_DDR4_CFG)
            raise AssertionError(f"Expected ValueError for mismatched deferred outputs {bad_outs}")
        except ValueError as exc:
            assert "output names" in str(exc)

    # 10. Regression (Fix 3): OOB DMA_GATHER in custom_kernel fails relocation bounds check
    x_buf = ck_edge_only.args["x"]
    bad_gather = CompiledKernel(
        name="bad_gather",
        program=ck_edge_only.program,
        insts=(
            Inst(
                op=Op.DMA_GATHER,
                slot=0,
                fmt=0,
                sram_addr=0,
                dram_addr=x_buf.addr,
                size=(1 << 12) | (x_buf.nbytes + 64),
                stride=64,
            ),
            Inst(op=Op.HALT),
        ),
        dram_used=ck_edge_only.dram_used,
        dram_images=ck_edge_only.dram_images,
        io_addrs=ck_edge_only.io_addrs,
        args=ck_edge_only.args,
        outputs=ck_edge_only.outputs,
        bank_proof=ck_edge_only.bank_proof,
        cfg=EDGE_LPDDR5X_CFG,
        _inputs=ck_edge_only._inputs,
    )
    g_bg = IRGraph("bad_gather_g")
    t_bg = g_bg.custom_kernel(bad_gather, [g_bg.input("x", (1, 64), "bf16")])
    assert isinstance(t_bg, str)
    g_bg.mark_output(t_bg)
    try:
        compile_graph(g_bg, cfg=EDGE_LPDDR5X_CFG)
        raise AssertionError("Expected ValueError for OOB DMA_GATHER")
    except ValueError as exc:
        assert "DMA_GATHER" in str(exc)

    # 11. Regression (Fix 5): Oversized (384, 256) bf16 custom_kernel -> update_state(dram_state) on 256 KB SRAM
    from velta.sim import TileConfig

    cfg_256k = TileConfig(name="tiny-256kb", sram_kb=256, sram_banks=8)
    st_init = bf16_round((rng.standard_normal((384, 256)) * 0.25).astype(np.float32))
    x_lin_ov = bf16_round((rng.standard_normal((1, 32)) * 0.2).astype(np.float32))
    w_lin_ov = quantize((rng.standard_normal((32, 32)) * 0.1).astype(np.float32), "mx8")

    @velta.kernel
    def oversized_add_one(k: velta.KernelCtx) -> None:
        d_in = k.arg("src", (384, 256), "bf16")
        d_out = k.arg("dst", (384, 256), "bf16", output=True)
        d_one = k.const(np.ones((32, 256), dtype=np.float32), "bf16")
        s_in = k.sram((32, 256), "bf16", bank=0)
        s_one = k.sram((32, 256), "bf16", bank=1)
        s_out = k.sram((32, 256), "bf16", bank=2)
        k.load(s_one, d_one, slot=1)
        k.wait_dma(slot=1)
        tile_bytes = 32 * 256 * 2
        for t_idx in range(384 // 32):
            off = t_idx * tile_bytes
            k.load(s_in, d_in.slice(off, (32, 256), "bf16"), slot=0)
            k.wait_dma(slot=0)
            k.add(s_in, s_one, s_out)
            k.wait_comp()
            k.store(d_out.slice(off, (32, 256), "bf16"), s_out, slot=0)
            k.wait_dma(slot=0)

    g_ov = IRGraph("oversized_ck_dram_state")
    tx_ov = g_ov.input("x_lin", (1, 32), "bf16")
    tw_ov = g_ov.weight("w_lin", w_lin_ov)
    tst_ov = g_ov.state("big_st", (384, 256), dtype="bf16", init=st_init, layout="dram")
    tlin_ov = g_ov.linear(tx_ov, tw_ov, fmt="mx8", out_name="yl")
    tck_ov = g_ov.custom_kernel(oversized_add_one, [tst_ov])
    assert isinstance(tck_ov, str)
    g_ov.update_state(tst_ov, tck_ov)
    g_ov.mark_output(tlin_ov)

    cg_ov = compile_graph(g_ov, cfg=cfg_256k, verify_banks=True)
    # 256 KB with uses_w_pp=True -> act_limit = 131008 B; (384, 256) bf16 = 196608 B > act_limit
    assert cg_ov.sram_alloc.sram_plan.act_limit == 128 * 1024
    assert cg_ov.bank_proof.verified
    srep_ov = sanitize_compiled(cg_ov, {"x_lin": x_lin_ov})
    assert srep_ov.passed and srep_ov.bank_conflicts == 0, srep_ov.format_report()
    be_ov = SimBackend(dram_mb=4, cfg=cfg_256k)
    cg_ov.load_into(be_ov)
    _, res_ov = cg_ov.execute(be_ov, {"x_lin": x_lin_ov})
    assert res_ov.bank_conflicts == 0
    st_addr_ov, _, _ = cg_ov.io_addrs["big_st"]
    st_after_ov = be_ov.read_bf16(st_addr_ov, (384, 256))
    assert np.array_equal(st_after_ov, bf16_round(st_init + 1.0)), "Oversized dram_state update mismatch!"

    # Also verify WAR-safe swap of two oversized (384, 256) bf16 states on 256 KB SRAM
    st_sw_a = bf16_round(np.full((384, 256), 1.5, dtype=np.float32))
    st_sw_b = bf16_round(np.full((384, 256), -2.25, dtype=np.float32))
    g_ov_sw = IRGraph("oversized_state_swap")
    tx_sw = g_ov_sw.input("x_lin", (1, 32), "bf16")
    tw_sw = g_ov_sw.weight("w_lin", w_lin_ov)
    ta_st = g_ov_sw.state("st_a", (384, 256), dtype="bf16", init=st_sw_a, layout="dram")
    tb_st = g_ov_sw.state("st_b", (384, 256), dtype="bf16", init=st_sw_b, layout="dram")
    tl_sw = g_ov_sw.linear(tx_sw, tw_sw, fmt="mx8", out_name="yl")
    g_ov_sw.update_state(ta_st, tb_st)
    g_ov_sw.update_state(tb_st, ta_st)
    g_ov_sw.mark_output(tl_sw)

    cg_ov_sw = compile_graph(g_ov_sw, cfg=cfg_256k, verify_banks=True)
    assert cg_ov_sw.bank_proof.verified
    assert sanitize_compiled(cg_ov_sw, {"x_lin": x_lin_ov}).passed
    be_ov_sw = SimBackend(dram_mb=4, cfg=cfg_256k)
    cg_ov_sw.load_into(be_ov_sw)
    _, res_ov_sw = cg_ov_sw.execute(be_ov_sw, {"x_lin": x_lin_ov})
    assert res_ov_sw.bank_conflicts == 0
    assert np.array_equal(be_ov_sw.read_bf16(cg_ov_sw.io_addrs["st_a"][0], (384, 256)), st_sw_b)
    assert np.array_equal(be_ov_sw.read_bf16(cg_ov_sw.io_addrs["st_b"][0], (384, 256)), st_sw_a)

    # 12. Regression: mark_output(st) + update_state(st, ck_out) + custom_kernel([st]) across sram, dram, and oversized dram
    @velta.kernel
    def add_one_small(k: velta.KernelCtx) -> None:
        d_in = k.arg("src", (1, 64), "bf16")
        d_out = k.arg("dst", (1, 64), "bf16", output=True)
        d_one = k.const(np.ones((1, 64), dtype=np.float32), "bf16")
        s_in = k.sram((1, 64), "bf16", bank=0)
        s_one = k.sram((1, 64), "bf16", bank=1)
        s_out = k.sram((1, 64), "bf16", bank=2)
        k.load(s_in, d_in, slot=0)
        k.load(s_one, d_one, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))
        k.add(s_in, s_one, s_out)
        k.wait_comp()
        k.store(d_out, s_out, slot=0)
        k.wait_dma(slot=0)

    st_sm_init = bf16_round((rng.standard_normal((1, 64)) * 0.5 + 2.0).astype(np.float32))
    for lay in ("sram", "dram"):
        g_so = IRGraph(f"state_out_upd_ck_{lay}")
        tst_so = g_so.state("st", (1, 64), dtype="bf16", init=st_sm_init, layout=lay)
        tck_so = g_so.custom_kernel(add_one_small, [tst_so])
        assert isinstance(tck_so, str)
        g_so.update_state(tst_so, tck_so)
        g_so.mark_output(tst_so)
        g_so.mark_output(tck_so)

        cg_so = compile_graph(g_so, cfg=FPGA_DDR4_CFG, verify_banks=True)
        assert cg_so.bank_proof.verified
        assert sanitize_compiled(cg_so).passed
        be_so = SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG)
        cg_so.load_into(be_so)
        out_so, res_so = cg_so.execute(be_so)
        assert res_so.bank_conflicts == 0
        # Snapshot output must equal pre-update initial state; updated state and ck_out must equal st_init + 1.0
        assert np.array_equal(out_so["st"], st_sm_init), f"{lay}: pre-update state snapshot mismatch!"
        assert np.array_equal(out_so[tck_so], bf16_round(st_sm_init + 1.0)), f"{lay}: ck read zeros instead of live state!"
        st_so_addr, _, _ = cg_so.io_addrs["st"]
        assert np.array_equal(be_so.read_bf16(st_so_addr, (1, 64)), bf16_round(st_sm_init + 1.0))

    # Oversized layout="dram" state BOTH marked as output AND updated by custom_kernel on 256 KB SRAM (uses_w_pp=True)
    g_ov_snap = IRGraph("oversized_state_out_upd_ck")
    tx_sn = g_ov_snap.input("x_lin", (1, 32), "bf16")
    tw_sn = g_ov_snap.weight("w_lin", w_lin_ov)
    tst_sn = g_ov_snap.state("big_st", (384, 256), dtype="bf16", init=st_init, layout="dram")
    tl_sn = g_ov_snap.linear(tx_sn, tw_sn, fmt="mx8", out_name="yl")
    tck_sn = g_ov_snap.custom_kernel(oversized_add_one, [tst_sn])
    assert isinstance(tck_sn, str)
    g_ov_snap.update_state(tst_sn, tck_sn)
    g_ov_snap.mark_output(tl_sn)
    g_ov_snap.mark_output(tst_sn)

    cg_sn = compile_graph(g_ov_snap, cfg=cfg_256k, verify_banks=True)
    assert cg_sn.sram_alloc.sram_plan.act_limit == 128 * 1024
    assert cg_sn.bank_proof.verified
    assert sanitize_compiled(cg_sn, {"x_lin": x_lin_ov}).passed
    be_sn = SimBackend(dram_mb=4, cfg=cfg_256k)
    cg_sn.load_into(be_sn)
    out_sn, res_sn = cg_sn.execute(be_sn, {"x_lin": x_lin_ov})
    assert res_sn.bank_conflicts == 0
    assert np.array_equal(out_sn["big_st"], st_init), "Oversized pre-update state snapshot mismatch!"
    assert np.array_equal(
        be_sn.read_bf16(cg_sn.io_addrs["big_st"][0], (384, 256)), bf16_round(st_init + 1.0)
    ), "Oversized updated state read zeros instead of live state!"


def test_vel28_slice1_kernel_regressions() -> None:
    """VEL-28 Slice 1: Custom backend without _dram_write_seq, integer ctx.const u32 inference."""
    c_bias = bf16_round(np.full((32,), 3.5, dtype=np.float32))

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

    ck = add_const_k.compile(cfg=EDGE_LPDDR5X_CFG)
    const_addr = ck.dram_images[0][0]

    class _NoSeqBackend:
        def __init__(self, inner: SimBackend) -> None:
            self._inner = inner
            self.cfg = inner.cfg

        def write_dram(self, addr: int, data: bytes) -> None:
            self._inner.write_dram(addr, data)

        def read_dram(self, addr: int, size: int) -> bytes:
            return self._inner.read_dram(addr, size)

        def execute(self, program: bytes, dram_used: int):
            return self._inner.execute(program, dram_used)

    be = _NoSeqBackend(SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG))
    x1 = bf16_round(np.ones((32,), dtype=np.float32))
    x2 = bf16_round(np.full((32,), 2.0, dtype=np.float32))
    out1, _ = ck.run(be, x=x1)
    assert np.array_equal(out1["y"], bf16_round(x1 + c_bias))
    # Externally clobber constant DRAM on a backend without _dram_write_seq
    be.write_dram(const_addr, bytes(len(ck.dram_images[0][1])))
    out2, _ = ck.run(be, x=x2)
    assert np.array_equal(out2["y"], bf16_round(x2 + c_bias)), "Stale constant cache on backend without _dram_write_seq!"

    # Integer array passed to ctx.const without explicit dtype infers u32
    @velta.kernel
    def int_const_k(k: velta.KernelCtx) -> None:
        tab = k.arg("tab", (8, 32), "bf16")
        idx_d = k.const(np.array([5, 2, 0, 7], dtype=np.int32))
        assert idx_d.dtype == "u32"
        out_d = k.arg("out", (4, 32), "bf16", output=True)
        s_idx = k.sram((4,), "u32", bank=0)
        s_out = k.sram((4, 32), "bf16", bank=1)
        k.load(s_idx, idx_d, slot=0)
        k.wait_dma()
        k.gather(s_out, tab, s_idx, 64, slot=1)
        k.wait_dma()
        k.store(out_d, s_out, slot=0)
        k.wait_dma()

    ck_int = int_const_k.compile(cfg=EDGE_LPDDR5X_CFG)
    tab_np = bf16_round(np.arange(8 * 32, dtype=np.float32).reshape(8, 32))
    out_int, res_int = ck_int.run(SimBackend(dram_mb=1, cfg=EDGE_LPDDR5X_CFG), tab=tab_np)
    assert res_int.bank_conflicts == 0
    assert np.array_equal(out_int["out"], tab_np[[5, 2, 0, 7]])


TESTS = (
    test_velta_kernel_dsl,
    test_composable_custom_kernel_in_irgraph,
    test_vel28_slice1_kernel_regressions,
)
