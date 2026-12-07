"""Profiler, hardware sanitizer fault-injection, `velta verify` CLI, and doc-snippet tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import numpy as np

import velta
from tests import ROOT
from velta.sim import EDGE_LPDDR5X_CFG, RTL_EXACT_CFG


def test_profiler_sanitizer_and_verify_cli() -> None:
    """VEL-21 Slice 2: Profiler, static+dynamic hardware sanitizer, and 1-command verify CLI [sim]."""
    import os
    import subprocess
    import sys
    from velta.compiler import CompiledGraph, _encode_typed, compile_graph
    from velta.ir import IRGraph
    from velta.isa import Inst, Op, VecOp, WAIT_COMP, WAIT_DMA, encode_program
    from velta.profiler import profile_compiled, profile_program
    from velta.quant import pack_blocks, quantize
    from velta.sanitizer import DynamicSanitizer, sanitize_program, sanitize_static
    from velta.sim import TileSim
    from velta.verify import verify_target
    from velta.weights import resolve_model_path

    has_torch = importlib.util.find_spec("torch") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_smollm = has_transformers and resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is not None

    # 0. Pure-NumPy import isolation check (import velta MUST NEVER import torch)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    iso = subprocess.run(
        [sys.executable, "-c", "import sys, velta; assert 'torch' not in sys.modules; assert len(velta.CANONICAL_OPS) == 27; assert callable(velta.sanitize_compiled) and callable(velta.verify_kernel)"],
        capture_output=True, text=True, check=False, env=env,
    )
    assert iso.returncode == 0, f"Pure-NumPy import check failed: {iso.stderr}"

    # 1a. Profiler on CompiledGraph with pc_spans IR attribution
    rng = np.random.default_rng(21)
    g = IRGraph("prof_mlp")
    x_t = g.input("x", (1, 64), "bf16")
    w1_t = g.weight("w1", rng.standard_normal((128, 64)).astype(np.float32) * 0.1)
    w2_t = g.weight("w2", rng.standard_normal((64, 128)).astype(np.float32) * 0.1)
    h1 = g.silu(g.linear(x_t, w1_t))
    y_t = g.linear(h1, w2_t)
    g.mark_output(y_t)
    cg = compile_graph(g, cfg=EDGE_LPDDR5X_CFG, linear_fmt="mx8")
    assert len(cg.pc_spans) >= 2, f"Expected pc_spans recorded on CompiledGraph, got {cg.pc_spans}"

    x_in = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
    prep = profile_compiled(cg, {"x": x_in})
    assert prep.tag == "[sim]" and prep.cycles > 0 and prep.insts > 0
    assert prep.dram_bw_gbs > 0.0 and prep.dram_bw_pct_roofline > 0.0
    assert prep.icache_misses >= 1 and prep.bank_conflicts == 0
    assert any(":" in h.label for h in prep.hotspots), f"Expected IR op labels in hotspots: {prep.hotspots}"
    tbl = prep.format_table(top=5)
    assert "[sim]" in tbl and "Top-" in tbl and "I-Cache:" in tbl
    jdict = json.loads(prep.to_json())
    assert jdict["cycles"] == prep.cycles and len(jdict["hotspots"]) == len(prep.hotspots)
    ctrace = prep.to_chrome_trace()
    assert ctrace["displayTimeUnit"] == "ns"
    x_evs = [e for e in ctrace["traceEvents"] if e.get("ph") == "X"]
    assert len(x_evs) == len(prep.events) and len(x_evs) > 0
    for ev in x_evs[:5]:
        assert ev["pid"] == 0 and isinstance(ev["tid"], int)
        assert {"pc", "bytes", "flops", "bank_mask"}.issubset(ev["args"].keys())

    # 1b. Profiler on @velta.kernel with double-buffered DMA/MAC overlap
    @velta.kernel
    def overlap_gemm(k: velta.KernelCtx):
        x_d = k.arg("x", (8, 64), "bf16")
        w0_d = k.arg("w0", (64, 64), "mx8")
        w1_d = k.arg("w1", (64, 64), "mx8")
        out_d = k.arg("out", (8, 64), "bf16", output=True)
        sx = k.sram((8, 64), "bf16", bank=0)
        sw0 = k.sram((64, 64), "mx8", bank=1)
        sw1 = k.sram((64, 64), "mx8", bank=2)
        so0 = k.sram((8, 64), "bf16", bank=3)
        so1 = k.sram((8, 64), "bf16", bank=4)
        k.load(sx, x_d, slot=0)
        k.load(sw0, w0_d, slot=0)
        k.wait_dma(slot=0)
        # Overlap DMA loading w1 into bank 2 while MAC computes w0 on banks 0,1,3
        k.load(sw1, w1_d, slot=1)
        k.matmul(sx, sw0, so0)
        k.wait_dma(slot=1)
        k.wait_comp()
        k.matmul(sx, sw1, so1)
        k.wait_comp()
        k.store(out_d, so1, slot=2)
        k.wait_dma(slot=2)

    ck = overlap_gemm.compile(cfg=RTL_EXACT_CFG)
    k_inputs = {
        "x": rng.standard_normal((8, 64)).astype(np.float32) * 0.2,
        "w0": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
        "w1": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
    }
    krep = profile_compiled(ck, k_inputs)
    assert krep.cycles > 0 and krep.dma_pct > 0 and krep.mac_pct > 0
    assert krep.overlap_pct > 0 and krep.bank_conflicts == 0

    # 2. Hardware Sanitizer fault-injection suite
    cfg = RTL_EXACT_CFG
    sram_bytes = cfg.sram_kb * 1024
    bank_sz = cfg.sram_bank_bytes

    # 2a. Valid CompiledGraph and @velta.kernel pass cleanly
    cg_dram = bytearray(max(cg.dram_used, 64))
    for addr, blob in cg.dram_images:
        cg_dram[addr : addr + len(blob)] = blob
    x_addr, x_shp, x_dt = cg.io_addrs["x"]
    raw_x = _encode_typed(x_in.reshape(x_shp), x_dt)
    cg_dram[x_addr : x_addr + len(raw_x)] = raw_x
    s_valid_cg = sanitize_program(cg.program, cg_dram, EDGE_LPDDR5X_CFG)
    assert s_valid_cg.passed and s_valid_cg.bank_conflicts == 0 and s_valid_cg.oob_count == 0
    assert s_valid_cg.uninit_reads == 0 and s_valid_cg.nan_count == 0 and s_valid_cg.inf_count == 0

    ck_dram = bytearray(max(ck.dram_used, 64))
    for addr, blob in ck.dram_images:
        ck_dram[addr : addr + len(blob)] = blob
    for nm, val in k_inputs.items():
        buf = ck.args[nm]
        raw_v = pack_blocks(quantize(val, buf.dtype)) if buf.dtype == "mx8" else _encode_typed(val, buf.dtype)
        ck_dram[buf.addr : buf.addr + len(raw_v)] = raw_v
    s_valid_ck = sanitize_program(ck.program, ck_dram, cfg)
    assert s_valid_ck.passed, s_valid_ck.format_report()

    # 2b. Deliberate bank conflict (DMA_LOAD to bank 0 + MATMUL reading bank 0 without WAIT_DMA)
    bc_dram = bytearray(8192)
    bc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=256),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=bank_sz, dram_addr=256, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x3),
        # Concurrent DMA into bank 0 (offset 512) while MATMUL reads bank 0 (offset 0)
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=512, dram_addr=512, size=2048),
        Inst(op=Op.MATMUL_BF16, dst=2 * bank_sz, src0=0, src1=bank_sz, dim0=4, dim1=4, dim2=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    bc_static = sanitize_static(bc_prog, cfg, dram_bytes=len(bc_dram))
    assert not bc_static.passed and bc_static.bank_conflicts >= 1
    assert any(f.kind == "bank_conflict" for f in bc_static.findings)
    dyn_bc = DynamicSanitizer(cfg)
    sim_bc = TileSim(dram_mb=0, cfg=cfg)
    sim_bc.dram = bytearray(bc_dram)
    sim_bc.run(bc_prog, sanitizer=dyn_bc)
    assert dyn_bc.bank_conflicts >= 1 and any(f.kind == "bank_conflict" for f in dyn_bc.findings)
    bc_both = sanitize_program(bc_prog, bc_dram, cfg)
    assert not bc_both.passed and bc_both.bank_conflicts >= 1

    # 2c. Deliberate static DRAM OOB + dynamic DMA_GATHER DRAM OOB
    oob_dram_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=1024, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    oob_s = sanitize_program(oob_dram_prog, bytearray(512), cfg)
    assert not oob_s.passed and oob_s.oob_count >= 1
    assert any(f.kind == "dram_oob" for f in oob_s.findings)

    gather_dram = bytearray(256)
    gather_dram[0:8] = np.array([0, 99], dtype="<u4").tobytes()  # row 99 * 32B = 3168B > 256B!
    gather_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=16),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.DMA_GATHER, slot=1, sram_addr=bank_sz, dram_addr=0, size=(2 << 12) | 32, stride=0),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    g_static = sanitize_static(gather_prog, cfg, dram_bytes=len(gather_dram))
    assert g_static.passed, f"Static gather check should pass before runtime idx OOB: {g_static.format_report()}"
    g_dyn = sanitize_program(gather_prog, gather_dram, cfg)
    assert not g_dyn.passed and g_dyn.dynamic_checked and g_dyn.oob_count >= 1
    assert any(f.kind == "dram_oob" for f in g_dyn.findings)

    # 2d. Deliberate SRAM OOB
    sram_oob_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=sram_bytes - 16, dram_addr=0, size=64),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_soob = sanitize_program(sram_oob_prog, bytearray(1024), cfg)
    assert not s_soob.passed and s_soob.oob_count >= 1
    assert any(f.kind == "sram_oob" for f in s_soob.findings)

    # 2e. Deliberate uninitialized SRAM read (VEC + DMA_STORE)
    uninit_prog = encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=64, src0=0, dim0=1, dim1=16),
        Inst(op=Op.WAIT, flags=WAIT_COMP),
        Inst(op=Op.DMA_STORE, slot=0, sram_addr=512, dram_addr=0, size=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_uninit = sanitize_program(uninit_prog, bytearray(1024), cfg)
    assert not s_uninit.passed and s_uninit.uninit_reads >= 2
    assert any(f.kind == "uninit_sram_read" for f in s_uninit.findings)

    # 2f. Deliberate NaN / Inf propagation through VEC_ADD into SRAM & DRAM output
    nan_dram = bytearray(1024)
    a_bits = np.array([0x7FC0, 0x7F80, 0x3F80, 0xFF80, 0x3F80, 0x3F80, 0x3F80, 0x3F80], dtype="<u2")  # 1 NaN, 2 Inf
    b_bits = np.full(8, 0x3F80, dtype="<u2")  # 1.0 in BF16
    nan_dram[0:16] = a_bits.tobytes()
    nan_dram[16:32] = b_bits.tobytes()
    nan_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=64, src0=0, src1=16, dim0=1, dim1=8),
        Inst(op=Op.WAIT, flags=WAIT_COMP),
        Inst(op=Op.DMA_STORE, slot=1, sram_addr=64, dram_addr=64, size=16),
        Inst(op=Op.WAIT, flags=WAIT_DMA),
        Inst(op=Op.HALT),
    ])
    s_nan = sanitize_program(nan_prog, nan_dram, cfg, output_slices=[("y", 64, 16, "bf16")])
    assert not s_nan.passed and s_nan.nan_count > 0 and s_nan.inf_count > 0
    assert any(f.kind == "nan_inf" for f in s_nan.findings)

    # 2g. Deliberate alignment, invalid dim, missing HALT, and bad program format
    bad_align = sanitize_static(encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=64, src0=1, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_align.passed and any(f.kind == "alignment" and f.severity == "ERROR" for f in bad_align.findings)

    bad_k = sanitize_static(encode_program([
        Inst(op=Op.MATMUL_MX8, dst=2 * bank_sz, src0=0, src1=bank_sz, dim0=1, dim1=32, dim2=17),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_k.passed and any(f.kind == "invalid_dim" for f in bad_k.findings)

    bad_rope = sanitize_static(encode_program([
        Inst(op=Op.ROPE, dst=bank_sz, src0=0, src1=64, dim0=2, dim1=15),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_rope.passed and any(f.kind == "invalid_dim" for f in bad_rope.findings)

    no_halt = sanitize_static(encode_program([Inst(op=Op.WAIT, flags=WAIT_COMP)]), cfg)
    assert not no_halt.passed and any(f.kind == "missing_halt" for f in no_halt.findings)

    bad_fmt = sanitize_static(b"\x00" * 10, cfg)
    assert not bad_fmt.passed and any(f.kind == "program_format" for f in bad_fmt.findings)

    # 3. 1-Command Verification (`verify_target`) across architectures (optional torch/HF)
    if has_torch:
        targets = (("qwen3.5", "bf16"), ("dit", "mx8"), ("cnn", "bf16"))
        if has_smollm:
            targets = (("smollm", "mx8"),) + targets
        for tgt, fmt in targets:
            vr = verify_target(tgt, fmt=fmt, cfg=RTL_EXACT_CFG)
            assert vr.passed, f"verify_target({tgt!r}, fmt={fmt!r}) failed:\n{vr.format_table()}"
            assert vr.bank_conflicts_static == 0 and vr.bank_conflicts_runtime == 0
            assert vr.sanitizer_passed and vr.cosine >= 0.99 and "[sim]" in vr.tags
    else:
        print("SKIP: PyTorch not installed; skipping verify_target & torch CLI subtests")

    # 4. Real CLI subprocess tests (pure-NumPy .vbin sanitize + optional torch profile/sanitize/verify)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        trace_p = tdp / "dit_trace.json"
        prof_p = tdp / "dit_prof.json"
        ver_p = tdp / "smollm_verify.json"
        bad_vbin = tdp / "bad_bc.vbin"
        bad_vbin.write_bytes(bc_prog)

        r_san_bad = subprocess.run(
            [sys.executable, "-m", "velta", "sanitize", "--target", str(bad_vbin), "--profile", "rtl-exact"],
            capture_output=True, text=True, check=False, env=env,
        )
        assert r_san_bad.returncode == 1 and "FAIL" in r_san_bad.stdout and "bank_conflict" in r_san_bad.stdout

        if has_torch:
            r_prof = subprocess.run(
                [sys.executable, "-m", "velta", "profile", "--target", "dit", "--fmt", "mx8",
                 "--chrome-trace", str(trace_p), "--json", str(prof_p)],
                capture_output=True, text=True, check=False, env=env,
            )
            assert r_prof.returncode == 0 and "[sim]" in r_prof.stdout, r_prof.stderr
            assert trace_p.is_file() and json.loads(trace_p.read_text())["displayTimeUnit"] == "ns"
            assert prof_p.is_file() and json.loads(prof_p.read_text())["cycles"] > 0

            r_san = subprocess.run(
                [sys.executable, "-m", "velta", "sanitize", "--target", "dit", "--fmt", "mx8"],
                capture_output=True, text=True, check=False, env=env,
            )
            assert r_san.returncode == 0 and "PASS" in r_san.stdout, r_san.stderr

            if has_smollm:
                r_ver = subprocess.run(
                    [sys.executable, "-m", "velta", "verify", "--target", "smollm", "--fmt", "mx8", "--json", str(ver_p)],
                    capture_output=True, text=True, check=False, env=env,
                )
                assert r_ver.returncode == 0 and "[sim]" in r_ver.stdout and "PASS" in r_ver.stdout, r_ver.stderr
                assert ver_p.is_file() and json.loads(ver_p.read_text())["passed"] is True

    # 5. Adversarial regressions (ULP NaN/Inf/len, overflow verify, stateful slices, interval overlap, subop dedup)
    import math as _math
    import struct as _struct
    import types as _types
    from velta.verify import _raw_ulp_diff, output_slices_for_graph, resolve_target

    # 5a. _raw_ulp_diff corner cases (BF16 + FP32)
    u16 = lambda v: _struct.pack("<H", v)
    u32 = lambda v: _struct.pack("<I", v)
    assert _raw_ulp_diff(u16(0x7FC0), u16(0x7FC0), "bf16") == 0xFFFF   # NaN == NaN -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0x7F7F), "bf16") == 0xFFFF   # +Inf vs max finite -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0xFF80), "bf16") == 0xFFFF   # +Inf vs -Inf -> sentinel
    assert _raw_ulp_diff(u16(0x7F80), u16(0x7F80), "bf16") == 0        # +Inf == +Inf -> 0
    assert _raw_ulp_diff(u16(0x0000), u16(0x8000), "bf16") == 0        # +0.0 vs -0.0 -> 0
    assert _raw_ulp_diff(u16(0xBF80), u16(0xBF81), "bf16") == 1        # -1.0 vs -1.0078125 -> 1 ULP
    assert _raw_ulp_diff(u32(0x7FC00000), u32(0x7FC00000), "fp32") == 0x7FFFFFFF
    assert _raw_ulp_diff(u32(0x7F800000), u32(0x7F7FFFFF), "fp32") == 0x7FFFFFFF
    assert _raw_ulp_diff(u32(0x00000000), u32(0x80000000), "fp32") == 0
    assert _raw_ulp_diff(u32(0xBF800000), u32(0xBF800001), "fp32") == 1
    try:
        _raw_ulp_diff(u16(0x3F80), u16(0x3F80) * 2, "bf16")
        raise AssertionError("Expected ValueError for mismatched ULP buffer lengths")
    except ValueError:
        pass

    # 5b/5c. Torch-dependent verify_target overflow & stateful qwen3.5 output slices
    if has_torch:
        import torch as _torch
        import torch.nn as _nn

        class _OverflowMod(_nn.Module):
            def forward(self, x: _torch.Tensor) -> _torch.Tensor:
                return (x * 1e38) * 1e38

        _ov_mod_name = "_velta_test_overflow_target"
        _ov_pkg = _types.ModuleType(_ov_mod_name)
        _ov_pkg.make_overflow = lambda: (_OverflowMod().eval(), (_torch.ones(1, 8),))
        sys.modules[_ov_mod_name] = _ov_pkg
        try:
            vr_ov = verify_target(f"{_ov_mod_name}:make_overflow", fmt="bf16", cfg=RTL_EXACT_CFG)
            assert not vr_ov.passed and vr_ov.cosine == 0.0 and _math.isinf(vr_ov.max_abs_err)
        finally:
            sys.modules.pop(_ov_mod_name, None)

        _, q_vel, q_steps, _ = resolve_target("qwen3.5")
        vm_q = velta.compile(q_vel, q_steps[0], cfg=RTL_EXACT_CFG, linear_fmt="bf16")
        q_slice_names = [nm for nm, _, _, _ in output_slices_for_graph(vm_q.compiled)]
        assert len(q_slice_names) >= 3, f"Expected output + 2 states, got {q_slice_names}"
        assert any("conv_state" in nm for nm in q_slice_names), f"Missing conv_state in {q_slice_names}"
        assert any("rec_state" in nm for nm in q_slice_names), f"Missing rec_state in {q_slice_names}"

    # 5d. Concurrent VEC + MATMUL + DMA on EDGE_LPDDR5X_CFG keeps exact interval overlap <= 100%
    eb = EDGE_LPDDR5X_CFG.sram_bank_bytes
    conc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=4096),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=eb, dram_addr=4096, size=4096),
        Inst(op=Op.DMA_LOAD, slot=2, sram_addr=2 * eb, dram_addr=8192, size=4096),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x7),
        # Launch DMA on bank 4 while MAC uses banks 0,1,3 and VEC uses banks 2,5 concurrently
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=4 * eb, dram_addr=0, size=65536),
        Inst(op=Op.MATMUL_BF16, dst=3 * eb, src0=0, src1=eb, dim0=32, dim1=32, dim2=64),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.SILU, dst=5 * eb, src0=2 * eb, dim0=1, dim1=2048),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    crep = profile_program(conc_prog, bytearray(65536), EDGE_LPDDR5X_CFG)
    assert 0.0 <= crep.overlap_pct <= 100.0, f"overlap_pct out of bounds: {crep.overlap_pct}"
    assert crep.overlap_cycles <= min(crep.cycles, crep.dma_cycles)
    assert crep.overlap_cycles > 0

    # 5e. Invalid subop emits exactly 1 finding (no duplicate)
    bad_sub = sanitize_static(encode_program([
        Inst(op=Op.VEC_ELEMWISE, subop=99, dst=64, src0=0, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ]), cfg)
    assert not bad_sub.passed and len(bad_sub.findings) == 1 and bad_sub.findings[0].kind == "invalid_dim"

    # 5f. sanitize_compiled on CompiledGraph, CompiledKernel, and duck-typed VeltaModule
    from velta.sanitizer import sanitize_compiled
    from velta.verify import verify_kernel

    sc_cg = sanitize_compiled(cg, {"x": x_in})
    assert sc_cg.passed and sc_cg.static_checked and sc_cg.dynamic_checked and sc_cg.bank_conflicts == 0
    sc_cg_none = sanitize_compiled(cg)
    assert sc_cg_none.passed and sc_cg_none.dynamic_checked

    @velta.kernel
    def _tools_add_silu(k: velta.KernelCtx) -> None:
        d_x = k.arg("x", (1, 64), "bf16")
        d_y = k.arg("y", (1, 64), "bf16", output=True)
        d_b = k.const(np.full((1, 64), 0.25, dtype=np.float32), "bf16")
        s_x = k.sram((1, 64), "bf16", bank=0)
        s_b = k.sram((1, 64), "bf16", bank=1)
        s_y = k.sram((1, 64), "bf16", bank=2)
        k.load(s_x, d_x, slot=0)
        k.load(s_b, d_b, slot=1)
        k.wait_dma(mask=(1 << 0) | (1 << 1))
        k.silu(s_x, s_y)
        k.wait_comp()
        k.add(s_y, s_b, s_y)
        k.wait_comp()
        k.store(d_y, s_y, slot=0)
        k.wait_dma(mask=1 << 0)

    ck_t = _tools_add_silu.compile(cfg=RTL_EXACT_CFG)
    sc_ck = sanitize_compiled(ck_t, {"x": x_in})
    assert sc_ck.passed and sc_ck.dynamic_checked and sc_ck.bank_conflicts == 0
    sc_ck_zero = sanitize_compiled(ck_t)
    assert sc_ck_zero.passed and sc_ck_zero.dynamic_checked

    class _DuckVeltaModule:
        def __init__(self, compiled_g: CompiledGraph) -> None:
            self.compiled = compiled_g
            self._input_names = tuple(compiled_g.fused_graph.inputs)

    sc_vm = sanitize_compiled(_DuckVeltaModule(cg), (x_in,))
    assert sc_vm.passed and sc_vm.dynamic_checked and sc_vm.bank_conflicts == 0

    # 5g. verify_kernel on KernelDef & CompiledKernel with ref_fn (+ optional VELTA_VERILATOR_BIN)
    def _ref_add_silu(x: np.ndarray) -> np.ndarray:
        xf = x.astype(np.float32)
        return xf / (1.0 + np.exp(-xf)) + 0.25

    vbin_env = os.environ.get("VELTA_VERILATOR_BIN")
    vbin_path = Path(vbin_env) if (vbin_env and Path(vbin_env).exists()) else None
    vk_def = verify_kernel(_tools_add_silu, {"x": x_in}, ref_fn=_ref_add_silu, cfg=RTL_EXACT_CFG, verilator_bin=vbin_path)
    assert vk_def.passed and vk_def.sanitizer_passed and vk_def.cosine > 0.999
    assert vk_def.bank_conflicts_static == 0 and vk_def.bank_conflicts_runtime == 0
    assert "[sim]" in vk_def.tags and "Velta Verify [PASS]" in vk_def.format_table()
    if vbin_path is not None:
        assert vk_def.max_ulp == 0 and "verilator" in vk_def.details

    vk_ck = verify_kernel(ck_t, {"x": x_in}, ref_fn=_ref_add_silu)
    assert vk_ck.passed and vk_ck.cosine > 0.999 and vk_ck.max_abs_err < 0.05

    # 4MB EDGE_LPDDR5X_CFG pre-compiled kernel must be rejected when verilator_bin is provided
    ck_4mb = _tools_add_silu.compile(cfg=EDGE_LPDDR5X_CFG)
    try:
        verify_kernel(ck_4mb, {"x": x_in}, verilator_bin="/nonexistent/vbin")
        raise AssertionError("Expected ValueError for 4MB SRAM CompiledKernel with verilator_bin")
    except ValueError:
        pass

    # 5h. Regression (Fix 4): faulty OOB CompiledKernel returns VerifyReport(passed=False, sanitizer_passed=False) cleanly
    from velta.kernel import CompiledKernel

    oob_insts = (
        Inst(op=Op.DMA_LOAD, slot=0, fmt=0, sram_addr=0, dram_addr=ck_t.dram_used + 4096, size=128),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=1),
        Inst(op=Op.HALT),
    )
    bad_ck = CompiledKernel(
        name="faulty_oob_kernel",
        program=encode_program(list(oob_insts)),
        insts=oob_insts,
        dram_used=ck_t.dram_used,
        dram_images=ck_t.dram_images,
        io_addrs=ck_t.io_addrs,
        args=ck_t.args,
        outputs=ck_t.outputs,
        bank_proof=ck_t.bank_proof,
        cfg=RTL_EXACT_CFG,
        _inputs=ck_t._inputs,
    )
    vk_bad = verify_kernel(bad_ck, {"x": x_in}, ref_fn=_ref_add_silu, verilator_bin=vbin_path)
    assert not vk_bad.passed and not vk_bad.sanitizer_passed
    assert vk_bad.details["sanitizer_errors"] >= 1 and vk_bad.max_ulp is None
    assert "Velta Verify [FAIL]" in vk_bad.format_table()


def test_docs_snippets_runnable() -> None:
    """Execute every fenced Python snippet in README.md and docs/guide.md & guard public repo hygiene."""
    import re

    # 1. Zero private-repo leaks across public docs, velta/, tests/, bench/, and AGENTS.md
    priv_repo = "velta" + "-rtl"
    sv_pat = re.compile(r"\b[\w-]+\." + "sv\b")
    scan_files = [ROOT / "README.md"]
    if (ROOT / "AGENTS.md").is_file():
        scan_files.append(ROOT / "AGENTS.md")
    scan_files.extend(sorted(p for p in (ROOT / "docs").iterdir() if p.is_file()))
    scan_files.extend(sorted((ROOT / "velta").glob("*.py")))
    csrc_dir = ROOT / "velta" / "csrc"
    scan_files.extend(
        sorted(p for p in csrc_dir.iterdir() if p.is_file() and (p.suffix in (".h", ".cpp") or p.name == "Makefile"))
    )
    scan_files.extend(sorted((ROOT / "tests").glob("*.py")))
    scan_files.extend(sorted((ROOT / "bench").glob("*.py")))
    for fp in scan_files:
        txt = fp.read_text(encoding="utf-8")
        assert priv_repo not in txt, f"Private repo reference leaked in {fp.relative_to(ROOT)}"
        m_sv = sv_pat.search(txt)
        assert m_sv is None, f"Private RTL filename {m_sv.group(0)!r} leaked in {fp.relative_to(ROOT)}"

    # 2. Extract and run every fenced ```python block in README.md and docs/guide.md
    has_torch = importlib.util.find_spec("torch") is not None
    doc_specs = [(ROOT / "README.md", 2), (ROOT / "docs" / "guide.md", 4)]
    for doc_path, min_blocks in doc_specs:
        txt = doc_path.read_text(encoding="utf-8")
        blocks = re.findall(r"```python\r?\n(.*?)```", txt, flags=re.S)
        assert len(blocks) >= min_blocks, f"{doc_path.name}: expected >= {min_blocks} python blocks, got {len(blocks)}"
        for idx, code in enumerate(blocks, 1):
            needs_torch = (
                "import torch" in code
                or "velta.compile(" in code
                or "velta.verify_target(" in code
                or "resolve_target(" in code
            )
            if needs_torch and not has_torch:
                continue
            ns: dict = {"__name__": "__main__"}
            exec(compile(code, f"{doc_path.name}:python-block-{idx}", "exec"), ns)


def test_vel28_slice2_tools_regressions() -> None:
    """VEL-28 Slice 2: verify, sanitizer, sim/profiler bank conflicts, and __all__ regressions."""
    import inspect
    from velta.compiler import compile_graph
    from velta.ir import IRGraph
    from velta.isa import (
        Inst, MM_OUT_FP32, MM_SRC1_FP32, Op, PoolOp, ReduceOp,
        VEC_DST_FP32, VEC_SRC0_FP32, VEC_SRC1_FP32, WAIT_COMP, WAIT_DMA,
        VecOp, encode_program,
    )
    from velta.profiler import profile_compiled, profile_program
    from velta.quant import dequantize, quantize
    from velta.sanitizer import _has_reachable_halt, sanitize_program, sanitize_static
    from velta.sim import TileSim
    from velta.verify import VerifyReport, _as_float_vec, output_slices_for_graph, verify_kernel

    # 1. verify.py: _as_float_vec(QuantTensor), VerifyReport.to_json() non-finite, quantized output slices, dram_mode
    rng = np.random.default_rng(282)
    arr = rng.standard_normal((4, 32)).astype(np.float32) * 0.5
    qt = quantize(arr, "mx4")
    vec = _as_float_vec(qt)
    assert vec.dtype == np.float32 and vec.shape == (128,)
    assert np.array_equal(vec, dequantize(qt).astype(np.float32).reshape(-1))

    rep_inf = VerifyReport(
        target="inf_case", passed=False, fmt="bf16", cfg_name="test",
        tags=("[sim]",), cosine=float("nan"), max_abs_err=float("inf"), max_ulp=None,
        bank_conflicts_static=0, bank_conflicts_runtime=0, sanitizer_passed=False,
        cycles=0, dram_bw_gbs=0.0, dram_bw_pct=0.0, details={"neg": float("-inf")},
    )
    raw_json = rep_inf.to_json()
    parsed = json.loads(raw_json)
    assert parsed["max_abs_err"] == "inf" and parsed["cosine"] == "nan" and parsed["details"]["neg"] == "-inf"
    assert inspect.signature(verify_kernel).parameters["dram_mode"].default == "fixed"

    from dataclasses import replace as dc_replace

    g_q = IRGraph("quant_out_slice")
    qw = g_q.weight("w", quantize(rng.standard_normal((32, 32)).astype(np.float32) * 0.2, "mx4"))
    g_q.mark_output(qw)
    cg_base = compile_graph(_tiny_graph(), cfg=RTL_EXACT_CFG)
    cg_q = dc_replace(
        cg_base,
        fused_graph=g_q,
        io_addrs={qw: (0, (32, 32), "mx4")},
        output_addrs={qw: (0, (32, 32), "mx4")},
    )
    q_slices = output_slices_for_graph(cg_q)
    assert q_slices == [(qw, 0, g_q.tensors[qw].nbytes, "mx4")]
    assert q_slices[0][2] == 32 * 17

    # 2. sanitizer.py: static sram_alias, 2nd output NaN, forward LOOP halt, subop+conflict, 4B FP32 align, size==0 DMA
    cfg = RTL_EXACT_CFG
    bank = cfg.sram_bank_bytes
    for bad_inst in (
        Inst(op=Op.MATMUL_BF16, dst=bank, src0=0, src1=bank, dim0=4, dim1=4, dim2=4),
        Inst(op=Op.MATMUL_BF16, dst=0, src0=0, src1=bank, dim0=4, dim1=4, dim2=4),
        Inst(op=Op.RESIZE_POOL, subop=PoolOp.MAXPOOL, dst=0, src0=0, dim0=4, dim1=4, dim2=2),
        Inst(op=Op.CONV_STEP, dst=bank, src0=0, src1=bank, dim0=4, dim1=4),
        Inst(op=Op.SSM_STEP, dst=bank, src0=0, src1=bank, dim0=8),
        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=bank, src0=0, src1=bank, dim0=2, dim1=8),
    ):
        s_al = sanitize_static([bad_inst, Inst(op=Op.HALT)], cfg)
        assert not s_al.passed and any(f.kind == "sram_alias" for f in s_al.findings), f"Missed sram_alias for {bad_inst}"

    # RMSNORM in-place dst == src0 (distinct from src1 weights) must remain valid
    s_rms_ip = sanitize_static([
        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=0, src0=0, src1=bank, dim0=2, dim1=8),
        Inst(op=Op.HALT),
    ], cfg)
    assert s_rms_ip.passed, f"False positive on in-place RMSNORM: {s_rms_ip.format_report()}"

    # 2nd output NaN must not be dropped by DynamicSanitizer._seen or sanitize_program merge
    nan_dram2 = bytearray(256)
    nan_word = np.array([0x7FC0, 0x3F80], dtype="<u2").tobytes()
    nan_dram2[0:4] = nan_word
    nan_dram2[64:68] = nan_word
    s_two_nan = sanitize_program(
        [Inst(op=Op.HALT)],
        nan_dram2,
        cfg,
        output_slices=[("out_a", 0, 4, "bf16"), ("out_b", 64, 4, "bf16")],
    )
    nf_msgs = [f.message for f in s_two_nan.findings if f.kind == "nan_inf"]
    assert len(nf_msgs) == 2 and any("out_a" in m for m in nf_msgs) and any("out_b" in m for m in nf_msgs), nf_msgs

    # Forward / self / OOB LOOP rejected by _has_reachable_halt
    assert not _has_reachable_halt([Inst(op=Op.WAIT), Inst(op=Op.LOOP, dst=2, dim0=2), Inst(op=Op.HALT)])
    assert not _has_reachable_halt([Inst(op=Op.WAIT), Inst(op=Op.LOOP, dst=1, dim0=2), Inst(op=Op.HALT)])
    assert not _has_reachable_halt([Inst(op=Op.WAIT), Inst(op=Op.LOOP, dst=99, dim0=2), Inst(op=Op.HALT)])
    assert _has_reachable_halt([Inst(op=Op.WAIT), Inst(op=Op.LOOP, dst=0, dim0=2), Inst(op=Op.HALT)])

    # Invalid subop must still run bank-conflict checks on other instructions
    s_sub_bc = sanitize_static([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=64),
        Inst(op=Op.VEC_ELEMWISE, subop=99, dst=bank, src0=2 * bank, dim0=1, dim1=8),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, dst=3 * bank, src0=0, dim0=1, dim1=8),
        Inst(op=Op.HALT),
    ], cfg)
    kinds = {f.kind for f in s_sub_bc.findings}
    assert "invalid_dim" in kinds and "bank_conflict" in kinds, s_sub_bc.findings

    # 4-byte alignment on FP32 SRAM operands
    for fp32_mis in (
        Inst(op=Op.MATMUL_BF16, flags=MM_OUT_FP32, dst=2 * bank + 2, src0=0, src1=bank, dim0=2, dim1=2, dim2=2),
        Inst(op=Op.MATMUL_BF16, flags=MM_SRC1_FP32, dst=2 * bank, src0=0, src1=bank + 2, dim0=2, dim1=2, dim2=2),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, flags=VEC_DST_FP32, dst=bank + 2, src0=0, dim0=1, dim1=4),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.RELU, flags=VEC_SRC0_FP32, dst=bank, src0=2, dim0=1, dim1=4),
        Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, flags=VEC_SRC1_FP32, dst=2 * bank, src0=0, src1=bank + 2, dim0=1, dim1=4),
        Inst(op=Op.SSM_STEP, dst=2 * bank, src0=0, src1=bank + 2, dim0=4),
    ):
        s_a4 = sanitize_static([fp32_mis, Inst(op=Op.HALT)], cfg)
        assert not s_a4.passed and any(f.kind == "alignment" and "<4B" in f.message for f in s_a4.findings), s_a4.findings

    # size == 0 on 1D DMA and k == 0 on CONV_STEP
    for z_inst in (
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=0),
        Inst(op=Op.DMA_STORE, slot=0, sram_addr=0, dram_addr=0, size=0),
        Inst(op=Op.CONV_STEP, dst=2 * bank, src0=0, src1=bank, dim0=4, dim1=0),
    ):
        s_z = sanitize_static([z_inst, Inst(op=Op.HALT)], cfg)
        assert not s_z.passed and any(f.kind == "invalid_dim" for f in s_z.findings), s_z.findings
        assert not any(f.kind == "sram_oob" for f in s_z.findings), s_z.findings

    # 3. sim.py RMSNORM & ROPE src1 bank conflicts + profiler.py dma_cycles/overlap_cycles parity under bank conflicts
    rms_bc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=256),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=bank, dram_addr=256, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x3),
        # Concurrent DMA touches bank 1 (RMSNORM src1 weights) while src0=bank 0, dst=bank 2
        Inst(op=Op.DMA_LOAD, slot=2, sram_addr=bank + 1024, dram_addr=0, size=4096),
        Inst(op=Op.VEC_REDUCE, subop=ReduceOp.RMSNORM, dst=2 * bank, src0=0, src1=bank, dim0=4, dim1=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    sim_rms = TileSim(dram_mb=1, cfg=EDGE_LPDDR5X_CFG)
    st_rms = sim_rms.run(rms_bc_prog)
    assert st_rms.bank_conflicts >= 1 and st_rms.overlap_cycles == 0
    prep_rms = profile_program(rms_bc_prog, bytearray(8192), EDGE_LPDDR5X_CFG)
    assert prep_rms.bank_conflicts == st_rms.bank_conflicts
    assert prep_rms.dma_cycles == st_rms.dma_busy_cycles
    assert prep_rms.overlap_cycles == st_rms.overlap_cycles == 0

    rope_bc_prog = encode_program([
        Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0, dram_addr=0, size=256),
        Inst(op=Op.DMA_LOAD, slot=1, sram_addr=bank, dram_addr=256, size=256),
        Inst(op=Op.WAIT, flags=WAIT_DMA, subop=0x3),
        # Concurrent DMA touches bank 1 (ROPE src1 cos/sin) while src0=bank 0, dst=bank 2
        Inst(op=Op.DMA_LOAD, slot=2, sram_addr=bank + 1024, dram_addr=0, size=4096),
        Inst(op=Op.ROPE, dst=2 * bank, src0=0, src1=bank, dim0=4, dim1=32),
        Inst(op=Op.WAIT, flags=WAIT_DMA | WAIT_COMP),
        Inst(op=Op.HALT),
    ])
    sim_rope = TileSim(dram_mb=1, cfg=EDGE_LPDDR5X_CFG)
    st_rope = sim_rope.run(rope_bc_prog)
    assert st_rope.bank_conflicts >= 1 and st_rope.overlap_cycles == 0
    prep_rope = profile_program(rope_bc_prog, bytearray(8192), EDGE_LPDDR5X_CFG)
    assert prep_rope.dma_cycles == st_rope.dma_busy_cycles and prep_rope.overlap_cycles == 0

    # profiler.py rejects output arg name in CompiledKernel inputs
    @velta.kernel
    def _prof_k(k: velta.KernelCtx) -> None:
        dx = k.arg("x", (1, 16), "bf16")
        dy = k.arg("y", (1, 16), "bf16", output=True)
        sx = k.sram((1, 16), "bf16", bank=0)
        sy = k.sram((1, 16), "bf16", bank=1)
        k.load(sx, dx, slot=0)
        k.wait_dma(slot=0)
        k.relu(sx, sy)
        k.wait_comp()
        k.store(dy, sy, slot=0)
        k.wait_dma(slot=0)

    ck_p = _prof_k.compile(cfg=RTL_EXACT_CFG)
    try:
        profile_compiled(ck_p, {"x": np.zeros((1, 16), dtype=np.float32), "y": np.zeros((1, 16), dtype=np.float32)})
        raise AssertionError("Expected KeyError when passing output name to profile_compiled(CompiledKernel)")
    except KeyError:
        pass

    # 4. velta.__all__ completeness
    expected_exports = {
        "BankConflictProof", "CompiledGraph", "pass_allocate_sram", "pass_fuse_and_quantize",
        "CANONICAL_OPS", "FUSED_OPS", "IRNode", "TensorSpec", "ProfileOpSummary",
        "DynamicSanitizer", "SanitizerFinding", "TraceEvent", "BUILTIN_TARGETS",
        "ExecResult", "VeltaBackend", "QuantTensor", "quantize", "dequantize",
    }
    assert expected_exports.issubset(set(velta.__all__)), expected_exports - set(velta.__all__)
    for sym in expected_exports:
        assert hasattr(velta, sym), f"Missing attribute velta.{sym}"


def _tiny_graph():
    from velta.ir import IRGraph

    g = IRGraph("tiny_bp")
    x = g.input("x", (1, 16), "bf16")
    g.mark_output(g.relu(x))
    return g


TESTS = (
    test_profiler_sanitizer_and_verify_cli,
    test_docs_snippets_runnable,
    test_vel28_slice2_tools_regressions,
)
