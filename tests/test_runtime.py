"""C++17 `libvelta` (`NativeBackend`), mock MMIO, and GGUF compiled decode tests."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import numpy as np

import velta
from velta.models import CompiledTransformer
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.weights import GGUFStore
from velta.isa import Inst, Op, VecOp, encode_program, wait_comp, wait_dma
from velta.quant import bf16_round, fp32_to_bf16_bits
from velta.runtime import (
    FPGAMmioBackend,
    REG_CTRL,
    REG_CYCLE_COUNT,
    REG_ICACHE_MISSES,
    REG_IMEM_W3,
    REG_PROG_BASE_HI,
    REG_PROG_BASE_LO,
    REG_PROG_LEN,
    REG_STATUS,
    SimBackend,
    VerilatorAXIBackend,
)
from velta.sim import FPGA_DDR4_CFG, RTL_EXACT_CFG


def _expect(exc_type: type[BaseException], fn) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_fpga_mmio_backend_and_gguf_compiled_decode() -> None:
    """Verify FPGAMmioBackend register map via mmap file + end-to-end GGUF CompiledTransformer."""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # 1. Test FPGAMmioBackend mmap register offsets & IMEM loader
        ctrl_f = tdp / "ctrl.bin"
        dram_f = tdp / "dram.bin"
        ctrl_f.write_bytes(b"\x00" * 4096)
        dram_f.write_bytes(b"\x00" * 65536)
        fpga = FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=2000.0)
        prog = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.HALT)])
        stop_ev = threading.Event()
        mmio_obs = {"resets": 0, "starts": 0}

        def _fpga_mock() -> None:
            cfd = os.open(str(ctrl_f), os.O_RDWR)
            cmm = mmap.mmap(cfd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                while not stop_ev.is_set():
                    ctrl = struct.unpack("<I", cmm[REG_CTRL : REG_CTRL + 4])[0]
                    if ctrl & 0x2:
                        mmio_obs["resets"] += 1
                        cmm[REG_CTRL : REG_CTRL + 4] = struct.pack("<I", 0)
                        cmm[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 0)
                    elif ctrl & 0x1:
                        mmio_obs["starts"] += 1
                        cmm[REG_CYCLE_COUNT : REG_CYCLE_COUNT + 4] = struct.pack("<I", 12345)
                        cmm[REG_CTRL : REG_CTRL + 4] = struct.pack("<I", 0)
                        cmm[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 1)
                    time.sleep(0.0005)
            finally:
                cmm.close()
                os.close(cfd)

        t_cfd = os.open(str(ctrl_f), os.O_RDWR)
        t_cmm = mmap.mmap(t_cfd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        def _r32(off: int) -> int:
            return struct.unpack("<I", t_cmm[off : off + 4])[0]

        def _w32(off: int, val: int) -> None:
            t_cmm[off : off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

        th = threading.Thread(target=_fpga_mock, daemon=True)
        try:
            # Pre-populate STATUS.halted=1 so execute() must complete soft-reset CTRL=0x2->STATUS=0->CTRL=0x1->STATUS=1
            _w32(REG_STATUS, 1)
            th.start()
            payload = b"VeltaFPGA!!"
            assert fpga.dram_size == 65536 and fpga._dram_write_seq == 0
            fpga.write_dram(64, payload)
            assert fpga._dram_write_seq == 1
            assert fpga.read_dram(64, len(payload)) == payload
            seq_before_exec = fpga._dram_write_seq
            res = fpga.execute(prog, 100)  # aligns to 128 (0x80)
            assert res.tag == "[fpga]" and res.cycles == 12345
            assert fpga._dram_write_seq > seq_before_exec
            assert mmio_obs["resets"] == 1 and mmio_obs["starts"] == 1
            assert fpga.read_dram(128, len(prog)) == prog
            assert _r32(REG_PROG_BASE_LO) == 128
            assert _r32(REG_PROG_BASE_HI) == 0
            assert _r32(REG_PROG_LEN) == 2
            assert _r32(REG_ICACHE_MISSES) == 0

            # Per-call timeout_ms override path must also invalidate DRAM constant cache (_dram_write_seq)
            seq_before_to_exec = fpga._dram_write_seq
            res_to = fpga.execute(prog, 0, timeout_ms=1500.0)
            assert res_to.tag == "[fpga]" and res_to.cycles == 12345
            assert fpga._dram_write_seq > seq_before_to_exec
            assert mmio_obs["resets"] == 2 and mmio_obs["starts"] == 2
            stop_ev.set()
            th.join(timeout=2.0)

            # Verify bounded timeout on both soft-reset (STATUS=1 stuck) and execution (STATUS=0 stuck)
            _w32(REG_STATUS, 1)
            seq_before_fail = fpga._dram_write_seq
            _expect(TimeoutError, lambda: fpga.execute(prog, 100, timeout_ms=30.0))
            assert fpga._dram_write_seq > seq_before_fail
            _w32(REG_STATUS, 0)
            _expect(TimeoutError, lambda: fpga.execute(prog, 100, timeout_ms=30.0))
            _expect(ValueError, lambda: fpga.execute(prog, 100, timeout_ms=0.0))
            _expect(ValueError, lambda: FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=-1.0))

            # Verify DRAM overflow raises MemoryError
            _expect(MemoryError, lambda: fpga.execute(prog, 65536))

            # Verify legacy direct-IMEM load_program() sets REG_PROG_LEN=0 and enforces 4096 ceiling
            fpga.load_program(prog)
            assert _r32(REG_PROG_LEN) == 0
            assert _r32(REG_IMEM_W3) == struct.unpack("<I", prog[28:32])[0]
            _expect(ValueError, lambda: fpga.load_program(b"\x00" * (4097 * 16)))
        finally:
            stop_ev.set()
            if th.is_alive():
                th.join(timeout=2.0)
            fpga.close()
            t_cmm.close()
            os.close(t_cfd)
        _expect(RuntimeError, lambda: fpga.read_dram(0, 4))

        # 2. Test end-to-end GGUF v3 -> CompiledTransformer -> SimBackend decode
        rng = np.random.default_rng(88)
        d, inter, vocab, nh, nkv = 64, 128, 32, 2, 2
        tensors = {
            "token_embd.weight": (rng.standard_normal((vocab, d)) * 0.2).astype(np.float32),
            "output_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.attn_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.ffn_norm.weight": np.ones((d,), dtype=np.float32),
            "blk.0.attn_q.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_k.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_v.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.attn_output.weight": (rng.standard_normal((d, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_gate.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_up.weight": (rng.standard_normal((inter, d)) * 0.1).astype(np.float32),
            "blk.0.ffn_down.weight": (rng.standard_normal((d, inter)) * 0.1).astype(np.float32),
        }
        kv_meta = [
            ("general.architecture", 8, "llama"),
            ("general.alignment", 4, 32),
            ("llama.embedding_length", 4, d),
            ("llama.block_count", 4, 1),
            ("llama.attention.head_count", 4, nh),
            ("llama.attention.head_count_kv", 4, nkv),
            ("llama.feed_forward_length", 4, inter),
        ]
        gguf_f = tdp / "mini.gguf"
        raw_blobs: list[bytes] = []
        offsets: list[tuple[str, tuple[int, ...], int]] = []
        off = 0
        for name, arr in tensors.items():
            raw = arr.astype("<f4").tobytes()
            offsets.append((name, arr.shape, off))
            raw_blobs.append(raw)
            off += len(raw)
        with gguf_f.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_meta)))
            for k, vt, v in kv_meta:
                kb = k.encode("utf-8")
                f.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
                if vt == 8:
                    vb = v.encode("utf-8")
                    f.write(struct.pack("<Q", len(vb)) + vb)
                else:
                    f.write(struct.pack("<I", v))
            for name, shape, toff in offsets:
                nb = name.encode("utf-8")
                dims_rev = tuple(reversed(shape))
                f.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims_rev)))
                f.write(struct.pack(f"<{len(dims_rev)}Q", *dims_rev))
                f.write(struct.pack("<IQ", 0, toff))  # F32
            pad = (32 - (f.tell() % 32)) % 32
            f.write(b"\x00" * pad)
            for b in raw_blobs:
                f.write(b)

        gg = GGUFStore.open(gguf_f)
        cm_sim = CompiledTransformer(gg, backend=SimBackend(dram_mb=4, cfg=FPGA_DDR4_CFG), linear_fmt="mx4", head_fmt="mx8", max_ctx=8)
        logits_sim, res_sim = cm_sim.run_token_exec(3, pos=0)
        assert logits_sim.shape == (vocab,) and res_sim.tag == "[sim]" and res_sim.cycles > 0

        # 3. Opportunistically cross-check VerilatorAXIBackend bit-exact against SimBackend!
        axi_env = os.environ.get("VELTA_VERILATOR_BIN")
        axi_bin = Path(axi_env) if axi_env else None
        if axi_bin is not None and axi_bin.is_file():
            cm_rtl = CompiledTransformer(
                gg, backend=VerilatorAXIBackend(axi_bin, dram_mb=4, cfg=FPGA_DDR4_CFG), linear_fmt="mx4", head_fmt="mx8", max_ctx=8
            )
            logits_rtl, res_rtl = cm_rtl.run_token_exec(3, pos=0)
            assert res_rtl.tag == "[verilator-axi4]" and res_rtl.bank_conflicts == 0
            assert np.array_equal(logits_sim, logits_rtl), f"GGUF Sim vs Verilator-AXI4 mismatch: max={np.max(np.abs(logits_sim - logits_rtl))}"

            # 4. VEL-8: Verify VerilatorAXIBackend executes >5,000-inst streaming DRAM program bit-exact vs SimBackend!
            x_vec = bf16_round((rng.standard_normal((2, 8)) * 0.5).astype(np.float32))
            y_inc = bf16_round((rng.standard_normal((2, 8)) * 0.1).astype(np.float32))
            long_insts: list[Inst] = [
                Inst(op=Op.DMA_LOAD, slot=0, sram_addr=0x00000, dram_addr=0x000, size=x_vec.size * 2),
                Inst(op=Op.DMA_LOAD, slot=1, sram_addr=0x20000, dram_addr=0x100, size=y_inc.size * 2),
                wait_dma(0x3),
            ]
            loop_entry = len(long_insts)
            long_insts.extend([
                Inst(op=Op.VEC_ELEMWISE, subop=VecOp.ADD, dst=0x00000, src0=0x00000, src1=0x20000, dim0=2, dim1=8),
                wait_comp(),
            ])
            while len(long_insts) < 5120:
                long_insts.append(Inst(op=Op.WAIT, flags=0))
            long_insts.extend([
                Inst(op=Op.LOOP, dst=loop_entry, dim0=2),
                Inst(op=Op.DMA_STORE, slot=0, sram_addr=0x00000, dram_addr=0x200, size=x_vec.size * 2),
                wait_dma(0x1),
                Inst(op=Op.HALT),
            ])
            assert len(long_insts) > 5000
            long_prog = encode_program(long_insts)

            sb = SimBackend(dram_mb=2, cfg=FPGA_DDR4_CFG)
            sb.write_bf16(0x000, x_vec)
            sb.write_bf16(0x100, y_inc)
            sb.execute(long_prog, 0x400)
            got_sim_5k = sb.read_bf16(0x200, (2, 8))

            vb = VerilatorAXIBackend(axi_bin, dram_mb=2, cfg=FPGA_DDR4_CFG)
            vb.write_bf16(0x000, x_vec)
            vb.write_bf16(0x100, y_inc)
            res_5k = vb.execute(long_prog, 0x400)
            got_rtl_5k = vb.read_bf16(0x200, (2, 8))
            assert res_5k.tag == "[verilator-axi4]" and res_5k.bank_conflicts == 0
            assert np.array_equal(got_sim_5k, got_rtl_5k), (
                f"VEL-8 5k-inst Sim vs Verilator-AXI4 mismatch: max={np.max(np.abs(got_sim_5k - got_rtl_5k))}"
            )
            vb.close()
            _expect(RuntimeError, lambda: vb.read_dram(0, 4))

            # 5. VEL-24 Slice 2: VerilatorAXIBackend natively supports dram_mode="ddr4"/"lpddr5x" & clk_mhz via libvelta
            for dm, expected_tag in (("ddr4", "[verilator-axi4-ddr4]"), ("lpddr5x", "[verilator-axi4-lpddr5x]")):
                with VerilatorAXIBackend(axi_bin, dram_mb=2, cfg=FPGA_DDR4_CFG, dram_mode=dm, clk_mhz=250.0) as vdm:
                    assert vdm.tag == expected_tag and vdm.dram_size == 2 * 1024 * 1024
                    vdm.write_bf16(0x000, x_vec)
                    vdm.write_bf16(0x100, y_inc)
                    res_dm = vdm.execute(long_prog, 0x400)
                    got_dm = vdm.read_bf16(0x200, (2, 8))
                    assert res_dm.tag == expected_tag and res_dm.bank_conflicts == 0
                    assert np.array_equal(got_sim_5k, got_dm), f"VerilatorAXIBackend({dm}) mismatch vs SimBackend"
                _expect(RuntimeError, lambda: vdm.read_dram(0, 4))
            _expect(ValueError, lambda: VerilatorAXIBackend(axi_bin, dram_mb=1, dram_mode="hbm4"))


def test_native_libvelta_runtime() -> None:
    """VEL-21 Slice 1: C++17 libvelta + ctypes NativeBackend (sim + mmap MMIO + error paths)."""
    import ctypes
    import gc
    import weakref

    from velta.native import (
        NativeBackend,
        _VELTA_ERR_UNSUPPORTED,
        _VeltaExecResult,
        _VeltaOpenOpts,
        _load_libvelta,
        ensure_libvelta,
    )
    from velta.runtime import (
        REG_AXI_RD_BEATS,
        REG_AXI_RD_BURSTS,
        REG_AXI_WR_BEATS,
        REG_AXI_WR_BURSTS,
        REG_BANK_CONFLICTS,
        REG_DMA_BUSY_CYC,
        REG_INST_COUNT,
        REG_MAC_BUSY_CYC,
        REG_OVERLAP_CYC,
        REG_VEC_BUSY_CYC,
    )

    # 1. Force clean compile of libvelta.so (-Wall -Wextra -Werror) + concurrent ensure_libvelta() test
    so_path = ensure_libvelta(rebuild=True)
    assert so_path.is_file() and so_path.name == "libvelta.so"
    assert velta.ensure_libvelta is ensure_libvelta
    assert velta.NativeBackend is NativeBackend

    n_workers = 4
    barrier = threading.Barrier(n_workers)
    worker_paths: list[Path] = []
    worker_errs: list[BaseException] = []
    worker_lock = threading.Lock()

    def _build_worker() -> None:
        try:
            barrier.wait()
            res_p = ensure_libvelta(rebuild=True)
            with worker_lock:
                worker_paths.append(res_p)
        except BaseException as exc:
            with worker_lock:
                worker_errs.append(exc)

    threads = [threading.Thread(target=_build_worker) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not worker_errs, f"Concurrent ensure_libvelta failed: {worker_errs[0]!r}"
    assert len(worker_paths) == n_workers and all(wp == so_path and wp.is_file() for wp in worker_paths)

    # 2. NativeBackend(kind="sim"): bit-exact parity vs SimBackend on CompiledGraph AND @velta.kernel
    rng = np.random.default_rng(2101)
    d, inter = 64, 128
    x = bf16_round((rng.standard_normal((1, d)) * 0.3).astype(np.float32))
    wg = (rng.standard_normal((inter, d)) * 0.2).astype(np.float32)
    wu = (rng.standard_normal((inter, d)) * 0.2).astype(np.float32)
    wd = (rng.standard_normal((d, inter)) * 0.2).astype(np.float32)
    rn_w = np.ones((d,), dtype=np.float32)

    g = IRGraph("native_swiglu")
    gx = g.input("x", (1, d), "bf16")
    gnw = g.weight("rn_w", rn_w, dtype="bf16")
    gwg = g.weight("wg", wg)
    gwu = g.weight("wu", wu)
    gwd = g.weight("wd", wd)
    gh = g.rmsnorm(gx, gnw, eps=1e-5)
    gmid = g.mul(g.silu(g.linear(gh, gwg)), g.linear(gh, gwu))
    gy = g.add(gx, g.linear(gmid, gwd))
    g.mark_output(gy)

    cg = compile_graph(g, cfg=RTL_EXACT_CFG, linear_fmt="mx4")
    assert cg.bank_proof.verified

    sb = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    cg.load_into(sb)
    out_sim, res_sim = cg.execute(sb, {"x": x})
    with NativeBackend(kind="sim", dram_mb=4, cfg=RTL_EXACT_CFG) as nb:
        cg.load_into(nb)
        out_nat, res_nat = cg.execute(nb, {"x": x})
        assert np.array_equal(fp32_to_bf16_bits(out_nat[gy]), fp32_to_bf16_bits(out_sim[gy]))
        assert res_nat.tag == "[sim]"
        assert res_nat.cycles == res_sim.cycles and res_nat.cycles > 0
        assert res_nat.insts == res_sim.insts
        assert res_nat.dma_cycles == res_sim.dma_cycles
        assert res_nat.mac_cycles == res_sim.mac_cycles and res_nat.mac_cycles > 0
        assert res_nat.vec_cycles == res_sim.vec_cycles and res_nat.vec_cycles > 0
        assert res_nat.overlap_cycles == res_sim.overlap_cycles
        assert res_nat.bank_conflicts == 0
        assert abs(res_nat.eff_dram_bw_gbs - res_sim.eff_dram_bw_gbs) < 1e-9
        assert abs(res_nat.energy_mj - res_sim.energy_mj) < 1e-9

        # Verify zero-copy velta_dram_ptr reflects writes made via velta_write_dram
        marker = b"VELTA_ZERO_COPY!"
        nb.write_dram(256, marker)
        sz_out = ctypes.c_size_t(0)
        ptr = nb._lib.velta_dram_ptr(nb._ctx, ctypes.byref(sz_out))
        assert sz_out.value == 4 * 1024 * 1024
        assert ctypes.string_at(ctypes.cast(ptr, ctypes.c_void_p).value + 256, len(marker)) == marker

    # Zero reference cycle check: freed immediately via refcounting even with cyclic GC disabled
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        nb_tmp = NativeBackend(kind="sim", dram_mb=1, cfg=RTL_EXACT_CFG)
        wref = weakref.ref(nb_tmp)
        del nb_tmp
        assert wref() is None, "NativeBackend(kind='sim') has a reference cycle!"
    finally:
        if gc_was_enabled:
            gc.enable()

    # @velta.kernel through NativeBackend(kind="sim")
    @velta.kernel
    def add_silu_kern(k: velta.KernelCtx, n: int = 64) -> None:
        da = k.arg("a", (1, n), "bf16")
        db = k.arg("b", (1, n), "bf16")
        dy = k.arg("y", (1, n), "bf16", output=True)
        sa = k.sram((1, n), "bf16", bank=0)
        sb_s = k.sram((1, n), "bf16", bank=1)
        sy = k.sram((1, n), "bf16", bank=2)
        k.load(sa, da, slot=0)
        k.load(sb_s, db, slot=1)
        k.wait_dma()
        k.add(sa, sb_s, sy)
        k.wait_comp()
        k.silu(sy, sy)
        k.wait_comp()
        k.store(dy, sy, slot=0)
        k.wait_dma()

    ck = add_silu_kern.compile(n=64, cfg=RTL_EXACT_CFG)
    a_k = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    b_k = bf16_round((rng.standard_normal((1, 64)) * 0.5).astype(np.float32))
    out_ks, res_ks = ck.run(SimBackend(dram_mb=2, cfg=RTL_EXACT_CFG), a=a_k, b=b_k)
    with NativeBackend(kind="sim", dram_mb=2, cfg=RTL_EXACT_CFG) as nb_k:
        out_kn, res_kn = ck.run(nb_k, a=a_k, b=b_k)
    assert np.array_equal(fp32_to_bf16_bits(out_kn["y"]), fp32_to_bf16_bits(out_ks["y"]))
    assert res_kn.cycles == res_ks.cycles and res_kn.vec_cycles == res_ks.vec_cycles > 0

    # Verify VELTA_BACKEND_SIM without sim_fn cleanly returns VELTA_ERR_UNSUPPORTED
    lib = _load_libvelta()
    opts = _VeltaOpenOpts()
    opts.kind = 0
    opts.dram_size = 4096
    raw_ctx = ctypes.c_void_p()
    assert lib.velta_open(ctypes.byref(opts), ctypes.byref(raw_ctx)) == 0
    try:
        prog_noop = encode_program([Inst(op=Op.HALT)])
        c_res = _VeltaExecResult()
        rc = lib.velta_execute(raw_ctx, prog_noop, len(prog_noop), 64, ctypes.byref(c_res))
        assert rc == _VELTA_ERR_UNSUPPORTED
    finally:
        lib.velta_close(raw_ctx)

    # 3. NativeBackend(kind="mmio") with mmap-backed mock AXI4-Lite state machine thread
    #    Pre-populate STATUS=1 so both Run 1 and back-to-back Run 2 exercise full CTRL=0x2->STATUS=0->CTRL=0x1->STATUS=1
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ctrl_f = tdp / "ctrl.bin"
        dram_f = tdp / "dram.bin"
        init_ctrl = bytearray(4096)
        init_ctrl[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 1)
        ctrl_f.write_bytes(bytes(init_ctrl))
        dram_f.write_bytes(b"\x00" * 65536)

        prog1 = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.HALT)])
        prog2 = encode_program([Inst(op=Op.WAIT, flags=0), Inst(op=Op.WAIT, flags=1), Inst(op=Op.HALT)])
        observed: dict[str, object] = {"resets": 0, "runs": 0, "prog_bases": [], "prog_bytes": []}
        stop_ev = threading.Event()
        err_holder: list[BaseException] = []

        def _mmio_device_loop() -> None:
            cfd = os.open(str(ctrl_f), os.O_RDWR)
            dfd = os.open(str(dram_f), os.O_RDWR)
            cmm = mmap.mmap(cfd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            dmm = mmap.mmap(dfd, 65536, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                def r32(off: int) -> int:
                    return struct.unpack("<I", cmm[off : off + 4])[0]

                def w32(off: int, val: int) -> None:
                    cmm[off : off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

                while not stop_ev.is_set():
                    ctrl = r32(REG_CTRL)
                    if ctrl & 0x2:
                        observed["resets"] = int(observed["resets"]) + 1
                        w32(REG_CTRL, 0)
                        w32(REG_STATUS, 0)
                    elif ctrl & 0x1:
                        run_idx = int(observed["runs"]) + 1
                        observed["runs"] = run_idx
                        pb_lo = r32(REG_PROG_BASE_LO)
                        pb_hi = r32(REG_PROG_BASE_HI)
                        plen = r32(REG_PROG_LEN)
                        prog_base = pb_lo | ((pb_hi & 0xFF) << 32)
                        observed["prog_bases"].append(prog_base)  # type: ignore[union-attr]
                        observed["prog_bytes"].append(bytes(dmm[prog_base : prog_base + plen * 16]))  # type: ignore[union-attr]
                        w32(REG_CYCLE_COUNT, 10000 * run_idx + 2345)
                        w32(REG_INST_COUNT, plen)
                        w32(REG_DMA_BUSY_CYC, 4000 * run_idx)
                        w32(REG_MAC_BUSY_CYC, 6500 * run_idx)
                        w32(REG_VEC_BUSY_CYC, 1200 * run_idx)
                        w32(REG_OVERLAP_CYC, 3100 * run_idx)
                        w32(REG_BANK_CONFLICTS, 0)
                        w32(REG_AXI_RD_BEATS, 640 * run_idx)
                        w32(REG_AXI_RD_BURSTS, 10 * run_idx)
                        w32(REG_ICACHE_MISSES, 3 * run_idx)
                        w32(REG_AXI_WR_BEATS, 128 * run_idx)
                        w32(REG_AXI_WR_BURSTS, 4 * run_idx)
                        w32(REG_CTRL, 0)
                        w32(REG_STATUS, 1)
                    time.sleep(0.0005)
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                dmm.close()
                cmm.close()
                os.close(dfd)
                os.close(cfd)

        th = threading.Thread(target=_mmio_device_loop, daemon=True)
        th.start()
        try:
            with NativeBackend(
                kind="mmio",
                ctrl_path=ctrl_f,
                dram_path=dram_f,
                ctrl_size=4096,
                dram_size=65536,
                timeout_ms=2000,
            ) as mmio:
                payload = b"VeltaNativeMMIO!"
                mmio.write_dram(64, payload)
                assert mmio.read_dram(64, len(payload)) == payload

                # Run 1 (dram_used=100 -> aligns to 128; MMIO execute must bump _dram_write_seq)
                seq_mmio0 = mmio._dram_write_seq
                res1 = mmio.execute(prog1, 100)
                assert mmio._dram_write_seq > seq_mmio0
                assert res1.tag == "[fpga]"
                assert res1.cycles == 12345
                assert res1.insts == 2
                assert res1.dma_cycles == 4000
                assert res1.mac_cycles == 6500
                assert res1.vec_cycles == 1200
                assert res1.overlap_cycles == 3100
                assert res1.bank_conflicts == 0
                assert res1.axi_bursts == 10
                assert abs(res1.axi_avg_beats - 64.0) < 1e-9
                assert res1.icache_misses == 3
                assert res1.axi_wr_bursts == 4
                assert abs(res1.axi_wr_avg_beats - 32.0) < 1e-9

                # Back-to-back Run 2 (dram_used=200 -> aligns to 256, must reset STATUS=1 -> 0 first!)
                res2 = mmio.execute(prog2, 200)
                assert res2.tag == "[fpga]"
                assert res2.cycles == 22345
                assert res2.insts == 3
                assert res2.dma_cycles == 8000
                assert res2.mac_cycles == 13000
                assert res2.vec_cycles == 2400
                assert res2.overlap_cycles == 6200
                assert res2.axi_bursts == 20
                assert res2.icache_misses == 6
                assert res2.axi_wr_bursts == 8
                assert observed["resets"] == 2 and observed["runs"] == 2
                assert observed["prog_bases"] == [128, 256]
                assert observed["prog_bytes"] == [prog1, prog2]

                # Legacy direct MMIO IMEM loader parity
                mmio.load_program(prog1)
                ctrl_bytes = ctrl_f.read_bytes()
                assert struct.unpack("<I", ctrl_bytes[REG_PROG_LEN : REG_PROG_LEN + 4])[0] == 0
                assert struct.unpack("<I", ctrl_bytes[REG_IMEM_W3 : REG_IMEM_W3 + 4])[0] == struct.unpack(
                    "<I", prog1[28:32]
                )[0]
                _expect(ValueError, lambda: mmio.load_program(b"\x00" * (4097 * 16)))

                # Bounds, alignment, and empty program checks
                _expect(MemoryError, lambda: mmio.write_dram(65530, b"0123456789"))
                _expect(MemoryError, lambda: mmio.read_dram(65530, 10))
                _expect(MemoryError, lambda: mmio.execute(prog1, 65536))
                _expect(MemoryError, lambda: mmio.execute(prog1, 65520))
                _expect(ValueError, lambda: mmio.write_dram(-1, b"x"))
                _expect(ValueError, lambda: mmio.read_dram(0, -1))
                _expect(ValueError, lambda: mmio.execute(b"", 64))
                _expect(ValueError, lambda: mmio.execute(b"\x00" * 15, 64))
                _expect(ValueError, lambda: mmio.execute(prog1, -1))

            # Use after close raises RuntimeError
            _expect(RuntimeError, lambda: mmio.read_dram(0, 4))
        finally:
            stop_ev.set()
            th.join(timeout=2.0)
        assert not err_holder, f"Mock MMIO thread failed: {err_holder[0]!r}"

        # Execution timeout test (STATUS=0 stuck) + soft-reset timeout test (STATUS=1 stuck)
        ctrl_f.write_bytes(b"\x00" * 4096)
        with NativeBackend(
            kind="mmio",
            ctrl_path=ctrl_f,
            dram_path=dram_f,
            ctrl_size=4096,
            dram_size=65536,
            timeout_ms=40,
        ) as mmio_to:
            t0 = time.monotonic()
            _expect(TimeoutError, lambda: mmio_to.execute(prog1, 64))
            elapsed = time.monotonic() - t0
            assert 0.03 <= elapsed < 2.0, f"Unexpected timeout duration: {elapsed:.3f}s"

        ctrl_f.write_bytes(bytes(init_ctrl))
        with NativeBackend(
            kind="mmio",
            ctrl_path=ctrl_f,
            dram_path=dram_f,
            ctrl_size=4096,
            dram_size=65536,
            timeout_ms=40,
        ) as mmio_rst_to:
            _expect(TimeoutError, lambda: mmio_rst_to.execute(prog1, 64))

        # Invalid MMIO ctrl_size, non-page-aligned dram_offset, invalid dram_mode, and invalid verilator_bin
        _expect(
            ValueError,
            lambda: NativeBackend(kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=0x40, dram_size=4096),
        )
        _expect(
            ValueError,
            lambda: NativeBackend(
                kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=4096, dram_size=4096, dram_offset=64
            ),
        )
        _expect(ValueError, lambda: NativeBackend(kind="sim", dram_mode="", dram_mb=1))
        _expect(ValueError, lambda: NativeBackend(kind="sim", dram_mode="hbm4", dram_mb=1))
        old_env = os.environ.pop("VELTA_VERILATOR_BIN", None)
        try:
            _expect(ValueError, lambda: NativeBackend(kind="verilator", dram_mb=1))
        finally:
            if old_env is not None:
                os.environ["VELTA_VERILATOR_BIN"] = old_env
        _expect(OSError, lambda: NativeBackend(kind="verilator", verilator_bin=tdp / "nonexistent_bin", dram_mb=1))
        _expect(ValueError, lambda: NativeBackend(kind="unknown"))

        # Unified VerilatorAXIBackend supports dram_mode/clk_mhz/context-manager and CLI parser accepts both aliases
        fake_vbin = tdp / "fake_vbin"
        fake_vbin.write_bytes(b"")
        fake_vbin.chmod(0o755)
        with VerilatorAXIBackend(fake_vbin, dram_mb=1, dram_mode="ddr4", clk_mhz=300.0) as vb_ddr:
            assert vb_ddr.tag == "[verilator-axi4-ddr4]" and vb_ddr.dram_size == 1024 * 1024
            assert vb_ddr.axi_bin == fake_vbin and vb_ddr._dram_write_seq == 0
            vb_ddr.write_dram(0, b"velta")
            assert vb_ddr._dram_write_seq == 1 and vb_ddr.read_dram(0, 5) == b"velta"
        _expect(RuntimeError, lambda: vb_ddr.read_dram(0, 4))
        with VerilatorAXIBackend(fake_vbin, dram_mb=1, dram_mode="lpddr5x", clk_mhz=400.0) as vb_lp:
            assert vb_lp.tag == "[verilator-axi4-lpddr5x]"
        _expect(ValueError, lambda: VerilatorAXIBackend(fake_vbin, dram_mb=1, dram_mode="hbm4"))
        _expect(ValueError, lambda: VerilatorAXIBackend(fake_vbin, dram_mb=1, clk_mhz=-50.0))
        _expect(ValueError, lambda: VerilatorAXIBackend(fake_vbin, dram_mb=1, clk_mhz=float("nan")))
        _expect(ValueError, lambda: NativeBackend(kind="verilator", verilator_bin=fake_vbin, dram_mb=1, clk_mhz=-50.0))
        _expect(ValueError, lambda: NativeBackend(kind="verilator", verilator_bin=fake_vbin, dram_mb=1, clk_mhz=float("inf")))
        _expect(TypeError, lambda: VerilatorAXIBackend(fake_vbin, dram_mb=1, dram_size=4096))
        nonexec_vbin = tdp / "nonexec_vbin"
        nonexec_vbin.write_bytes(b"")
        nonexec_vbin.chmod(0o644)
        _expect(PermissionError, lambda: VerilatorAXIBackend(nonexec_vbin, dram_mb=1))

        from velta.__main__ import build_parser

        ap = build_parser()
        for be_flag, dm in (("verilator-axi4", "ddr4"), ("native-verilator", "lpddr5x")):
            ns = ap.parse_args(["run", "--model", "dummy", "--backend", be_flag, "--dram-mode", dm])
            assert ns.backend == be_flag and ns.dram_mode == dm


def test_vel28_slice2_runtime_regressions() -> None:
    """VEL-28 Slice 2: SimBackend CM, velta_set_timeout_ms, exec_verilator timeout, dead-link, realpath."""
    from velta.native import NativeBackend
    from velta.runtime import VeltaBackend

    # 1. Base VeltaBackend._dram_write_seq & SimBackend context manager + dram_size
    assert VeltaBackend._dram_write_seq == 0
    with SimBackend(dram_mb=1, cfg=FPGA_DDR4_CFG) as sbe:
        assert sbe.dram_size == 1024 * 1024 and sbe._dram_write_seq == 0
        sbe.write_dram(0, b"abcd")
        assert sbe._dram_write_seq == 1 and sbe.read_dram(0, 4) == b"abcd"

    prog = encode_program([Inst(op=Op.HALT)])
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)

        # 2. Hanging fake verilator binary times out cleanly via poll() + SIGKILL + waitpid in ~200ms
        hang_bin = tdp / "hang_vbin"
        hang_bin.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
        hang_bin.chmod(0o755)
        with NativeBackend(kind="verilator", verilator_bin=hang_bin, dram_mb=1, timeout_ms=200) as vb_to:
            t0 = time.monotonic()
            _expect(TimeoutError, lambda: vb_to.execute(prog, 64))
            dt = time.monotonic() - t0
            assert 0.12 <= dt < 3.0, f"Unexpected verilator timeout duration: {dt:.3f}s"

            # In-place set_timeout_ms works on an already-open context
            vb_to.set_timeout_ms(120)
            t1 = time.monotonic()
            _expect(TimeoutError, lambda: vb_to.execute(prog, 64))
            dt1 = time.monotonic() - t1
            assert 0.08 <= dt1 < 3.0, f"Unexpected updated timeout duration: {dt1:.3f}s"

        # 3. realpath() survives os.chdir() after opening relative verilator_bin + TMPDIR cleanup
        ok_bin = tdp / "ok_vbin"
        ok_bin.write_text(
            "#!/bin/sh\n"
            "mkdir -p \"$1/extra_dir\"\n"
            "touch \"$1/extra_dir/junk.txt\"\n"
            "cp \"$1/dram_init.bin\" \"$1/dram_rtl.bin\"\n"
            "echo '[verilator-axi4] cycles=10 insts=1 dma_cyc=0 overlap=0 bursts=1 avg_beats=1.0 bank_conflicts=0'\n",
            encoding="utf-8",
        )
        ok_bin.chmod(0o755)
        sub_tmp = tdp / "custom_tmp"
        sub_tmp.mkdir()
        orig_cwd = os.getcwd()
        orig_tmpdir = os.environ.get("TMPDIR")
        try:
            os.environ["TMPDIR"] = str(sub_tmp)
            os.chdir(tdp)
            with VerilatorAXIBackend("./ok_vbin", dram_mb=1, cfg=FPGA_DDR4_CFG) as vb_rel:
                os.chdir("/tmp")
                res = vb_rel.execute(prog, 64)
                assert res.tag == "[verilator-axi4]" and res.cycles == 10
        finally:
            os.chdir(orig_cwd)
            if orig_tmpdir is not None:
                os.environ["TMPDIR"] = orig_tmpdir
            else:
                os.environ.pop("TMPDIR", None)
        assert list(sub_tmp.iterdir()) == [], f"TempDirGuard leaked files: {list(sub_tmp.iterdir())}"

        # 4. MMIO 0xFFFFFFFF PCIe dead-link -> OSError (VELTA_ERR_IO) + in-place timeout override
        ctrl_f = tdp / "ctrl_dead.bin"
        dram_f = tdp / "dram_dead.bin"
        ctrl_buf = bytearray(4096)
        ctrl_buf[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 0xFFFFFFFF)
        ctrl_f.write_bytes(bytes(ctrl_buf))
        dram_f.write_bytes(b"\x00" * 65536)
        with FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=2000.0) as fpga_dead:
            _expect(OSError, lambda: fpga_dead.execute(prog, 64))

        ctrl_f.write_bytes(b"\x00" * 4096)
        with FPGAMmioBackend(ctrl_f, dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=5000.0) as fpga_ov:
            t0 = time.monotonic()
            _expect(TimeoutError, lambda: fpga_ov.execute(prog, 64, timeout_ms=50.0))
            dt = time.monotonic() - t0
            assert 0.03 <= dt < 2.0, f"In-place timeout override failed: {dt:.3f}s"

        # 5. _select_so_path XDG_CACHE_HOME="" and relative path fall back to absolute ~/.cache/velta (never CWD)
        from velta.native import _select_so_path

        ro_csrc = tdp / "ro_csrc"
        ro_csrc.mkdir()
        ro_csrc.chmod(0o555)
        old_xdg = os.environ.get("XDG_CACHE_HOME")
        try:
            for bad_xdg in ("", "   ", "relative/path"):
                os.environ["XDG_CACHE_HOME"] = bad_xdg
                so_p, _ = _select_so_path(ro_csrc, float("inf"), rebuild=True)
                assert so_p.is_absolute() and so_p == (Path.home() / ".cache" / "velta" / "libvelta.so"), (
                    f"Unexpected fallback path for XDG_CACHE_HOME={bad_xdg!r}: {so_p}"
                )
            custom_xdg = tdp / "custom_xdg"
            os.environ["XDG_CACHE_HOME"] = str(custom_xdg)
            so_c, needs_c = _select_so_path(ro_csrc, float("inf"), rebuild=True)
            assert so_c == custom_xdg / "velta" / "libvelta.so" and needs_c
        finally:
            ro_csrc.chmod(0o755)
            if old_xdg is not None:
                os.environ["XDG_CACHE_HOME"] = old_xdg
            else:
                os.environ.pop("XDG_CACHE_HOME", None)


def test_native_default_timeout_and_mmio_soft_rst_pend() -> None:
    """Verify NativeBackend default timeout_ms==0 and MMIO polling waits on STATUS[1] (soft_rst_pend)."""
    import inspect
    from velta.native import NativeBackend

    assert inspect.signature(NativeBackend.__init__).parameters["timeout_ms"].default == 0

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ctrl_f, dram_f = tdp / "ctrl.bin", tdp / "dram.bin"
        init_ctrl = bytearray(4096)
        init_ctrl[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 0x3)  # halted | soft_rst_pend
        ctrl_f.write_bytes(bytes(init_ctrl))
        dram_f.write_bytes(b"\x00" * 65536)

        prog = encode_program([Inst(op=Op.HALT)])
        state = {"early_start": False, "ran": False}
        stop_ev = threading.Event()
        err_holder: list[BaseException] = []

        def _device() -> None:
            cfd = os.open(str(ctrl_f), os.O_RDWR)
            cmm = mmap.mmap(cfd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                def r32(off: int) -> int:
                    return struct.unpack("<I", cmm[off : off + 4])[0]

                def w32(off: int, val: int) -> None:
                    cmm[off : off + 4] = struct.pack("<I", val & 0xFFFFFFFF)

                while not stop_ev.is_set():
                    ctrl = r32(REG_CTRL)
                    if ctrl & 0x2:
                        w32(REG_CTRL, 0)
                        # Clear halted (bit 0) first while keeping soft_rst_pend (bit 1) set!
                        w32(REG_STATUS, 0x2)
                        time.sleep(0.02)
                        if r32(REG_CTRL) & 0x1:
                            state["early_start"] = True
                        w32(REG_STATUS, 0x0)
                    elif ctrl & 0x1:
                        state["ran"] = True
                        w32(REG_CYCLE_COUNT, 123)
                        w32(REG_CTRL, 0)
                        w32(REG_STATUS, 0x1)
                    time.sleep(0.0005)
            except BaseException as exc:
                err_holder.append(exc)
            finally:
                cmm.close()
                os.close(cfd)

        th = threading.Thread(target=_device, daemon=True)
        th.start()
        try:
            with NativeBackend(
                kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=2000
            ) as mmio:
                res = mmio.execute(prog, 64)
                assert res.cycles == 123
        finally:
            stop_ev.set()
            th.join(timeout=2.0)
        assert not err_holder, f"Mock MMIO thread failed: {err_holder[0]!r}"
        assert state["ran"] and not state["early_start"], "Host issued CTRL.start while STATUS[1] soft_rst_pend was high"

        # Stuck STATUS=0x2 (halted=0, soft_rst_pend=1) MUST time out on soft-reset wait
        stuck_ctrl = bytearray(4096)
        stuck_ctrl[REG_STATUS : REG_STATUS + 4] = struct.pack("<I", 0x2)
        ctrl_f.write_bytes(bytes(stuck_ctrl))
        with NativeBackend(
            kind="mmio", ctrl_path=ctrl_f, dram_path=dram_f, ctrl_size=4096, dram_size=65536, timeout_ms=40
        ) as mmio_stuck:
            _expect(TimeoutError, lambda: mmio_stuck.execute(prog, 64))


TESTS = (
    test_fpga_mmio_backend_and_gguf_compiled_decode,
    test_native_libvelta_runtime,
    test_vel28_slice2_runtime_regressions,
    test_native_default_timeout_and_mmio_soft_rst_pend,
)
