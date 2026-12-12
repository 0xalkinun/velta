"""libvelta, the C/C++ host runtime, against the Python simulator backend."""

from __future__ import annotations

import re

import numpy as np
import pytest

from velta.isa import GemmFmt, dma_load, dma_store, encode_program, gemm, halt, wait_comp, wait_dma
from velta.native import NativeBackend, ensure_libvelta
from velta.quant import bf16_bytes_to_f32, bf16_round, dequantize, f32_to_bf16_bytes, pack_blocks, quantize
from velta.runtime import FPGAMmioBackend, SimBackend, VerilatorAXIBackend
from velta.sim import KINTEX7_480T_CFG

pytestmark = pytest.mark.native


def test_libvelta_builds() -> None:
    assert ensure_libvelta().is_file()


def test_mmio_needs_paths() -> None:
    with pytest.raises(ValueError, match="needs ctrl_path and dram_path"):
        NativeBackend(kind="mmio")


def test_native_sim_backend_matches_python_backend() -> None:
    rng = np.random.default_rng(99)
    a = rng.standard_normal((4, 64)).astype(np.float32) * 0.5
    w = quantize(rng.standard_normal((32, 64)).astype(np.float32) * 0.2, "mx4")
    prog = encode_program([
        dma_load(0x0000, 0x0000, a.size * 2, slot=0),
        dma_load(0x1000, 0x1000, len(pack_blocks(w)), slot=1),
        wait_dma(0),
        gemm(0x4000, 0x0000, 0x1000, 4, 32, 64, fmt=GemmFmt.MX4),
        wait_comp(),
        dma_store(0x4000, 0x4000, 4 * 32 * 2, slot=0),
        wait_dma(0),
        halt(),
    ])
    with (
        SimBackend(dram_mb=4, cfg=KINTEX7_480T_CFG) as py_be,
        NativeBackend(kind="sim", dram_mb=4, cfg=KINTEX7_480T_CFG) as native_be,
    ):
        results = []
        outputs = []
        for backend in (py_be, native_be):
            backend.write_dram(0x0000, f32_to_bf16_bytes(a))
            backend.write_dram(0x1000, pack_blocks(w))
            results.append(backend.execute(prog, dram_used=0x5000))
            outputs.append(bf16_bytes_to_f32(backend.read_dram(0x4000, 4 * 32 * 2), (4, 32)))
    py_res, native_res = results
    py_y, native_y = outputs
    assert np.array_equal(py_y, native_y)
    assert py_res.cycles == native_res.cycles
    assert py_res.insts == native_res.insts
    assert py_res.tag == "[sim]"
    assert native_res.tag == "[sim]"
    ref = bf16_round((bf16_round(a) @ dequantize(w).T).astype(np.float32))
    assert np.allclose(native_y, ref, atol=1e-5)


def test_missing_verilator_binary_names_path_and_env_var(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "Vvelta_axi_top"
    with pytest.raises(FileNotFoundError, match=f"{re.escape(str(missing))}.*VELTA_VERILATOR_BIN"):
        VerilatorAXIBackend(missing)
    missing.write_bytes(b"")
    with pytest.raises(PermissionError, match=re.escape(str(missing))):
        VerilatorAXIBackend(missing)
    monkeypatch.delenv("VELTA_VERILATOR_BIN", raising=False)
    with pytest.raises(FileNotFoundError, match="No Verilator binary given.*VELTA_VERILATOR_BIN"):
        VerilatorAXIBackend()


def test_mmio_on_plain_files_checks_programs_in_libvelta(tmp_path) -> None:
    ctrl, dram = tmp_path / "ctrl", tmp_path / "dram"
    ctrl.write_bytes(bytes(4096))
    dram.write_bytes(bytes(64 * 1024))
    with FPGAMmioBackend(ctrl, dram, dram_size=64 * 1024, timeout_ms=200) as be:
        assert be.tag == "[fpga]"
        with pytest.raises(ValueError, match="multiple of 16 bytes"):
            be.execute(bytes(15), 0)
        with pytest.raises(MemoryError, match="dram_used exceeds DRAM size"):
            be.execute(bytes(16), 64 * 1024 + 1)
        with pytest.raises(MemoryError, match="exceeds mapped DRAM size"):
            be.execute(bytes(32), 64 * 1024 - 16)
        # The control file never sets STATUS.halted.
        with pytest.raises(TimeoutError, match="timed out"):
            be.execute(bytes(16), 0)


@pytest.mark.parametrize("body", ["sleep 5", "sleep 5 &\necho '[verilator-axi4] cycles=1'"])
def test_verilator_harness_past_the_deadline_times_out(tmp_path, body) -> None:
    """A harness that runs too long, or exits but leaves a child holding stdout, is killed with its group."""
    harness = tmp_path / "harness.sh"
    harness.write_text(f"#!/bin/sh\n{body}\n")
    harness.chmod(0o755)
    be = NativeBackend("verilator", verilator_bin=harness, dram_size=4096, timeout_ms=300)
    with be, pytest.raises(TimeoutError, match="timed out"):
        be.execute(bytes(16), 0)
