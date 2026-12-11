"""The `velta` command line."""

from __future__ import annotations

import subprocess
import sys

import pytest

from helpers import SMOLLM
from velta.__main__ import RUN_CFGS, _cfg_label, main
from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG

PROMPT_IDS = "504,3575,282,4649,314"  # "The capital of France is"


def _velta(*args: str) -> str:
    """Run `python -m velta ARGS` in a subprocess and return its stdout."""
    cmd = [sys.executable, "-m", "velta", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "velta 0.2.0 (ISA v0.2)"


def test_verify_mlp_matches_readme(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify", "--target", "mlp"]) == 0
    out = capsys.readouterr().out
    # The README quotes this line. The cos digits vary with the BLAS library.
    assert out.startswith("verify mlp [sim]: cos=0.9999")
    assert out.rstrip().endswith("bank_proof=True conflicts=0 cycles=32334")


def test_run_cfg_choices() -> None:
    assert RUN_CFGS["rtl"][1] is RTL_EXACT_CFG
    assert RUN_CFGS["kintex7"][1] is KINTEX7_480T_CFG
    assert RUN_CFGS["edge"][1] is EDGE_LPDDR5X_CFG


@pytest.mark.parametrize(
    ("cfg", "label"),
    [
        (RTL_EXACT_CFG, "RTL_EXACT_CFG 250 MHz 3.2 GB/s"),
        (KINTEX7_480T_CFG, "KINTEX7_480T_CFG (idealized) 200 MHz 12.8 GB/s"),
        (EDGE_LPDDR5X_CFG, "EDGE_LPDDR5X_CFG (hypothetical, idealized) 1000 MHz 68 GB/s"),
    ],
    ids=["rtl", "kintex7", "edge"],
)
def test_cfg_label(cfg, label: str) -> None:
    assert _cfg_label(cfg) == label


def test_run_rejects_unknown_cfg(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--cfg", "asic"])
    assert exc_info.value.code == 2
    assert "--cfg" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["verilator", "fpga"])
def test_run_rejects_cfg_with_hardware_backend(
    backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--backend", backend, "--cfg", "rtl"])
    assert exc_info.value.code == 2
    assert "--cfg applies only to --backend sim" in capsys.readouterr().err


@pytest.mark.hf(SMOLLM)
def test_run_prints_cfg_and_cycles_per_cfg() -> None:
    cycles = {}
    for key, (_, cfg) in RUN_CFGS.items():
        out = _velta(
            "run", SMOLLM, "--token-ids", "504", "--max-tokens", "1", "--layers", "1",
            "--cfg", key,
        )
        assert f"cfg: {_cfg_label(cfg)}" in out
        assert "tok/s simulated" in out
        assert "bank_conflicts=0" in out
        cycles[key] = out.split(" cyc/tok")[0].rsplit("| ", 1)[1]
    assert len(set(cycles.values())) == 3, cycles


@pytest.mark.slow
@pytest.mark.hf(SMOLLM)
def test_run_smollm_with_token_ids() -> None:
    out = _velta("run", SMOLLM, "--token-ids", PROMPT_IDS, "--max-tokens", "4", "--fmt", "mx8")
    assert "[sim]" in out
    assert "tok/s simulated" in out
    assert "GB/s" in out
    assert "bank_proof=True" in out
    assert "bank_conflicts=0" in out
    assert "7042" in out  # " Paris"
    assert "cfg: RTL_EXACT_CFG 250 MHz 3.2 GB/s" in out
