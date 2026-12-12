"""The `velta` command line."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import velta.__main__ as cli
from helpers import SMOLLM
from velta.__main__ import RUN_CFGS, _cfg_label, main
from velta.sim import KINTEX7_480T_CFG, RTL_EXACT_CFG
from velta.weights import resolve_model_path


def _velta(*args: str) -> str:
    """Run `python -m velta ARGS` in a subprocess and return its stdout."""
    cmd = [sys.executable, "-m", "velta", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "velta 0.3.0 (ISA v0.2)"


def test_verify_mlp_matches_readme(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["verify"]) == 0
    out = capsys.readouterr().out
    # The README quotes this line. The cos digits vary with the BLAS library.
    assert out.startswith("verify mlp [sim]: cos=0.9999")
    assert out.rstrip().endswith("bank_proof=True conflicts=0 cycles=32334")


def test_run_cfg_choices() -> None:
    assert RUN_CFGS["rtl"][1] is RTL_EXACT_CFG
    assert RUN_CFGS["kintex7"][1] is KINTEX7_480T_CFG


@pytest.mark.parametrize(
    ("cfg", "label"),
    [
        (RTL_EXACT_CFG, "RTL_EXACT_CFG 250 MHz 3.2 GB/s"),
        (KINTEX7_480T_CFG, "KINTEX7_480T_CFG (idealized) 200 MHz 12.8 GB/s"),
    ],
    ids=["rtl", "kintex7"],
)
def test_cfg_label(cfg, label: str) -> None:
    assert _cfg_label(cfg) == label


def test_run_rejects_unknown_cfg(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--cfg", "asic"])
    assert exc_info.value.code == 2
    assert "--cfg" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["verilator", "fpga"])
def test_run_rejects_cfg_with_hardware_backend(backend: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--backend", backend, "--cfg", "rtl"])
    assert exc_info.value.code == 2
    assert "--cfg applies only to --backend sim" in capsys.readouterr().err


def test_no_subcommand_prints_help_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert capsys.readouterr().err.startswith("usage: velta")


def test_run_fpga_needs_device_paths(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--backend", "fpga", "--ctrl-path", "/dev/uio0"])
    assert exc_info.value.code == 2
    assert "--backend fpga needs --ctrl-path and --dram-path" in capsys.readouterr().err


def test_run_missing_model_prints_download_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert main(["run", "org/missing", "--token-ids", "1"]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert 'hf download org/missing --include "*.json" --include "*.safetensors"' in err


def test_run_prompt_without_tokenizer_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_has_mod", lambda name: False)
    (tmp_path / "tokenizer.json").write_text("{}")
    assert main(["run", str(tmp_path), "--prompt", "hi"]) == 2
    err = capsys.readouterr().err
    assert "cannot tokenize --prompt" in err
    assert "pip install tokenizers" in err


def test_run_default_prompt_without_tokenizer_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_has_mod", lambda name: False)
    assert main(["run", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "cannot tokenize the default prompt" in err
    assert "no tokenizer.json" in err
    assert "--prompt" not in err


def test_run_model_dir_without_safetensors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", str(tmp_path), "--token-ids", "1"]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert "No .safetensors files found" in err


def _one_line_error(capsys: pytest.CaptureFixture[str], argv: list[str]) -> str:
    """Run main(argv), check that it fails with one `velta: ...` line, and return that line."""
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("velta: ") and err.count("\n") == 1, err
    return err


@pytest.mark.parametrize("ids", ["1, 2,x", ",", "1.5"])
def test_run_rejects_bad_token_ids(ids: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert "--token-ids needs comma-separated" in _one_line_error(capsys, ["run", str(tmp_path), "--token-ids", ids])


def test_run_checks_token_ids_against_the_vocab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "config.json").write_text('{"vocab_size": 10}')
    for ids, bad in (("1,10", "10"), ("-1", "-1")):
        err = _one_line_error(capsys, ["run", str(tmp_path), "--token-ids", ids])
        assert f"--token-ids has token id {bad}, outside the model's vocabulary of 0 to 9" in err


def test_run_prompt_and_token_ids_exclude_each_other(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--prompt", "hi", "--token-ids", "1"])
    assert exc_info.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_run_help_shows_the_default_prompt(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    assert repr(cli.DEFAULT_PROMPT) in " ".join(capsys.readouterr().out.split())


def test_run_name_without_slash_lists_tested_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    err = _one_line_error(capsys, ["run", "smollm", "--token-ids", "1"])
    assert cli.TESTED_MODELS in err and "hf download" not in err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--layers", "0"], "argument --layers: needs a positive integer, got 0"),
        (["--max-tokens", "0"], "argument --max-tokens: needs a positive integer, got 0"),
        (["--max-ctx", "x"], "argument --max-ctx: needs a positive integer, got x"),
        (["--backend", "verilator"], "--backend verilator needs the Verilator binary: pass --verilator-bin"),
    ],
)
def test_run_parse_errors(
    args: list[str], message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("VELTA_VERILATOR_BIN", raising=False)
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "x", "--token-ids", "1", *args])
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["./nope", "--token-ids", "1"], "./nope: no such directory"),
        ([".", "--token-ids", "1,2,3", "--max-ctx", "2"], "the prompt has 3 tokens, more than --max-ctx 2"),
    ],
)
def test_run_errors(
    args: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert message in _one_line_error(capsys, ["run", *args])


def test_run_verilator_without_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VELTA_VERILATOR_BIN", str(tmp_path / "missing"))
    with pytest.raises(SystemExit) as exc_info:
        main(["run", str(tmp_path), "--token-ids", "1", "--backend", "verilator"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert str(tmp_path / "missing") in err and "--verilator-bin" in err


def test_run_verilator_binary_not_executable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vbin = tmp_path / "vbin"
    vbin.write_text("")
    with pytest.raises(SystemExit) as exc_info:
        main(["run", str(tmp_path), "--token-ids", "1", "--backend", "verilator", "--verilator-bin", str(vbin)])
    assert exc_info.value.code == 2
    assert "an executable file" in capsys.readouterr().err


def test_run_fpga_missing_device(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = str(tmp_path / "uio0")
    argv = ["run", str(tmp_path), "--token-ids", "1", "--backend", "fpga"]
    argv += ["--ctrl-path", missing, "--dram-path", missing]
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code == 2
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "cannot read"),
        ("not json", 'is not a JSON file with a list of integer token ids under "ids"'),
        ('{"ids": [1, "2"]}', "list of integer token ids"),
        ('{"tokenizer": "org/other", "ids": [10]}', "(ids for org/other) has token id 10, outside"),
    ],
    ids=["missing", "not-json", "string-id", "other-vocab"],
)
def test_accuracy_checks_the_token_file(
    content: str | None, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "_has_mod", lambda name: True)
    (tmp_path / "config.json").write_text('{"vocab_size": 10}')
    tokens = tmp_path / "ids.json"
    if content is not None:
        tokens.write_text(content)
    assert message in _one_line_error(capsys, ["accuracy", str(tmp_path), str(tokens)])


def _snapshot(repo: Path, name: str, mtime: float) -> Path:
    snap = repo / "snapshots" / name
    snap.mkdir(parents=True)
    os.utime(snap, (mtime, mtime))
    return snap


def test_resolve_model_path_prefers_refs_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--name"
    pinned = _snapshot(repo, "bbb", 1000)
    _snapshot(repo, "aaa", 2000)
    _snapshot(repo, "ccc", 3000)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("bbb\n")
    assert resolve_model_path("org/name") == pinned


def test_resolve_model_path_falls_back_to_newest_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--name"
    newest = _snapshot(repo, "aaa", 2000)
    _snapshot(repo, "zzz", 1000)
    assert resolve_model_path("org/name") == newest
    # A refs/main that names a missing snapshot also falls back.
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("gone")
    assert resolve_model_path("org/name") == newest
    # So does an empty one, which must not resolve to the snapshots dir itself.
    (repo / "refs" / "main").write_text("\n")
    assert resolve_model_path("org/name") == newest


@pytest.mark.hf(SMOLLM)
def test_run_prints_cfg_and_cycles_per_cfg() -> None:
    cycles = {}
    for key, (_, cfg) in RUN_CFGS.items():
        out = _velta("run", SMOLLM, "--token-ids", "504", "--max-tokens", "1", "--layers", "1", "--cfg", key)
        assert f"cfg: {_cfg_label(cfg)}" in out
        assert "[sim]" in out
        assert "tok/s simulated" in out
        assert "avg DRAM" in out
        assert "bank_proof=True" in out
        assert "bank_conflicts=0" in out
        cycles[key] = out.split(" cyc/tok")[0].rsplit("| ", 1)[1]
    assert len(set(cycles.values())) == 2, cycles


TEXT = str(Path(__file__).parent / "accuracy_text.json")


def test_accuracy_needs_torch_and_transformers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_has_mod", lambda name: False)
    assert main(["accuracy", SMOLLM, TEXT]) == 2
    assert "needs torch and transformers" in capsys.readouterr().err


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(SMOLLM)
def test_accuracy_mx4_keeps_an_mx8_head(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("transformers")
    assert main(["accuracy", SMOLLM, TEXT, "--fmt", "mx4"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith("fp32, 7494 tokens: perplexity ")
    assert second.startswith("mx4 layers, mx8 head, 5.09 bits/weight: perplexity ")


@pytest.mark.slow
@pytest.mark.torch
@pytest.mark.hf(SMOLLM)
def test_accuracy_check_sim_compares_tilesim(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("transformers")
    tokens = tmp_path / "ids.json"
    tokens.write_text(json.dumps({"ids": json.loads(Path(TEXT).read_text(encoding="utf-8"))["ids"][:8]}))
    assert main(["accuracy", SMOLLM, str(tokens), "--check-sim", "4"]) == 0
    last = capsys.readouterr().out.splitlines()[-1]
    assert last.startswith("TileSim, first 4 tokens: mean logit cosine ")
    assert float(last.split("cosine ")[1].split(" ")[0]) >= 0.999
