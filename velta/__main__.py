"""Velta command-line interface."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

from velta import __version__
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.isa import ISA_VERSION
from velta.quant import FORMATS
from velta.runner import GPTQ_SEQ_LEN, GPTQ_SEQS, accuracy_stats, default_head_fmt, gptq_model, hf_hidden, load_model
from velta.runtime import FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sim import KINTEX7_480T_CFG, RTL_EXACT_CFG, TileConfig
from velta.weights import resolve_model_path

# Timing configs selectable with `velta run --cfg`. Only RTL_EXACT_CFG is calibrated to RTL.
RUN_CFGS: dict[str, tuple[str, TileConfig]] = {
    "rtl": ("RTL_EXACT_CFG", RTL_EXACT_CFG),
    "kintex7": ("KINTEX7_480T_CFG (idealized)", KINTEX7_480T_CFG),
}
TESTED_MODELS = "HuggingFaceTB/SmolLM-135M and Qwen/Qwen3.5-0.8B"
DEFAULT_PROMPT = "The capital of France is"


class CliError(Exception):
    """A user error. main() prints it as one `velta: ...` line and exits with status 2."""


def _cfg_label(cfg: TileConfig) -> str:
    name = next((n for n, c in RUN_CFGS.values() if c is cfg), cfg.name)
    return f"{name} {cfg.clock_ghz * 1000:g} MHz {cfg.dram_bw_gbs:g} GB/s"


def _pos_int(s: str) -> int:
    if not s.isdigit() or int(s) < 1:
        raise argparse.ArgumentTypeError(f"needs a positive integer, got {s}")
    return int(s)


def _has_mod(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / d) if d > 0 else 1.0


def _swiglu_ref(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray) -> np.ndarray:
    gate = x @ wg.T
    return ((gate / (1.0 + np.exp(-gate))) * (x @ wu.T)) @ wd.T


def _verify_mlp() -> int:
    rng = np.random.default_rng(0)
    g = IRGraph("verify_mlp")
    x = g.input("x", (2, 128), "bf16")
    weights = []
    for name, shape in (("wg", (256, 128)), ("wu", (256, 128)), ("wd", (128, 256))):
        data = rng.standard_normal(shape).astype(np.float32) * 0.1
        weights.append(g.weight(name, data, "mx8"))
    y = g.swiglu(x, *weights, fmt="mx8")
    g.mark_output(y)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    xin = rng.standard_normal((2, 128)).astype(np.float32)
    outs, res = cg.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": xin})
    c = _cos(outs[y], _swiglu_ref(xin, g.weights["wg"], g.weights["wu"], g.weights["wd"]))
    print(
        f"verify mlp [sim]: cos={c:.6f} bank_proof={cg.bank_proof.verified} "
        f"conflicts={res.bank_conflicts} cycles={res.cycles}"
    )
    return 0 if (c > 0.999 and cg.bank_proof.verified and res.bank_conflicts == 0) else 1


def _load_tokenizer(model_dir: object) -> tuple[object, object] | str:
    """Return (encode, decode), or a short reason why no tokenizer could be loaded."""
    tok_file = f"{model_dir}/tokenizer.json"
    if not os.path.isfile(tok_file):
        return f"there is no tokenizer.json in {model_dir}"
    if not _has_mod("tokenizers"):
        return "tokenizers is not installed (pip install tokenizers)"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_file)
    return (lambda s: list(tok.encode(s).ids)), tok.decode


def _model_dir(name: str) -> Path:
    try:
        return resolve_model_path(name)
    except FileNotFoundError as exc:
        bare = f"{name} is not a model directory or an org/name repo id. Tested models: {TESTED_MODELS}"
        raise CliError(str(exc) if "/" in name else bare) from None


def _check_ids(ids: list[int], model_dir: Path, what: str) -> None:
    """Raise CliError if a token id is outside the vocabulary. Skip a directory without config.json."""
    cfg_file = model_dir / "config.json"
    if not cfg_file.is_file():
        return
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    vocab = int(raw.get("text_config", raw)["vocab_size"])
    bad = [i for i in ids if not 0 <= i < vocab]
    if bad:
        raise CliError(f"{what} has token id {bad[0]}, outside the model's vocabulary of 0 to {vocab - 1}")


def _run_model(ns: argparse.Namespace) -> int:
    model_dir = _model_dir(ns.model)
    if ns.token_ids is not None:
        try:
            pids = [int(t) for t in ns.token_ids.split(",") if t.strip()]
        except ValueError:
            pids = []
        if not pids:
            raise CliError(f"--token-ids needs comma-separated integers, got {ns.token_ids!r}")
        _check_ids(pids, model_dir, "--token-ids")
    else:
        tokenizer = _load_tokenizer(model_dir)
        if isinstance(tokenizer, str):
            what = "--prompt" if ns.prompt is not None else "the default prompt"
            raise CliError(f"cannot tokenize {what}: {tokenizer}. Or pass --token-ids.")
        prompt = DEFAULT_PROMPT if ns.prompt is None else ns.prompt
        enc, dec = tokenizer
        pids = enc(prompt)
    if len(pids) > ns.max_ctx:
        raise CliError(f"the prompt has {len(pids)} tokens, more than --max-ctx {ns.max_ctx}")
    be: VeltaBackend | None = None
    dram_mb = ns.dram_mb or 256
    try:
        if ns.backend == "verilator":
            be = VerilatorAXIBackend(axi_bin=ns.verilator_bin, dram_mb=dram_mb, cfg=RTL_EXACT_CFG)
        elif ns.backend == "fpga":
            be = FPGAMmioBackend(ns.ctrl_path, ns.dram_path, dram_size=dram_mb * 1024 * 1024, cfg=RTL_EXACT_CFG)
    except (OSError, ValueError) as exc:
        raise CliError(str(exc)) from None
    try:
        cfg = RUN_CFGS[ns.cfg or "rtl"][1]
        try:
            model = load_model(
                ns.model, fmt=ns.fmt, backend=be, cfg=cfg, max_ctx=ns.max_ctx, n_layers=ns.layers,
                dram_mb=ns.dram_mb, head_fmt=ns.head_fmt,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise CliError(str(exc)) from None
        gen_ids, results = model.generate(pids, max_new_tokens=ns.max_tokens)
        if ns.token_ids is not None:
            print(f"tokens: {pids} -> {gen_ids}")
        else:
            print(f"{prompt}{dec(gen_ids)}")
        if len(gen_ids) < ns.max_tokens and gen_ids[-1] not in model.eos_token_ids:
            print(f"velta: --max-ctx {ns.max_ctx} stopped generation after {len(gen_ids)} tokens", file=sys.stderr)
        tot_cyc = sum(r.cycles for r in results)
        cyc_tok = tot_cyc / max(1, len(results))
        tok_s = (model.cfg.clock_ghz * 1e9) / cyc_tok if cyc_tok > 0 else 0.0
        bw = (sum(r.eff_dram_bw_gbs * r.cycles for r in results) / tot_cyc) if tot_cyc > 0 else 0.0
        bc = sum(r.bank_conflicts for r in results)
        kind = f"at {model.cfg.clock_ghz * 1000:g} MHz, from cycle counters" if ns.backend == "fpga" else "simulated"
        print(f"cfg: {_cfg_label(model.cfg)}")
        print(
            f"run {ns.model} {model.backend.tag} ({model.fmt}, head {model.head_fmt}, {model.num_layers}L): "
            f"{tok_s:.2f} tok/s {kind} | {cyc_tok:,.0f} cyc/tok | avg DRAM {bw:.2f} GB/s | "
            f"bank_proof={model.bank_proof_verified} | bank_conflicts={bc}"
        )
        return 0 if (model.bank_proof_verified and bc == 0) else 1
    finally:
        if be is not None and hasattr(be, "close"):
            be.close()


def _accuracy(ns: argparse.Namespace) -> int:
    if not (_has_mod("torch") and _has_mod("transformers")):
        raise CliError("accuracy needs torch and transformers: pip install -e '.[torch,hf]'")
    model_dir = _model_dir(ns.model)
    try:
        data = json.loads(Path(ns.tokens).read_text(encoding="utf-8"))
    except OSError as exc:
        raise CliError(f"cannot read {ns.tokens}: {exc.strerror}") from None
    except ValueError:
        data = None
    ids = data.get("ids") if isinstance(data, dict) else None
    if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
        raise CliError(f'{ns.tokens} is not a JSON file with a list of integer token ids under "ids"')
    tok = data.get("tokenizer")
    _check_ids(ids, model_dir, ns.tokens if tok is None else f"{ns.tokens} (ids for {tok})")
    import transformers
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    head_fmt = default_head_fmt(ns.fmt, ns.head_fmt)
    ref, _ = hf_hidden(_model_dir(ns.ref) if ns.ref else model_dir, ids)
    out, bits = hf_hidden(model_dir, ids, ns.fmt, head_fmt)
    st = accuracy_stats(ref, out, ids)
    print(f"fp32, {len(ids)} tokens: perplexity {st['ref_ppl']:.2f}")
    print(
        f"{ns.fmt} layers, {head_fmt} head, {bits:.2f} bits/weight: perplexity {st['ppl']:.2f} | "
        f"top-1 match {100 * st['top1']:.1f}% | KL {st['kl']:.4f}"
    )
    if ns.check_sim > 1024:
        raise CliError("--check-sim is at most 1024, the scoring window")
    n = min(ns.check_sim, len(ids))
    if n > 0:
        # Run the same weights on TileSim and compare with the transformers logits.
        model = load_model(model_dir, fmt=ns.fmt, head_fmt=head_fmt, max_ctx=n)
        sim = np.stack([model.step(t)[0] for t in ids[:n]])
        logits = out[0][:n] @ out[1].T
        cos = np.mean([_cos(a, b) for a, b in zip(sim, logits)])
        same = int(np.sum(sim.argmax(-1) == logits.argmax(-1)))
        print(f"TileSim, first {n} tokens: mean logit cosine {cos:.4f} | same top-1 at {same} of {n} positions")
    return 0


def _gptq(ns: argparse.Namespace) -> int:
    if not (_has_mod("torch") and _has_mod("transformers")):
        raise CliError("gptq needs torch and transformers: pip install -e '.[torch,hf]'")
    model_dir, out_dir = _model_dir(ns.model), Path(ns.out_dir)
    if out_dir.exists():
        raise CliError(f"{out_dir} already exists")
    try:
        text = Path(ns.calib_text).read_text(encoding="utf-8")
    except OSError as exc:
        raise CliError(f"cannot read {ns.calib_text}: {exc.strerror}") from None
    except UnicodeDecodeError:
        raise CliError(f"{ns.calib_text} is not UTF-8 text") from None
    import transformers
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    try:
        n = gptq_model(model_dir, text, out_dir)
    except (ValueError, OSError) as exc:  # OSError: such as a leftover OUT_DIR.tmp
        raise CliError(str(exc)) from None
    print(f"wrote {out_dir}: {n} linear weights rounded to MX4 by GPTQ; run it with --fmt mx4")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="velta", description="Velta compiler and simulator CLI")
    ap.add_argument("--version", action="store_true", help="print the Velta and ISA versions")
    sub = ap.add_subparsers(dest="cmd")
    _, rp, ap_acc, gp = (sub.add_parser(name, help=text, description=text) for name, text in (
        ("verify", "compile a small MLP, run it on TileSim, and check it against NumPy"),
        ("run", "generate tokens with a model from the Hugging Face cache or a local directory"),
        ("accuracy", "compare a weight format to fp32, in Hugging Face transformers"),
        ("gptq", "write a copy of a model with its layer weights rounded to MX4 by GPTQ"),
    ))
    rp.epilog = "example: velta run HuggingFaceTB/SmolLM-135M --token-ids 504,3575,282,4649,314"
    for p in (rp, ap_acc):
        p.add_argument("model", help="Hugging Face repo id in the local cache, or a local model directory")
        p.add_argument("--fmt", choices=FORMATS, default="mx8", help="linear weight format (default: mx8)")
        p.add_argument("--head-fmt", choices=FORMATS, help="output head format (default: --fmt, but mx8 for mx4)")
    prompt = rp.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", help=f"text prompt, needs tokenizers (default: {DEFAULT_PROMPT!r})")
    prompt.add_argument("--token-ids", help="comma-separated prompt token ids")
    rp.add_argument("--max-tokens", type=_pos_int, default=8, help="number of tokens to generate (default: 8)")
    rp.add_argument(
        "--backend", choices=("sim", "verilator", "fpga"), default="sim",
        help="where to run (default: sim); verilator and fpga need commercial files",
    )
    rp.add_argument("--max-ctx", type=_pos_int, default=128, help="maximum sequence length in tokens (default: 128)")
    rp.add_argument("--cfg", choices=tuple(RUN_CFGS), help="timing config for --backend sim (default: rtl)")
    rp.add_argument("--layers", type=_pos_int, help="run only the first N layers")
    rp.add_argument("--verilator-bin", help="Verilator AXI model binary (default: $VELTA_VERILATOR_BIN)")
    rp.add_argument("--dram-mb", type=int, help="device DRAM in MB (default: what the model needs on sim, else 256)")
    rp.add_argument("--ctrl-path", help="FPGA register device (needed for fpga)")
    rp.add_argument("--dram-path", help="FPGA DRAM device (needed for fpga)")
    ap_acc.add_argument("tokens", help="JSON file with the token ids under 'ids', such as tests/accuracy_text.json")
    ap_acc.add_argument("--ref", metavar="MODEL", help="float32 reference model, such as the source of a gptq copy")
    ap_acc.add_argument("--check-sim", type=int, default=0, metavar="N", help="also run the first N tokens on TileSim")
    gp.add_argument("model", help="Hugging Face repo id in the local cache, or a local model directory")
    n_calib = f"{GPTQ_SEQS * GPTQ_SEQ_LEN:,} tokens ({GPTQ_SEQS} x {GPTQ_SEQ_LEN})"
    gp.add_argument("calib_text", help=f"UTF-8 text file with at least {n_calib} of calibration text")
    gp.add_argument("out_dir", help="new directory for the rounded model")
    ns = ap.parse_args(argv)
    if ns.version:
        print(f"velta {__version__} (ISA {ISA_VERSION})")
        return 0
    if ns.cmd is None:
        ap.print_help(sys.stderr)
        return 2
    if ns.cmd == "verify":
        return _verify_mlp()
    if ns.cmd == "run":
        if ns.cfg is not None and ns.backend != "sim":
            rp.error("--cfg applies only to --backend sim")
        if ns.backend == "fpga" and (ns.ctrl_path is None or ns.dram_path is None):
            rp.error("--backend fpga needs --ctrl-path and --dram-path")
        missing = [p for p in (ns.ctrl_path, ns.dram_path) if ns.backend == "fpga" and not os.path.exists(p)]
        if missing:
            rp.error(f"--backend fpga: no such device or file: {missing[0]}")
        vbin = ns.verilator_bin or os.environ.get("VELTA_VERILATOR_BIN")
        if ns.backend == "verilator" and not (vbin and os.path.isfile(vbin) and os.access(vbin, os.X_OK)):
            what = f"{vbin} is not an executable file" if vbin else "--backend verilator needs the Verilator binary"
            rp.error(f"{what}: pass --verilator-bin or set VELTA_VERILATOR_BIN")
    try:
        return {"run": _run_model, "accuracy": _accuracy, "gptq": _gptq}[ns.cmd](ns)
    except CliError as exc:
        print(f"velta: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
