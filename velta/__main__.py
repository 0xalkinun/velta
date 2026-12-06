"""Minimal CLI for Velta: `python3 -m velta run ...` across sim / verilator-axi4 / fpga."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from velta.compile import CompiledTransformer
from velta.hybrid import CompiledHybridModel
from velta.ir import GGUFStore, SafetensorsStore
from velta.runtime import FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, RTL_EXACT_CFG


def _resolve_model(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if p.exists():
        return p
    slug = "models--" + path_str.replace("/", "--")
    snaps = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if snaps.exists():
        dirs = sorted(snaps.iterdir())
        if dirs:
            return dirs[0]
    raise FileNotFoundError(f"Model path or cached HF repo not found: {path_str}")


def _positive_int(val: str) -> int:
    n = int(val)
    if n <= 0:
        raise argparse.ArgumentTypeError("--dram-mb must be positive")
    return n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python3 -m velta", description="Velta on-device AI accelerator CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Compile and run autoregressive decode on Velta")
    r.add_argument("--model", required=True, help="Path to safetensors dir, .gguf file, or cached HF repo ID")
    r.add_argument("--prompt", default="The capital of France is")
    r.add_argument("--tokens", type=int, default=8, help="Number of new tokens to generate")
    r.add_argument("--backend", choices=["sim", "verilator-axi4", "fpga"], default="sim")
    r.add_argument("--profile", choices=["edge", "fpga", "rtl-exact"], default="edge")
    r.add_argument("--fmt", choices=["mx4", "int4", "mx8", "int8", "bf16"], default="mx4")
    r.add_argument("--layers", type=int, default=None, help="Optional layer cap (e.g. 1 for fast Verilator runs)")
    r.add_argument(
        "--dram-mb",
        type=_positive_int,
        default=None,
        help="DRAM size in MiB (defaults: sim=256/1600, verilator-axi4=128, fpga=64)",
    )
    r.add_argument("--axi-bin", default=None, help="Path to Vvelta_axi_top binary")
    r.add_argument("--ctrl-dev", default="/dev/uio0", help="FPGA AXI4-Lite UIO/XDMA device")
    r.add_argument("--dram-dev", default="/dev/mem", help="FPGA DRAM device")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dram_mb is not None and args.dram_mb <= 0:
        ap.error("--dram-mb must be positive")

    model_path = _resolve_model(args.model)
    store = GGUFStore.open(model_path) if model_path.suffix == ".gguf" else SafetensorsStore.open(model_path)
    cfg = {"edge": EDGE_LPDDR5X_CFG, "fpga": FPGA_DDR4_CFG, "rtl-exact": RTL_EXACT_CFG}[args.profile]
    is_hybrid = isinstance(store, SafetensorsStore) and "layer_types" in store.config.get("text_config", store.config)

    backend: VeltaBackend
    if args.backend == "sim":
        dram_mb = args.dram_mb if args.dram_mb is not None else (1600 if is_hybrid else 256)
        backend = SimBackend(dram_mb=dram_mb, cfg=cfg)
    elif args.backend == "verilator-axi4":
        dram_mb = args.dram_mb if args.dram_mb is not None else 128
        rtl_cfg = RTL_EXACT_CFG if args.profile == "rtl-exact" else FPGA_DDR4_CFG
        backend = VerilatorAXIBackend(axi_bin=args.axi_bin, dram_mb=dram_mb, cfg=rtl_cfg)
    else:
        dram_mb = args.dram_mb if args.dram_mb is not None else 64
        backend = FPGAMmioBackend(
            args.ctrl_dev, args.dram_dev, dram_size=dram_mb * 1024 * 1024, cfg=FPGA_DDR4_CFG
        )

    from transformers import AutoTokenizer
    tok_src = str(model_path if model_path.is_dir() else model_path.parent)
    tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
    prompt_ids = tok.encode(args.prompt, add_special_tokens=False)

    max_ctx = len(prompt_ids) + args.tokens + 8
    if is_hybrid:
        cm = CompiledHybridModel(
            store,
            backend=backend,
            linear_fmt=args.fmt,
            gate_fmt="mx8",
            head_fmt="mx8",
            max_ctx=max_ctx,
            n_layers=args.layers,
        )
    else:
        cm = CompiledTransformer(
            store,
            backend=backend,
            linear_fmt=args.fmt,
            head_fmt="mx8",
            max_ctx=max_ctx,
            n_layers=args.layers,
        )

    generated = list(prompt_ids)
    for pos, tid in enumerate(prompt_ids):
        if is_hybrid:
            logits, res = cm.run_token_exec(tid, pos, compute_logits=(pos == len(prompt_ids) - 1))
        else:
            logits, res = cm.run_token_exec(tid, pos)
    for step in range(args.tokens):
        nxt = int(np.argmax(logits))
        generated.append(nxt)
        if step + 1 < args.tokens:
            logits, res = cm.run_token_exec(nxt, len(generated) - 1)

    print(f"Model:   {args.model} (layers={cm.n_layers}, fmt={args.fmt.upper()}, dram={cm.dram_used_bytes/1e6:.1f} MB)")
    print(f"Output:  {tok.decode(generated)!r}")
    if res.tag == "[sim]":
        print(
            f"Metrics: {res.tag} cycles={res.cycles} insts={res.insts} "
            f"DRAM_BW={res.eff_dram_bw_gbs:.1f}/{cfg.dram_bw_gbs:.1f} GB/s ({res.dram_bw_util_pct:.1f}%) "
            f"overlap={res.overlap_cycles} bank_conflicts={res.bank_conflicts} mJ/tok={res.energy_mj:.2f}"
        )
    else:
        print(
            f"Metrics: {res.tag} cycles={res.cycles} insts={res.insts} dma_cyc={res.dma_cycles} "
            f"overlap={res.overlap_cycles} axi_bursts={res.axi_bursts} avg_beats={res.axi_avg_beats:.1f} "
            f"bank_conflicts={res.bank_conflicts}"
        )


if __name__ == "__main__":
    main()
