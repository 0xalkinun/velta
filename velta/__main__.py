"""Velta CLI: `run`, `profile`, `sanitize`, and `verify` across sim / verilator-axi4 / fpga."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import NoReturn
import numpy as np

from velta import __version__
from velta.compile import CompiledTransformer
from velta.compiler import _encode_typed
from velta.hybrid import CompiledHybridModel
from velta.ir import GGUFStore, SafetensorsStore
from velta.native import NativeBackend
from velta.profiler import profile_compiled
from velta.runtime import FPGAMmioBackend, SimBackend, VeltaBackend, VerilatorAXIBackend
from velta.sanitizer import sanitize_program, sanitize_static
from velta.sim import EDGE_LPDDR5X_CFG, FPGA_DDR4_CFG, RTL_EXACT_CFG, TileConfig

_PROFILES: dict[str, TileConfig] = {
    "edge": EDGE_LPDDR5X_CFG,
    "fpga": FPGA_DDR4_CFG,
    "rtl-exact": RTL_EXACT_CFG,
}


def _raise_torch_extra(exc: ImportError) -> NoReturn:
    pkg = (exc.name or "").split(".")[0]
    if pkg in ("torch", "transformers"):
        raise SystemExit(
            f"Missing optional dependency {pkg!r}. Install with: pip install 'velta[torch]'"
        ) from exc
    raise exc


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


def _resolve_verilator_bin(args: argparse.Namespace) -> str | None:
    return args.verilator_bin or getattr(args, "axi_bin", None) or os.environ.get("VELTA_VERILATOR_BIN")


def build_parser() -> argparse.ArgumentParser:
    fmt_cls = argparse.ArgumentDefaultsHelpFormatter
    ap = argparse.ArgumentParser(
        prog="velta",
        description="Velta on-device AI accelerator CLI",
        formatter_class=fmt_cls,
    )
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Compile and run autoregressive decode on Velta", formatter_class=fmt_cls)
    r.add_argument("--model", required=True, help="Path to safetensors dir, .gguf file, or cached HF repo ID")
    r.add_argument("--prompt", default="The capital of France is", help="Input prompt text")
    r.add_argument("--tokens", type=int, default=8, help="Number of new tokens to generate")
    r.add_argument("--backend", choices=["sim", "verilator-axi4", "native-verilator", "fpga"], default="sim", help="Execution backend")
    r.add_argument("--profile", choices=["edge", "fpga", "rtl-exact"], default="edge", help="Hardware profile")
    r.add_argument("--fmt", choices=["mx4", "int4", "mx8", "int8", "bf16"], default="mx4", help="Linear weight quantization format")
    r.add_argument("--layers", type=int, default=None, help="Optional layer cap (e.g. 1 for fast Verilator runs)")
    r.add_argument(
        "--dram-mb",
        type=_positive_int,
        default=None,
        help="DRAM size in MiB (defaults: sim=256/1600, verilator-axi4=128, fpga=64)",
    )
    r.add_argument(
        "--verilator-bin",
        default=None,
        help="Path to Vvelta_axi_top binary (or set VELTA_VERILATOR_BIN)",
    )
    r.add_argument("--axi-bin", default=None, help=argparse.SUPPRESS)
    r.add_argument("--dram-mode", choices=["fixed", "ddr4", "lpddr5x"], default="fixed", help="DRAM timing model for native-verilator")
    r.add_argument("--ctrl-dev", default="/dev/uio0", help="FPGA AXI4-Lite UIO/XDMA device")
    r.add_argument("--dram-dev", default="/dev/mem", help="FPGA DRAM device")

    p = sub.add_parser("profile", help="Profile a target with timeline, utilization, and roofline metrics", formatter_class=fmt_cls)
    p.add_argument("--target", required=True, help="Built-in target (smollm|qwen3.5|whisper|dit|cnn) or pkg.mod:factory")
    p.add_argument("--profile", choices=["edge", "fpga", "rtl-exact"], default="edge", help="Hardware profile")
    p.add_argument("--fmt", choices=["bf16", "mx8", "mx4"], default="bf16", help="Linear weight quantization format")
    p.add_argument("--top", type=int, default=10, help="Number of top hotspot ops to display")
    p.add_argument("--chrome-trace", default=None, help="Write Chrome/Perfetto Trace Event JSON to path")
    p.add_argument("--json", dest="json_out", default=None, help="Write ProfileReport JSON to path")

    s = sub.add_parser("sanitize", help="Run static + dynamic hardware sanitizer on a target or .vbin binary", formatter_class=fmt_cls)
    s.add_argument("--target", required=True, help="Built-in target, pkg.mod:factory, or path to .vbin program")
    s.add_argument("--profile", choices=["edge", "fpga", "rtl-exact"], default="edge", help="Hardware profile")
    s.add_argument("--fmt", choices=["bf16", "mx8", "mx4"], default="bf16", help="Linear weight quantization format")
    s.add_argument("--static-only", action="store_true", help="Run static verification only (skip TileSim)")
    s.add_argument("--strict", action="store_true", help="Treat WARN findings as failures")

    v = sub.add_parser("verify", help="Verify a target against PyTorch FP32, [sim], sanitizer, and optional RTL", formatter_class=fmt_cls)
    v.add_argument("--target", required=True, help="Built-in target (smollm|qwen3.5|whisper|dit|cnn) or pkg.mod:factory")
    v.add_argument("--profile", choices=["edge", "fpga", "rtl-exact"], default="rtl-exact", help="Hardware profile")
    v.add_argument("--fmt", choices=["bf16", "mx8", "mx4"], default="bf16", help="Linear weight quantization format")
    v.add_argument(
        "--verilator-bin",
        default=None,
        help="Optional Vvelta_axi_top binary (or set VELTA_VERILATOR_BIN)",
    )
    v.add_argument("--dram-mode", choices=["fixed", "ddr4", "lpddr5x"], default="fixed", help="DRAM timing model")
    v.add_argument("--cos-tol", type=float, default=0.99, help="Minimum cosine similarity threshold")
    v.add_argument("--json", dest="json_out", default=None, help="Write VerifyReport JSON to path")
    return ap


def _cmd_run(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.dram_mb is not None and args.dram_mb <= 0:
        ap.error("--dram-mb must be positive")

    model_path = _resolve_model(args.model)
    store = GGUFStore.open(model_path) if model_path.suffix == ".gguf" else SafetensorsStore.open(model_path)
    cfg = _PROFILES[args.profile]
    is_hybrid = isinstance(store, SafetensorsStore) and "layer_types" in store.config.get("text_config", store.config)

    backend: VeltaBackend
    verilator_bin = _resolve_verilator_bin(args)
    if args.backend == "sim":
        dram_mb = args.dram_mb if args.dram_mb is not None else (1600 if is_hybrid else 256)
        backend = SimBackend(dram_mb=dram_mb, cfg=cfg)
    elif args.backend in ("verilator-axi4", "native-verilator"):
        dram_mb = args.dram_mb if args.dram_mb is not None else 128
        rtl_cfg = RTL_EXACT_CFG if args.profile == "rtl-exact" else FPGA_DDR4_CFG
        if args.profile == "edge":
            print(
                f"Note: --profile edge (4 MB SRAM) switched to FPGA_DDR4_CFG (1 MB RTL SRAM) for {args.backend}."
            )
        if args.backend == "verilator-axi4":
            backend = VerilatorAXIBackend(axi_bin=verilator_bin, dram_mb=dram_mb, cfg=rtl_cfg)
        else:
            backend = NativeBackend(
                kind="verilator",
                verilator_bin=verilator_bin,
                dram_mode=args.dram_mode,
                dram_mb=dram_mb,
                cfg=rtl_cfg,
            )
    else:
        dram_mb = args.dram_mb if args.dram_mb is not None else 64
        backend = FPGAMmioBackend(
            args.ctrl_dev, args.dram_dev, dram_size=dram_mb * 1024 * 1024, cfg=FPGA_DDR4_CFG
        )

    try:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            _raise_torch_extra(exc)
        tok_src = str(model_path if model_path.is_dir() else model_path.parent)
        tok = AutoTokenizer.from_pretrained(tok_src, local_files_only=True)
        prompt_ids = tok.encode(args.prompt, add_special_tokens=False)

        max_ctx = len(prompt_ids) + args.tokens + 8
        if is_hybrid:
            cm = CompiledHybridModel(
                store, backend=backend, linear_fmt=args.fmt, gate_fmt="mx8", head_fmt="mx8",
                max_ctx=max_ctx, n_layers=args.layers,
            )
        else:
            cm = CompiledTransformer(
                store, backend=backend, linear_fmt=args.fmt, head_fmt="mx8",
                max_ctx=max_ctx, n_layers=args.layers,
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
    finally:
        if hasattr(backend, "close"):
            backend.close()


def _cmd_profile(args: argparse.Namespace) -> None:
    try:
        from velta.torch_frontend import compile as velta_compile
        from velta.verify import resolve_target

        cfg = _PROFILES[args.profile]
        _, vel_mod, input_steps, _ = resolve_target(args.target)
        vm = velta_compile(vel_mod, input_steps[0], cfg=cfg, linear_fmt=args.fmt)
    except ImportError as exc:
        _raise_torch_extra(exc)
    rep = profile_compiled(vm, input_steps[0], cfg=cfg)
    print(rep.format_table(top=args.top))
    if args.chrome_trace:
        Path(args.chrome_trace).write_text(json.dumps(rep.to_chrome_trace(), indent=2) + "\n", encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(rep.to_json() + "\n", encoding="utf-8")


def _cmd_sanitize(args: argparse.Namespace) -> None:
    cfg = _PROFILES[args.profile]
    tpath = Path(args.target).expanduser()
    if tpath.is_file() or args.target.endswith(".vbin"):
        prog = tpath.read_bytes()
        dram_file = tpath.parent / "dram_init.bin"
        if args.static_only or not dram_file.is_file():
            rep = sanitize_static(prog, cfg, dram_bytes=dram_file.stat().st_size if dram_file.is_file() else None, strict=args.strict)
        else:
            rep = sanitize_program(prog, dram_file.read_bytes(), cfg, run_dynamic=True, strict=args.strict)
    else:
        try:
            from velta.torch_frontend import compile as velta_compile
            from velta.verify import output_slices_for_graph, resolve_target

            _, vel_mod, input_steps, _ = resolve_target(args.target)
            vm = velta_compile(vel_mod, input_steps[0], cfg=cfg, linear_fmt=args.fmt)
        except ImportError as exc:
            _raise_torch_extra(exc)
        cg = vm.compiled
        dram = bytearray(max(cg.dram_used, 64))
        for addr, blob in cg.dram_images:
            dram[addr : addr + len(blob)] = blob
        for nm, t in zip(vm._input_names, input_steps[0]):
            addr, shape, dt = cg.io_addrs[nm]
            raw = _encode_typed(t.detach().cpu().numpy().reshape(shape), dt)
            dram[addr : addr + len(raw)] = raw
        out_slices = output_slices_for_graph(cg)
        rep = sanitize_program(cg.program, dram, cfg, output_slices=out_slices, run_dynamic=not args.static_only, strict=args.strict)

    print(rep.format_report())
    if not rep.passed:
        raise SystemExit(1)


def _cmd_verify(args: argparse.Namespace) -> None:
    from velta.verify import verify_target

    cfg = _PROFILES[args.profile]
    try:
        rep = verify_target(
            args.target,
            fmt=args.fmt,
            cfg=cfg,
            verilator_bin=_resolve_verilator_bin(args),
            dram_mode=args.dram_mode,
            cos_tol=args.cos_tol,
        )
    except ImportError as exc:
        _raise_torch_extra(exc)
    print(rep.format_table())
    if args.json_out:
        Path(args.json_out).write_text(rep.to_json() + "\n", encoding="utf-8")
    if not rep.passed:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "run":
        _cmd_run(ap, args)
    elif args.cmd == "profile":
        _cmd_profile(args)
    elif args.cmd == "sanitize":
        _cmd_sanitize(args)
    elif args.cmd == "verify":
        _cmd_verify(args)


if __name__ == "__main__":
    main()
