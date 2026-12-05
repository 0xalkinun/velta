"""Analytical bandwidth/energy roofline for Velta + optional local RTX 3090 measurement.

Metric provenance tags (never mixed):
  [analytical]    First-principles Velta hardware & DRAM model
  [published-ref] Published DRAM BW / TDP specs for reference devices
  [rtx3090]       Measured directly on local NVIDIA RTX 3090 via CUDA events
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from velta.quant import BITS_PER_ELEM


@dataclass(frozen=True)
class ModelSpec:
    name: str
    total_params_m: float     # Total parameters (millions)
    non_embed_params_m: float # Linear projection params streamed per token (millions)
    hidden: int
    layers: int
    kv_bytes_per_tok: int     # KV-cache / recurrent state bytes per context token (BF16)
    is_hybrid_ssm: bool = False

    def decode_bytes_per_token(self, fmt: str = "mx4", ctx_len: int = 2048) -> float:
        """Bytes streamed from DRAM per generated token (weights + KV/state)."""
        # Linear layers in `fmt`; lm_head & embeddings held in MX8; norms negligible.
        linear_bytes = self.non_embed_params_m * 1e6 * (BITS_PER_ELEM[fmt] / 8.0)
        lm_head_params = (self.total_params_m - self.non_embed_params_m) * 1e6
        # Tied embeddings only stream lm_head (~half if untied; conservative full embed read).
        lm_head_bytes = lm_head_params * (BITS_PER_ELEM["mx8"] / 8.0)
        kv_bytes = self.kv_bytes_per_tok * (ctx_len if not self.is_hybrid_ssm else min(ctx_len, 2048))
        return linear_bytes + lm_head_bytes + kv_bytes

    def flops_per_token(self) -> float:
        """Exact 2 * active_params FLOPs per token (MAC = 2 FLOPs)."""
        return 2.0 * self.total_params_m * 1e6


@dataclass(frozen=True)
class DeviceSpec:
    name: str
    tag: str              # "[analytical]" or "[published-ref]"
    dram_bw_gbs: float    # Peak memory bandwidth (GB/s)
    bw_eff: float         # Effective sustained decode DRAM BW fraction
    peak_tops: float      # Peak compute (TOPS for target precision)
    power_w: float        # Typical inference power (Watts)
    sram_mb: float        # On-chip scratchpad / cache (MB)


MODELS = [
    # LiquidAI/LFM2-1.2B: 16 layers (10 short-conv + 6 GQA attn), d=2048, vocab=65536
    ModelSpec("LFM2-1.2B", total_params_m=1170.0, non_embed_params_m=1035.0, hidden=2048, layers=16, kv_bytes_per_tok=6 * 2 * 8 * 64 * 2, is_hybrid_ssm=True),
    # Qwen3-1.7B: 28 layers, d=2048, 8 KV heads * 128 head_dim, vocab=151936 (tied)
    ModelSpec("Qwen3-1.7B", total_params_m=1720.0, non_embed_params_m=1410.0, hidden=2048, layers=28, kv_bytes_per_tok=28 * 2 * 8 * 128 * 2),
    # Qwen3-4B: 36 layers, d=2560, 8 KV heads * 128 head_dim, vocab=151936 (tied)
    ModelSpec("Qwen3-4B", total_params_m=4020.0, non_embed_params_m=3630.0, hidden=2560, layers=36, kv_bytes_per_tok=36 * 2 * 8 * 128 * 2),
]

DEVICES = [
    DeviceSpec("Velta-FPGA (DDR4-3200)", "[analytical]", dram_bw_gbs=25.6, bw_eff=0.82, peak_tops=0.128, power_w=10.0, sram_mb=1.0),
    DeviceSpec("Velta-Edge (LPDDR5X)", "[analytical]", dram_bw_gbs=136.5, bw_eff=0.85, peak_tops=2.048, power_w=6.0, sram_mb=4.0),
    DeviceSpec("Velta-Pro (GDDR6)", "[analytical]", dram_bw_gbs=288.0, bw_eff=0.85, peak_tops=4.096, power_w=15.0, sram_mb=8.0),
    DeviceSpec("Jetson Orin Nano 8GB", "[published-ref]", dram_bw_gbs=68.0, bw_eff=0.68, peak_tops=20.0, power_w=15.0, sram_mb=2.0),
    DeviceSpec("Apple M4 (base)", "[published-ref]", dram_bw_gbs=120.0, bw_eff=0.72, peak_tops=18.0, power_w=22.0, sram_mb=16.0),
    DeviceSpec("RTX 3090 (24GB)", "[published-ref]", dram_bw_gbs=936.0, bw_eff=0.72, peak_tops=71.0, power_w=300.0, sram_mb=6.0),
]


def eval_decode(dev: DeviceSpec, model: ModelSpec, fmt: str = "mx4", ctx_len: int = 2048) -> dict[str, float]:
    """Compute roofline decode tok/s, latency, and energy per token."""
    bytes_tok = model.decode_bytes_per_token(fmt=fmt, ctx_len=ctx_len)
    flops_tok = model.flops_per_token()
    eff_bw_bs = dev.dram_bw_gbs * dev.bw_eff * 1e9
    eff_flops_s = dev.peak_tops * 0.75 * 1e12

    t_mem = bytes_tok / eff_bw_bs
    t_comp = flops_tok / eff_flops_s
    t_tok = max(t_mem, t_comp)
    tok_s = 1.0 / t_tok
    mj_tok = (dev.power_w / tok_s) * 1e3
    return {
        "bytes_mb": bytes_tok / 1e6,
        "tok_s": tok_s,
        "ms_tok": t_tok * 1e3,
        "mj_tok": mj_tok,
        "tok_s_w": tok_s / dev.power_w,
        "mem_bound": 1.0 if t_mem >= t_comp else 0.0,
    }


def eval_tile_sram_budget(k_tile: int = 256, n_tile: int = 128, m_prefill: int = 32) -> dict[str, float]:
    """Check double-buffered SRAM scratchpad budget for Velta v0.1 tile."""
    # 2x ping-pong weight tiles (MX8 worst-case = 8.25 bpw, MX4 = 4.25 bpw)
    w_mx4_kb = 2 * (n_tile * k_tile * BITS_PER_ELEM["mx4"] / 8.0) / 1024.0
    w_mx8_kb = 2 * (n_tile * k_tile * BITS_PER_ELEM["mx8"] / 8.0) / 1024.0
    # 2x ping-pong activation tiles in BF16 (prefill M=32) + FP32 accumulators
    act_kb = 2 * (m_prefill * k_tile * 2) / 1024.0
    acc_kb = (m_prefill * n_tile * 4) / 1024.0
    # Working state (hidden=2560 BF16 residual + norms + short-conv state)
    state_kb = 64.0
    total_kb = w_mx8_kb + act_kb + acc_kb + state_kb
    return {
        "w_mx4_kb": w_mx4_kb,
        "w_mx8_kb": w_mx8_kb,
        "act_kb": act_kb,
        "acc_kb": acc_kb,
        "state_kb": state_kb,
        "total_kb": total_kb,
    }


def measure_rtx3090() -> dict[str, float]:
    """Measure real sustained DRAM BW and BF16 skinny GEMV (M=1) on local RTX 3090."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for RTX 3090 measurement")
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)

    # 1. Pure DRAM copy bandwidth (256 MB read + 256 MB write = 512 MB/iter)
    n_elems = 64 * 1024 * 1024
    src = torch.empty(n_elems, dtype=torch.float32, device=dev).normal_()
    dst = torch.empty_like(src)
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 50
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    copy_bw_gbs = (2 * src.nbytes) / (ms * 1e-3) / 1e9

    # 2. Skinny GEMV (M=1, K=2048, N=6144 — representative Qwen3/LFM2 MLP proj, BF16)
    a = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    w = torch.randn((6144, 2048), dtype=torch.bfloat16, device=dev)
    for _ in range(50):
        _ = a @ w.T
    torch.cuda.synchronize()
    iters = 500
    start.record()
    for _ in range(iters):
        _ = a @ w.T
    end.record()
    torch.cuda.synchronize()
    gemv_ms = start.elapsed_time(end) / iters
    gemv_bw_gbs = (w.nbytes + a.nbytes) / (gemv_ms * 1e-3) / 1e9

    # 3. Synthetic full-model BF16 decode stream equivalent to LFM2-1.2B non-embed linear weights
    #    (1.035B params in BF16 = 2.07 GB/token)
    est_lfm2_bf16_tok_s = (gemv_bw_gbs * 1e9) / (1035e6 * 2.0)

    return {
        "gpu": gpu_name,
        "copy_bw_gbs": copy_bw_gbs,
        "gemv_bw_gbs": gemv_bw_gbs,
        "gemv_eff_pct": 100.0 * gemv_bw_gbs / 936.0,
        "lfm2_bf16_stream_tok_s": est_lfm2_bf16_tok_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Velta analytical roofline & RTX 3090 baseline")
    ap.add_argument("--fmt", default="mx4", choices=list(BITS_PER_ELEM.keys()))
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--measure-rtx3090", action="store_true")
    args = ap.parse_args()

    print(f"=== Velta Decode Roofline (fmt={args.fmt.upper()}, ctx={args.ctx}) ===")
    for m in MODELS:
        print(f"\nModel: {m.name} ({m.total_params_m:.0f}M params, {m.decode_bytes_per_token(args.fmt, args.ctx)/1e6:.1f} MB/tok)")
        print(f"{'Device':<26} {'Tag':<16} {'tok/s':>8} {'ms/tok':>8} {'mJ/tok':>9} {'tok/s/W':>9}")
        print("-" * 82)
        for d in DEVICES:
            r = eval_decode(d, m, fmt=args.fmt, ctx_len=args.ctx)
            print(f"{d.name:<26} {d.tag:<16} {r['tok_s']:>8.1f} {r['ms_tok']:>8.2f} {r['mj_tok']:>9.1f} {r['tok_s_w']:>9.2f}")

    sram = eval_tile_sram_budget()
    print("\n=== v0.1 Tile Double-Buffered SRAM Budget [analytical] ===")
    print(
        f"K_tile=256, N_tile=128, M_prefill=32 -> "
        f"W_mx4(2x)={sram['w_mx4_kb']:.1f} KB, W_mx8(2x)={sram['w_mx8_kb']:.1f} KB, "
        f"Act(2x)={sram['act_kb']:.1f} KB, Acc={sram['acc_kb']:.1f} KB, State={sram['state_kb']:.1f} KB "
        f"=> Peak working set = {sram['total_kb']:.1f} KB (fits cleanly in 1 MB FPGA BRAM/URAM and 2–8 MB ASIC SRAM)"
    )

    if args.measure_rtx3090:
        m3090 = measure_rtx3090()
        print("\n=== Local GPU Microbenchmark [rtx3090] ===")
        print(f"GPU:                     {m3090['gpu']}")
        print(f"Sustained copy BW:       {m3090['copy_bw_gbs']:.1f} GB/s")
        print(f"BF16 skinny GEMV BW:     {m3090['gemv_bw_gbs']:.1f} GB/s ({m3090['gemv_eff_pct']:.1f}% of 936 GB/s peak)")
        print(f"LFM2-1.2B BF16 stream:   {m3090['lfm2_bf16_stream_tok_s']:.1f} tok/s upper bound [rtx3090]")


if __name__ == "__main__":
    main()
