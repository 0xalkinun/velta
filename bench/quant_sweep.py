"""Real-weight G=32 block-quantization quality sweep (zero retraining).

Runs exact bit-verified equivalents of `velta.quant` formats on real HuggingFace
models using the local GPU [rtx3090] to lock Velta's MX4/MX8/BF16 precision map.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from velta.quant import BITS_PER_ELEM, E8M0_BIAS, FP4_E2M1_LUT, GROUP_SIZE, dequantize, quantize

# Diverse fixed evaluation corpus (systems, code, math, science) — deterministic, offline.
EVAL_TEXT = """
Modern on-device AI accelerators are fundamentally constrained by off-chip memory bandwidth
rather than peak arithmetic throughput during autoregressive decoding. When generating one
token at a time, each linear projection streams its entire weight matrix from DRAM for a
single vector-matrix multiply, yielding an arithmetic intensity of roughly two FLOPs per
parameter. Block-scaled microscaling formats such as MX4 (4-bit E2M1 with a shared 8-bit
power-of-two exponent per 32 elements) cut DRAM traffic by nearly 4x relative to BF16 while
keeping hardware dequantization as a tiny exponent shift inside the DMA path.

def double_buffered_gemv(weights_dram, x_sram, tile_k=256, tile_n=128):
    acc = [0.0] * len(weights_dram)
    for n0 in range(0, len(weights_dram), tile_n):
        for k0 in range(0, len(x_sram), tile_k):
            # Overlap DMA_LOAD of next weight tile with MATMUL_MX4 on current tile.
            pass
    return acc

Consider a linear recurrence h_t = A * h_{t-1} + B * x_t paired with a short causal
depthwise convolution of kernel width 3. Unlike standard self-attention, whose KV-cache
grows linearly with sequence length L, hybrid state-space architectures keep recurrent state
fixed in on-chip SRAM, leaving nearly all off-chip bandwidth available for model weights.

In computer vision and robotics control, Vision-Language-Action (VLA) policies combine a
dense ViT or convolutional visual encoder (compute-bound tiled GEMM with M >= 16) with an
autoregressive or diffusion action head (memory-bound GEMV or small-batch DiT). Supporting
both regimes on a single composable MAC array avoids idle silicon across pipeline stages.

Proof sketch: let X be a real matrix of shape (N, K) partitioned into blocks of G = 32
elements along K. For each block b with maximum magnitude a_b = max(|x_i|), choosing the
smallest power-of-two scale s_b = 2^e >= a_b / 6 guarantees |x_i / s_b| <= 6 with zero
outlier clipping on the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Accumulating dot products in
FP32 preserves dynamic range across long reduction dimensions K >= 4096.
""".strip()


def fake_quant_torch(w: torch.Tensor, fmt: str, group_size: int = GROUP_SIZE) -> torch.Tensor:
    """Bit-exact PyTorch equivalent of velta.quant.dequantize(quantize(w, fmt))."""
    if fmt == "bf16":
        return w.to(torch.bfloat16).to(torch.float32)
    if w.ndim == 2 and w.shape[0] > 4096:
        out = torch.empty(w.shape, device=w.device, dtype=torch.float32)
        for i in range(0, w.shape[0], 4096):
            out[i : i + 4096] = fake_quant_torch(w[i : i + 4096], fmt, group_size)
        return out

    orig_shape = w.shape
    if orig_shape[-1] % group_size != 0:
        return w.to(torch.bfloat16).to(torch.float32)

    x = w.detach().to(torch.float32).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    amax = x.abs().amax(dim=-1)
    nz = amax > 0.0

    if fmt == "mx4":
        mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w.device, dtype=torch.float32)
        lut = torch.tensor(FP4_E2M1_LUT, device=w.device, dtype=torch.float32)

        def _dq_for_exp(e: torch.Tensor) -> torch.Tensor:
            sc = torch.where(e > 0, torch.ldexp(torch.ones_like(amax), e - E8M0_BIAS), torch.ones_like(amax))
            scaled = x / sc.unsqueeze(-1)
            mag_idx = torch.searchsorted(mids, scaled.abs(), right=True)
            sign = (scaled < 0.0).to(torch.long) << 3
            codes = torch.where(mag_idx == 0, torch.zeros_like(mag_idx), sign | mag_idx)
            return lut[codes] * torch.where(e > 0, sc, torch.zeros_like(sc)).unsqueeze(-1)

        exp_hi = torch.zeros_like(amax, dtype=torch.int32)
        exp_hi[nz] = torch.clamp(torch.ceil(torch.log2(amax[nz].to(torch.float64) / 6.0)).to(torch.int32) + E8M0_BIAS, 1, 254)
        dq_hi = _dq_for_exp(exp_hi)
        err_hi = ((x - dq_hi) ** 2).sum(dim=-1)

        exp_lo = torch.where(exp_hi > 1, exp_hi - 1, exp_hi)
        dq_lo = _dq_for_exp(exp_lo)
        err_lo = ((x - dq_lo) ** 2).sum(dim=-1)

        use_lo = (exp_hi > 1) & (err_lo < err_hi)
        out = torch.where(use_lo.unsqueeze(-1), dq_lo, dq_hi)
        out = torch.where(nz.unsqueeze(-1), out, torch.zeros_like(out))
        return out.reshape(orig_shape)

    if fmt == "int4":
        fp16_max = float(torch.finfo(torch.float16).max)
        scale_f16 = torch.clamp(torch.where(nz, amax / 7.0, torch.zeros_like(amax)), max=fp16_max).to(torch.float16)
        scale = torch.where(scale_f16 > 0, scale_f16.to(torch.float32), torch.ones_like(amax))
        q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -7, 7)
        return (q * scale_f16.to(torch.float32).unsqueeze(-1)).reshape(orig_shape)

    if fmt == "mx8":
        exp = torch.zeros_like(amax, dtype=torch.int32)
        exp[nz] = torch.clamp(torch.ceil(torch.log2(amax[nz].to(torch.float64) / 127.0)).to(torch.int32) + E8M0_BIAS, 1, 254)
        scale = torch.where(nz, torch.ldexp(torch.ones_like(amax), exp - E8M0_BIAS), torch.ones_like(amax))
        q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -127, 127)
        out = q * torch.where(nz, scale, torch.zeros_like(scale)).unsqueeze(-1)
        return out.reshape(orig_shape)

    if fmt == "int8":
        fp16_max = float(torch.finfo(torch.float16).max)
        scale_f16 = torch.clamp(torch.where(nz, amax / 127.0, torch.zeros_like(amax)), max=fp16_max).to(torch.float16)
        scale = torch.where(scale_f16 > 0, scale_f16.to(torch.float32), torch.ones_like(amax))
        q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -127, 127)
        return (q * scale_f16.to(torch.float32).unsqueeze(-1)).reshape(orig_shape)

    raise ValueError(f"Unsupported format: {fmt!r}")


def verify_torch_matches_golden() -> None:
    """Assert GPU fake-quant matches velta.quant.quantize/dequantize bit-exact."""
    rng = np.random.default_rng(7)
    w_np = (rng.standard_normal((16, 128)) * 0.08).astype(np.float32)
    w_np[0, :32] = 0.0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w_t = torch.from_numpy(w_np).to(dev)
    for fmt in ("mx4", "int4", "mx8", "int8", "bf16"):
        ref = dequantize(quantize(w_np, fmt))
        got = fake_quant_torch(w_t, fmt).cpu().numpy()
        assert np.array_equal(ref, got), f"Torch vs golden mismatch for {fmt}: max={np.max(np.abs(ref - got))}"


@torch.no_grad()
def eval_model(model_id: str, local_only: bool = False, trust_remote_code: bool = False) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        prov_tag = "[rtx3090]" if "3090" in gpu_name else f"[cuda:{gpu_name}]"
    else:
        prov_tag = "[cpu]"
    print(f"\n=== Real-Weight Quant Sweep: {model_id} {prov_tag} ===")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only, trust_remote_code=trust_remote_code)
    load_kw = {"device_map": device, "local_files_only": local_only, "trust_remote_code": trust_remote_code}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **load_kw)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **load_kw)
    model.eval()

    ids = tok(EVAL_TEXT, return_tensors="pt").input_ids.to(device)
    n_tok = int(ids.shape[1])

    # Snapshot original linear weights on CPU to restore cleanly between policies.
    linear_mods: list[tuple[str, torch.nn.Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    orig_weights = {name: mod.weight.detach().cpu().clone() for name, mod in linear_mods}
    tied_head = model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    if tied_head:
        # Untie in-place for independent lm_head quantization experiments.
        model.get_output_embeddings().weight = torch.nn.Parameter(model.get_output_embeddings().weight.detach().clone())

    def run_logits() -> tuple[float, torch.Tensor]:
        logits = model(ids, use_cache=False).logits[:, :-1, :].squeeze(0).detach()
        targets = ids[:, 1:].squeeze(0)
        loss_sum = 0.0
        for i in range(0, logits.shape[0], 256):
            chunk = logits[i : i + 256].float()
            loss_sum += F.cross_entropy(chunk, targets[i : i + 256], reduction="sum").item()
        return math.exp(loss_sum / logits.shape[0]), logits.cpu()

    base_ppl, base_logits = run_logits()
    base_top1 = base_logits.argmax(dim=-1)

    # Policies: (label, linear_fmt, head_fmt)
    policies = [
        ("bf16 (baseline)", "bf16", "bf16"),
        ("mx8 + head:mx8", "mx8", "mx8"),
        ("int8 + head:int8", "int8", "int8"),
        ("int4 + head:mx8", "int4", "mx8"),
        ("mx4 + head:mx8", "mx4", "mx8"),
        ("mx4 + head:mx4", "mx4", "mx4"),
    ]

    print(f"Tokens evaluated: {n_tok} | Linear layers: {len(linear_mods)} | Tied embeddings: {tied_head}")
    print(f"{'Policy':<18} {'Eff bpw':>8} {'PPL':>8} {'dPPL%':>8} {'LogitCos':>10} {'Top-1%':>8}")
    print("-" * 66)

    for label, lin_fmt, head_fmt in policies:
        total_bits = 0.0
        total_params = 0
        for name, mod in linear_mods:
            is_sensitive = name.endswith("lm_head") or min(mod.weight.shape) <= 64
            fmt = head_fmt if is_sensitive else lin_fmt
            w_orig = orig_weights[name].to(device)
            if w_orig.shape[-1] % GROUP_SIZE == 0:
                w_q = fake_quant_torch(w_orig, fmt).to(torch.bfloat16)
                bpw = BITS_PER_ELEM[fmt]
            else:
                w_q = w_orig.to(torch.bfloat16)
                bpw = 16.0
            mod.weight.data.copy_(w_q)
            total_bits += w_orig.numel() * bpw
            total_params += w_orig.numel()

        ppl, logits = run_logits()
        dppl = 100.0 * (ppl - base_ppl) / base_ppl
        cos_sum = 0.0
        for i in range(0, logits.shape[0], 256):
            cos_sum += F.cosine_similarity(
                logits[i : i + 256].float(), base_logits[i : i + 256].float(), dim=-1
            ).sum().item()
        cos = cos_sum / logits.shape[0]
        top1 = 100.0 * (logits.argmax(dim=-1) == base_top1).float().mean().item()
        eff_bpw = total_bits / total_params
        print(f"{label:<18} {eff_bpw:>8.2f} {ppl:>8.3f} {dppl:>+7.2f}% {cos:>10.5f} {top1:>7.2f}%")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-weight G=32 quantization sweep for Velta")
    ap.add_argument("--models", nargs="+", default=["HuggingFaceTB/SmolLM-135M", "Qwen/Qwen3.5-2B"])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    verify_torch_matches_golden()
    for m in args.models:
        eval_model(m, local_only=args.local_only, trust_remote_code=args.trust_remote_code)


if __name__ == "__main__":
    main()
