"""PyTorch FX frontend (`velta.compile` / `velta.torch_backend`) and real-architecture tests."""

from __future__ import annotations

import importlib.util
import numpy as np

import velta
from velta.compiler import compile_graph
from velta.ir import IRGraph
from velta.runtime import SimBackend
from velta.sim import EDGE_LPDDR5X_CFG
from velta.verify import resolve_target
from velta.weights import resolve_model_path


def _has_torch(test_name: str) -> bool:
    if importlib.util.find_spec("torch") is None:
        print(f"SKIP: {test_name} (optional PyTorch not installed)")
        return False
    return True


def _cos(a, b) -> float:
    import torch.nn.functional as F

    return float(F.cosine_similarity(a.detach().float().reshape(1, -1), b.detach().float().reshape(1, -1)).item())


def test_torch_frontend_compile_and_backend() -> None:
    """Zero-rewrite PyTorch frontend: isolation, SmolLM-135M, Whisper, DiT, CNN, stateful."""
    import subprocess
    import sys

    # 1. Pure-NumPy isolation check: `import velta` must NEVER import torch
    chk = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, velta; assert 'torch' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert chk.returncode == 0, f"torch leaked on `import velta`: {chk.stderr}"
    if not _has_torch("test_torch_frontend_compile_and_backend"):
        return

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    has_tf = importlib.util.find_spec("transformers") is not None
    if has_tf:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()

    # 2. Real cached HuggingFaceTB/SmolLM-135M MLP (velta.compile + torch.compile) & Full Layer 0
    if has_tf and resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is not None:
        _, l0, _, _ = resolve_target("smollm")
        mlp = l0.l0.mlp
        torch.manual_seed(0)
        x_smol = torch.randn(1, 4, mlp.gate_proj.in_features)
        with torch.no_grad():
            y_mlp_ref = mlp(x_smol)

        vm_mlp = velta.compile(mlp, (x_smol,), linear_fmt="bf16")
        y_mlp_v = vm_mlp(x_smol)
        assert "fused_swiglu" in [n.op for n in vm_mlp.compiled.fused_graph.nodes]
        assert vm_mlp.bank_proof.verified and vm_mlp.last_result is not None and vm_mlp.last_result.bank_conflicts == 0
        assert _cos(y_mlp_v, y_mlp_ref) > 0.999, f"SmolLM MLP velta.compile cos={_cos(y_mlp_v, y_mlp_ref):.6f}"

        be = velta.torch_backend(linear_fmt="bf16")
        c_mlp = torch.compile(mlp, backend=be)
        with torch.no_grad():
            y_mlp_tc = c_mlp(x_smol)
        vmod_tc = be.compiled_modules[0]
        assert "fused_swiglu" in [n.op for n in vmod_tc.compiled.fused_graph.nodes]
        assert vmod_tc.bank_proof.verified and vmod_tc.last_result is not None and vmod_tc.last_result.bank_conflicts == 0
        assert _cos(y_mlp_tc, y_mlp_ref) > 0.999, f"SmolLM MLP torch.compile cos={_cos(y_mlp_tc, y_mlp_ref):.6f}"

        with torch.no_grad():
            y_l0_ref = l0(x_smol)
        vm_l0 = velta.compile(l0, (x_smol,), linear_fmt="bf16")
        y_l0_v = vm_l0(x_smol)
        l0_ops = [n.op for n in vm_l0.compiled.fused_graph.nodes]
        assert l0_ops.count("rmsnorm") == 2 and l0_ops.count("fused_swiglu") == 1
        assert vm_l0.bank_proof.verified and vm_l0.last_result is not None and vm_l0.last_result.bank_conflicts == 0
        assert _cos(y_l0_v, y_l0_ref) > 0.999, f"SmolLM Layer 0 cos={_cos(y_l0_v, y_l0_ref):.6f}"

    # 3. Real cached openai/whisper-small EncoderLayer (LayerNorm + biased Linear + SDPA + GELU)
    if has_tf and resolve_model_path("openai/whisper-small", missing_ok=True) is not None:
        _, wenc, [(xw,)], _ = resolve_target("whisper")
        with torch.no_grad():
            yw_ref = wenc(xw)
        vm_w = velta.compile(wenc, (xw,), linear_fmt="bf16")
        yw_v = vm_w(xw)
        assert vm_w.bank_proof.verified and vm_w.last_result is not None and vm_w.last_result.bank_conflicts == 0
        assert _cos(yw_v, yw_ref) > 0.999, f"Whisper EncoderLayer cos={_cos(yw_v, yw_ref):.6f}"

    # 4. DiT AdaLN-Zero block + TinyCNN (Conv2d padding + bias + ReLU + MaxPool2d + AvgPool2d + Bilinear)
    torch.manual_seed(0)
    class _DiTAdaLN(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d, elementwise_affine=False)
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 3 * d))
            self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            shift, scale, gate = self.ada(c).chunk(3, dim=-1)
            h = self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            return x + gate.unsqueeze(1) * self.mlp(h)

    dit = _DiTAdaLN(128).eval()
    xd, cd = torch.randn(1, 8, 128), torch.randn(1, 128)
    with torch.no_grad():
        yd_ref = dit(xd, cd)
    vm_dit = velta.compile(dit, (xd, cd), linear_fmt="bf16")
    yd_v = vm_dit(xd, cd)
    assert vm_dit.bank_proof.verified and vm_dit.last_result is not None and vm_dit.last_result.bank_conflicts == 0
    assert _cos(yd_v, yd_ref) > 0.999, f"DiT AdaLN-Zero cos={_cos(yd_v, yd_ref):.6f}"

    class _TinyCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AvgPool2d(2),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(self.net(x), scale_factor=2, mode="bilinear", align_corners=True)

    cnn = _TinyCNN().eval()
    xc = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        yc_ref = cnn(xc)
    vm_cnn = velta.compile(cnn, (xc,), linear_fmt="bf16")
    yc_v = vm_cnn(xc)
    assert tuple(yc_v.shape) == tuple(yc_ref.shape)
    assert vm_cnn.bank_proof.verified and vm_cnn.last_result is not None and vm_cnn.last_result.bank_conflicts == 0
    assert _cos(yc_v, yc_ref) > 0.999, f"TinyCNN cos={_cos(yc_v, yc_ref):.6f}"

    # 5. Stateful multi-step recurrent nn.Module (4 consecutive steps, zero host copy DRAM persistence)
    class _RecurrentCell(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.in_proj = nn.Linear(d, d)
            self.out_proj = nn.Linear(d, d)
            self.register_buffer("state", torch.zeros(1, d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.sigmoid(self.in_proj(x)) + 0.75 * self.state
            self.state.copy_(h)
            return self.out_proj(h)

    rc_ref = _RecurrentCell(64).eval()
    rc_vel = _RecurrentCell(64).eval()
    rc_vel.load_state_dict(rc_ref.state_dict())
    xs = [torch.randn(1, 64) for _ in range(4)]
    vm_rc = velta.compile(rc_vel, (xs[0],), linear_fmt="bf16")
    assert vm_rc.bank_proof.verified
    for step, xi in enumerate(xs):
        with torch.no_grad():
            yr = rc_ref(xi)
        yv = vm_rc(xi)
        assert vm_rc.last_result is not None and vm_rc.last_result.bank_conflicts == 0
        assert _cos(yv, yr) > 0.999, f"Stateful step {step} cos={_cos(yv, yr):.6f}"
    vm_rc.sync_states_to_module()
    assert _cos(rc_vel.state, rc_ref.state) > 0.999

    # 6. Unsupported ATen op raises clear NotImplementedError (never silently miscompiles)
    class _Unsupported(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x)

    try:
        velta.compile(_Unsupported().eval(), (torch.randn(1, 16),))
        raise AssertionError("Expected NotImplementedError for unsupported aten.sin")
    except NotImplementedError:
        pass

    # 7. Adversarial regressions (equal-numel broadcast, returned+mutated state, 3D SDPA mask + hd_v,
    #    cross-domain cast rejection, RMSNorm eps/alpha, dual-use weight, input/0D shapes, .item(), 1D t/matmul)
    # 7a. Equal-numel non-identical broadcast shapes
    g_eq = IRGraph("eq_numel_bcast_guard")
    for s_a, s_b in (((1, 4), (4, 1)), ((2, 1, 3), (1, 2, 3)), ((4, 1), (4,))):
        ta, tb = g_eq.input(f"a_{s_a}", s_a), g_eq.input(f"b_{s_b}", s_b)
        try:
            g_eq.add(ta, tb)
            raise AssertionError(f"Expected ValueError for equal-numel broadcast {s_a} + {s_b}")
        except ValueError:
            pass

    class _EqBcast(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, e: torch.Tensor, f: torch.Tensor):
            return a + b, c * d, e + f

    eq_ins = (torch.randn(1, 4), torch.randn(4, 1), torch.randn(2, 1, 3), torch.randn(1, 2, 3), torch.randn(4, 1), torch.randn(4))
    eq_m = _EqBcast().eval()
    with torch.no_grad():
        eq_refs = eq_m(*eq_ins)
    vm_eq = velta.compile(eq_m, eq_ins, linear_fmt="bf16")
    eq_outs = vm_eq(*eq_ins)
    assert vm_eq.bank_proof.verified and vm_eq.last_result is not None and vm_eq.last_result.bank_conflicts == 0
    for o, r in zip(eq_outs, eq_refs):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) > 0.9999

    # 7b. State both returned AND mutated (pure IR + PyTorch clone() + copy_())
    g_srm = IRGraph("state_ret_mut")
    x_srm = g_srm.input("x", (1, 8), "bf16")
    s0_np = np.arange(1, 9, dtype=np.float32).reshape(1, 8)
    s_srm = g_srm.state("s", (1, 8), dtype="bf16", init=s0_np)
    g_srm.update_state(s_srm, g_srm.add(s_srm, x_srm))
    g_srm.mark_output(s_srm)
    cg_srm = compile_graph(g_srm, cfg=EDGE_LPDDR5X_CFG, linear_fmt="bf16")
    be_srm = SimBackend(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    cg_srm.load_into(be_srm)
    cur_s = s0_np.copy()
    for step in range(3):
        xk_np = np.full((1, 8), float(step + 1), dtype=np.float32)
        od_srm, r_srm = cg_srm.execute(be_srm, {"x": xk_np})
        assert r_srm.bank_conflicts == 0 and np.allclose(od_srm[s_srm], cur_s, atol=1e-2)
        cur_s = cur_s + xk_np

    class _CloneMut(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("state", torch.arange(1, 9, dtype=torch.float32).reshape(1, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            old = self.state.clone()
            self.state.copy_(self.state + x)
            return old

    cm_ref, cm_vel = _CloneMut().eval(), _CloneMut().eval()
    vm_cm = velta.compile(cm_vel, (torch.ones(1, 8),), linear_fmt="bf16")
    for step in range(3):
        xk = torch.full((1, 8), float(step + 1))
        with torch.no_grad():
            yr = cm_ref(xk)
        yv = vm_cm(xk)
        assert vm_cm.last_result is not None and vm_cm.last_result.bank_conflicts == 0
        assert torch.allclose(yv, yr, atol=1e-2)
    vm_cm.sync_states_to_module()
    assert torch.allclose(cm_vel.state, cm_ref.state, atol=1e-2)

    # 7c. 3D attn_mask with B=2, H=4 and distinct V head_dim (hd_v != hd_q)
    class _SDPA3D(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    q3, k3, v3, m3 = torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 16), torch.randn(2, 4, 6, 24), torch.randn(4, 6, 6) * 0.5
    sdpa3 = _SDPA3D().eval()
    with torch.no_grad():
        y3_ref = sdpa3(q3, k3, v3, m3)
    vm3 = velta.compile(sdpa3, (q3, k3, v3, m3), linear_fmt="bf16")
    y3_v = vm3(q3, k3, v3, m3)
    assert tuple(y3_v.shape) == (2, 4, 6, 24) and vm3.bank_proof.verified and vm3.last_result is not None and vm3.last_result.bank_conflicts == 0
    assert _cos(y3_v, y3_ref) > 0.9999

    # 7d. Cross-domain dtype casts (bool->float, float->int, int->bool) rejected
    class _B2F(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.float()

    class _F2I(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.int32)

    class _I2B(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.bool)

    for bad_m, bad_in in (
        (_B2F().eval(), (torch.tensor([True, False, True, False]),)),
        (_F2I().eval(), (torch.randn(1, 8),)),
        (_I2B().eval(), (torch.tensor([0, 2, 0, 5], dtype=torch.int32),)),
    ):
        try:
            velta.compile(bad_m, bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for cross-domain cast in {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7e. RMSNorm eps=1.0 rejected (no silent clamp) & alpha=10.0 honored (1e-5 * 10 = 1e-4)
    class _RMSBadEps(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1.0))

    try:
        velta.compile(_RMSBadEps().eval(), (torch.randn(1, 4, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for RMSNorm eps=1.0")
    except NotImplementedError:
        pass

    class _RMSAlpha10(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w * (x * torch.rsqrt(torch.add(x.pow(2).mean(-1, keepdim=True), 1e-5, alpha=10.0)))

    x_tiny = torch.randn(1, 4, 32) * 1e-2
    ma10 = _RMSAlpha10().eval()
    with torch.no_grad():
        ya_ref = ma10(x_tiny)
    vm_a10 = velta.compile(ma10, (x_tiny,), linear_fmt="bf16")
    ya_v = vm_a10(x_tiny)
    assert "rmsnorm" in [n.op for n in vm_a10.compiled.fused_graph.nodes]
    assert vm_a10.bank_proof.verified and vm_a10.last_result is not None and vm_a10.last_result.bank_conflicts == 0
    assert torch.allclose(ya_v, ya_ref, rtol=2e-2, atol=2e-2)

    # 7f. Dual-use weight (F.linear + w.mean(-1)) in both bf16 and mx8
    class _DualWeight(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(64, 64) * 0.2 + 0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.w) + self.w.mean(dim=-1)

    dw_m = _DualWeight().eval()
    xdw = torch.randn(1, 4, 64)
    with torch.no_grad():
        ydw_ref = dw_m(xdw)
    for dw_fmt in ("bf16", "mx8"):
        vm_dw = velta.compile(dw_m, (xdw,), linear_fmt=dw_fmt)
        ydw_v = vm_dw(xdw)
        assert vm_dw.bank_proof.verified and vm_dw.last_result is not None and vm_dw.last_result.bank_conflicts == 0
        assert _cos(ydw_v, ydw_ref) > 0.999 and torch.allclose(ydw_v, ydw_ref, rtol=5e-2, atol=5e-2)

    # 7g. Exact input shape validation (reject equal-numel mismatch) & 0D () output shape
    class _Sum0D(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum()

    x7 = torch.randn(1, 4, 8)
    s0d = _Sum0D().eval()
    with torch.no_grad():
        y7_ref = s0d(x7)
    vm7 = velta.compile(s0d, (x7,), linear_fmt="bf16")
    y7_v = vm7(x7)
    assert y7_v.shape == torch.Size([]) and abs(float(y7_v.item()) - float(y7_ref.item())) < 0.2
    try:
        vm7(torch.randn(1, 8, 4))
        raise AssertionError("Expected ValueError for equal-numel wrong-shape input")
    except ValueError:
        pass

    # 7h. Const-folded scalar .item()
    class _ItemAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("k", torch.tensor(3.25))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.k.item()

    ia_m = _ItemAdd().eval()
    x8 = torch.randn(1, 8)
    with torch.no_grad():
        y8_ref = ia_m(x8)
    vm8 = velta.compile(ia_m, (x8,), linear_fmt="bf16")
    y8_v = vm8(x8)
    assert vm8.bank_proof.verified and vm8.last_result is not None and vm8.last_result.bank_conflicts == 0
    assert torch.allclose(y8_v, y8_ref, atol=5e-2)

    # 7i. 1D t() and 1D matmul (1D@1D, 1D@2D, 2D@1D, 3D@1D, 1D@3D)
    class _Matmul1D(nn.Module):
        def forward(self, v1: torch.Tensor, v2: torch.Tensor, m2: torch.Tensor, m3: torch.Tensor):
            a = v1.t()
            return torch.matmul(a, v2), torch.matmul(a, m2), torch.matmul(m2, v2), torch.matmul(m3, v2), torch.matmul(a, m3)

    m1d = _Matmul1D().eval()
    ins9 = (torch.randn(16), torch.randn(16), torch.randn(16, 16), torch.randn(2, 16, 16))
    with torch.no_grad():
        refs9 = m1d(*ins9)
    vm9 = velta.compile(m1d, ins9, linear_fmt="bf16")
    outs9 = vm9(*ins9)
    assert vm9.bank_proof.verified and vm9.last_result is not None and vm9.last_result.bank_conflicts == 0
    for o, r in zip(outs9, refs9):
        assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=3e-2, atol=5e-2)

    # 7j. Scalar broadcast leading singleton rank promotion
    class _ScalarRankPromo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c", torch.tensor([[[2.0]]]))

        def forward(self, x: torch.Tensor, s: torch.Tensor):
            return (x + s).transpose(0, 1), (x * self.c).transpose(0, 1), (x / self.c).transpose(0, 1)

    srp_m = _ScalarRankPromo().eval()
    xs_42, ss_111 = torch.randn(4, 2), torch.randn(1, 1, 1)
    with torch.no_grad():
        srp_refs = srp_m(xs_42, ss_111)
    vm_srp = velta.compile(srp_m, (xs_42, ss_111), linear_fmt="bf16")
    srp_outs = vm_srp(xs_42, ss_111)
    assert vm_srp.bank_proof.verified and vm_srp.last_result is not None and vm_srp.last_result.bank_conflicts == 0
    for o, r in zip(srp_outs, srp_refs):
        assert tuple(o.shape) == (4, 1, 2) and tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=2e-2, atol=2e-2)

    # 7k. Reject non-floating (u32) operands in floating-point compute ops
    class _FloatPlusBool(nn.Module):
        def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return x + m

    class _IntPlusInt(nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return a + b

    class _BoolSum(nn.Module):
        def forward(self, m: torch.Tensor) -> torch.Tensor:
            return m.sum()

    class _IntOutSum(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=-1, dtype=torch.int64)

    class _ComplexId(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    for bad_m, bad_in in (
        (_FloatPlusBool().eval(), (torch.randn(1, 8), torch.tensor([[True, False] * 4]))),
        (_IntPlusInt().eval(), (torch.arange(8, dtype=torch.int64), torch.arange(8, dtype=torch.int64))),
        (_IntPlusInt().eval(), (torch.arange(8, dtype=torch.int8), torch.arange(8, dtype=torch.int8))),
        (_BoolSum().eval(), (torch.tensor([True, False, True, True]),)),
        (_IntOutSum().eval(), (torch.randn(1, 8),)),
        (_ComplexId().eval(), (torch.randn(1, 8, dtype=torch.complex64),)),
    ):
        try:
            velta.compile(bad_m, bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7l. Reductions with dim=None / empty dims (full reduction with keepdim=True and amax())
    class _FullRed(nn.Module):
        def forward(self, x: torch.Tensor):
            return x.sum(dim=None, keepdim=True), x.mean(dim=None, keepdim=True), x.amax()

    fr_m = _FullRed().eval()
    x_fr = torch.randn(2, 4, 8)
    with torch.no_grad():
        fr_refs = fr_m(x_fr)
    vm_fr = velta.compile(fr_m, (x_fr,), linear_fmt="bf16")
    fr_outs = vm_fr(x_fr)
    assert vm_fr.bank_proof.verified and vm_fr.last_result is not None and vm_fr.last_result.bank_conflicts == 0
    for o, r in zip(fr_outs, fr_refs):
        assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=3e-2, atol=5e-2)

    # 7m. conv2d(x, w) + update_state(s, x) keeps x in SRAM and persists to DRAM state
    g_cs = IRGraph("conv_state_upd")
    xc_in = g_cs.input("x", (4, 4, 4), "bf16")
    wc_in = g_cs.weight("w", np.random.default_rng(11).standard_normal((8, 3, 3, 4)).astype(np.float32) * 0.1)
    sc_st = g_cs.state("s", (4, 4, 4), dtype="bf16", init=np.zeros((4, 4, 4), dtype=np.float32))
    yc_out = g_cs.conv2d(xc_in, wc_in, padding=(1, 1))
    g_cs.update_state(sc_st, xc_in)
    g_cs.mark_output(yc_out)
    cg_cs = compile_graph(g_cs, cfg=EDGE_LPDDR5X_CFG, linear_fmt="bf16")
    assert cg_cs.bank_proof.verified
    be_cs = SimBackend(dram_mb=16, cfg=EDGE_LPDDR5X_CFG)
    cg_cs.load_into(be_cs)
    x_val = np.arange(64, dtype=np.float32).reshape(4, 4, 4) * 0.25
    _, r_cs = cg_cs.execute(be_cs, {"x": x_val})
    assert r_cs.bank_conflicts == 0
    st_addr, st_shp, _ = cg_cs.io_addrs[sc_st]
    persisted_x = be_cs.read_bf16(st_addr, st_shp)
    assert np.allclose(persisted_x, x_val, atol=1e-2)


def test_torch_frontend_architectures_and_quant() -> None:
    """VEL-19 Slice 2: 5 distinct real architectures (bf16/mx8/mx4) + torch.compile backend [sim]."""
    if not _has_torch("test_torch_frontend_architectures_and_quant"):
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    has_tf = importlib.util.find_spec("transformers") is not None

    # 1. Dense LLM: real cached SmolLM-135M Layer 0 (bf16, mx8, mx4 + torch.compile backend)
    if has_tf and resolve_model_path("HuggingFaceTB/SmolLM-135M", missing_ok=True) is not None:
        _, smol_mod, [(x_smol,)], _ = resolve_target("smollm")
        with torch.no_grad():
            y_smol_ref = smol_mod(x_smol)
        for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9995), ("mx4", 0.985)):
            vm = velta.compile(smol_mod, (x_smol,), linear_fmt=fmt)
            y = vm(x_smol)
            assert vm.bank_proof.verified and vm.last_result is not None and vm.last_result.bank_conflicts == 0
            assert _cos(y, y_smol_ref) >= min_cos, f"SmolLM-135M [{fmt}] cos={_cos(y, y_smol_ref):.6f} < {min_cos}"
        tb_smol = velta.torch_backend(linear_fmt="mx8")
        smol_tc = torch.compile(smol_mod, backend=tb_smol, fullgraph=True)
        with torch.no_grad():
            y_smol_tc = smol_tc(x_smol)
        assert len(tb_smol.compiled_modules) == 1 and tb_smol.compiled_modules[0].bank_proof.verified
        assert tb_smol.compiled_modules[0].last_result is not None and tb_smol.compiled_modules[0].last_result.bank_conflicts == 0
        assert _cos(y_smol_tc, y_smol_ref) >= 0.9995

    # 2. Hybrid SSM / Gated DeltaNet (Qwen3.5 architecture, real cached Qwen3.5-2B Layer 0 weight slice)
    for fmt, min_cos in (("bf16", 0.999), ("mx8", 0.998)):
        dn_ref, dn_vel, dn_steps, _ = resolve_target("qwen3.5")
        xs_dn = [s[0] for s in dn_steps]
        vm_dn = velta.compile(dn_vel, (xs_dn[0],), linear_fmt=fmt)
        assert vm_dn.bank_proof.verified
        for step, xk in enumerate(xs_dn):
            with torch.no_grad():
                yr = dn_ref(xk)
            yv = vm_dn(xk)
            assert vm_dn.last_result is not None and vm_dn.last_result.bank_conflicts == 0
            assert _cos(yv, yr) >= min_cos, f"DeltaNet [{fmt}] step {step} cos={_cos(yv, yr):.6f} < {min_cos}"
        vm_dn.sync_states_to_module()
        assert _cos(dn_vel.rec_state, dn_ref.rec_state) >= min_cos
        assert _cos(dn_vel.conv_state, dn_ref.conv_state) >= 0.999

    # 3. Vision Transformer (real transformers SiglipVisionEmbeddings + SiglipEncoderLayer) + CNN
    if has_tf:
        from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
        from transformers.models.siglip.modeling_siglip import SiglipEncoderLayer, SiglipVisionEmbeddings

        torch.manual_seed(13)
        scfg = SiglipVisionConfig(
            hidden_size=128, intermediate_size=256, num_hidden_layers=1,
            num_attention_heads=4, image_size=28, patch_size=14, _attn_implementation="sdpa",
        )

        class _SiglipBlock(nn.Module):
            def __init__(self, cfg: SiglipVisionConfig) -> None:
                super().__init__()
                self.emb = SiglipVisionEmbeddings(cfg)
                self.enc = SiglipEncoderLayer(cfg)

            def forward(self, px: torch.Tensor) -> torch.Tensor:
                out = self.enc(self.emb(px), attention_mask=None)
                return out[0] if isinstance(out, tuple) else out

        sig_mod = _SiglipBlock(scfg).eval()
        x_sig = torch.randn(1, 3, 28, 28) * 0.5
        with torch.no_grad():
            y_sig_ref = sig_mod(x_sig)
        for fmt in ("bf16", "mx8"):
            vm_s = velta.compile(sig_mod, (x_sig,), linear_fmt=fmt)
            y_s = vm_s(x_sig)
            assert vm_s.bank_proof.verified and vm_s.last_result is not None and vm_s.last_result.bank_conflicts == 0
            assert _cos(y_s, y_sig_ref) >= 0.9999
        tb_sig = velta.torch_backend(linear_fmt="mx8")
        sig_tc = torch.compile(sig_mod, backend=tb_sig, fullgraph=True)
        with torch.no_grad():
            y_sig_tc = sig_tc(x_sig)
        assert len(tb_sig.compiled_modules) == 1 and tb_sig.compiled_modules[0].bank_proof.verified
        assert tb_sig.compiled_modules[0].last_result is not None and tb_sig.compiled_modules[0].last_result.bank_conflicts == 0
        assert _cos(y_sig_tc, y_sig_ref) >= 0.9999

    class _VisionCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(4, 16, kernel_size=3, padding=1)
            self.c2 = nn.Conv2d(16, 16, kernel_size=3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.max_pool2d(F.relu(self.c1(x)), kernel_size=2)
            h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=True)
            return F.avg_pool2d(F.gelu(self.c2(h), approximate="tanh"), kernel_size=2)

    cnn_m = _VisionCNN().eval()
    x_cnn = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        y_cnn_ref = cnn_m(x_cnn)
    vm_cnn = velta.compile(cnn_m, (x_cnn,), linear_fmt="mx8")
    y_cnn = vm_cnn(x_cnn)
    assert vm_cnn.bank_proof.verified and vm_cnn.last_result is not None and vm_cnn.last_result.bank_conflicts == 0
    assert tuple(y_cnn.shape) == tuple(y_cnn_ref.shape) and _cos(y_cnn, y_cnn_ref) >= 0.999

    # 4. Audio Transformer: real cached openai/whisper-small EncoderLayer 0 (bf16, mx8)
    if has_tf and resolve_model_path("openai/whisper-small", missing_ok=True) is not None:
        _, w_mod, [(x_w,)], _ = resolve_target("whisper")
        with torch.no_grad():
            y_w_ref = w_mod(x_w)
        for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9995)):
            vm_w = velta.compile(w_mod, (x_w,), linear_fmt=fmt)
            y_w = vm_w(x_w)
            assert vm_w.bank_proof.verified and vm_w.last_result is not None and vm_w.last_result.bank_conflicts == 0
            assert _cos(y_w, y_w_ref) >= min_cos

    # 5. Diffusion Transformer: DiT AdaLN-Zero block (bf16, mx8, mx4 + torch.compile backend)
    _, dit_mod, [(x_dit, c_dit)], _ = resolve_target("dit")
    with torch.no_grad():
        y_dit_ref = dit_mod(x_dit, c_dit)
    for fmt, min_cos in (("bf16", 0.9999), ("mx8", 0.9999), ("mx4", 0.99)):
        vm_d = velta.compile(dit_mod, (x_dit, c_dit), linear_fmt=fmt)
        y_d = vm_d(x_dit, c_dit)
        assert vm_d.bank_proof.verified and vm_d.last_result is not None and vm_d.last_result.bank_conflicts == 0
        assert _cos(y_d, y_dit_ref) >= min_cos
    tb_dit = velta.torch_backend(linear_fmt="mx4")
    dit_tc = torch.compile(dit_mod, backend=tb_dit, fullgraph=True)
    with torch.no_grad():
        y_dit_tc = dit_tc(x_dit, c_dit)
    assert len(tb_dit.compiled_modules) == 1 and tb_dit.compiled_modules[0].bank_proof.verified
    assert _cos(y_dit_tc, y_dit_ref) >= 0.99

    # 6. General ATen op edge cases (conv1d g=1 & depthwise, softplus beta, abs, clamp, L2-norm) & strict rejections
    class _OpSuite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1_g1 = nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1, bias=True)
            self.c1_dw = nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1, groups=16, bias=True)

        def forward(self, x1: torch.Tensor, xv: torch.Tensor):
            return (
                self.c1_g1(x1),
                self.c1_dw(x1),
                F.softplus(xv, beta=2.0) + F.softplus(xv, beta=0.5),
                torch.abs(xv) + torch.clamp(xv, -1.2, 1.5),
                xv * torch.rsqrt((xv * xv).sum(dim=-1, keepdim=True) + 1e-6),
            )

    op_m = _OpSuite().eval()
    x1_t, xv_t = torch.randn(2, 16, 10), torch.linspace(-8.0, 8.0, 64).view(2, 32)
    with torch.no_grad():
        op_refs = op_m(x1_t, xv_t)
    vm_op = velta.compile(op_m, (x1_t, xv_t), linear_fmt="bf16")
    op_outs = vm_op(x1_t, xv_t)
    assert vm_op.bank_proof.verified and vm_op.last_result is not None and vm_op.last_result.bank_conflicts == 0
    for o, r in zip(op_outs, op_refs):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) >= 0.9995
    zero_outs = vm_op(x1_t, torch.zeros_like(xv_t))
    assert torch.isfinite(zero_outs[4]).all() and float(zero_outs[4].abs().max()) == 0.0

    class _BadNormP1(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, p=1.0, dim=-1)

    class _BadConvDil(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv1d(8, 8, 3, dilation=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    class _BadConvGrp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv1d(8, 8, 3, groups=2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    class _BadSoftplus(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.softplus(x, beta=1.0, threshold=1.0)

    class _BadSparseEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(16, 8, sparse=True)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.e(idx)

    class _BadRmsEps2e5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 2e-5) * self.w

    for bad_m, bad_in in (
        (_BadNormP1(), (torch.randn(2, 16),)),
        (_BadConvDil(), (torch.randn(1, 8, 8),)),
        (_BadConvGrp(), (torch.randn(1, 8, 8),)),
        (_BadSoftplus(), (torch.randn(1, 8),)),
        (_BadSparseEmb(), (torch.tensor([1, 3, 5], dtype=torch.long),)),
        (_BadRmsEps2e5(), (torch.randn(1, 4, 16),)),
    ):
        try:
            velta.compile(bad_m.eval(), bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for {type(bad_m).__name__}")
        except NotImplementedError:
            pass

    # 7. Adversarial regression tests:
    # 7a. torch.compile(..., backend=velta.torch_backend()) rejects mutated buffers (never silently corrupts state)
    class _MutCopy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s.copy_(self.s + x)
            return self.s + 1.0

    class _MutTAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s.t().add_(x)
            return self.s + 1.0

    class _MutOutKw(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            torch.add(self.s, x, out=self.s)
            return self.s + 1.0

    class _MutIAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("s", torch.zeros(4, 4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.s += x
            return self.s + 1.0

    x_mut = torch.ones(4, 4)
    for mut_cls in (_MutCopy, _MutTAdd, _MutOutKw, _MutIAdd):
        mut_m = mut_cls().eval()
        mut_tc = torch.compile(mut_m, backend=velta.torch_backend(linear_fmt="bf16"), fullgraph=True)
        try:
            with torch.no_grad():
                mut_tc(x_mut)
            raise AssertionError(f"Expected BackendCompilerFailed/NotImplementedError for {mut_cls.__name__}")
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc} {getattr(exc, 'inner_exception', '')}"
            assert "NotImplementedError" in msg or isinstance(exc, NotImplementedError), f"Unexpected error for {mut_cls.__name__}: {msg}"

    # 7b. _match_l2norm must reject denominator broadcast beyond x_shp: (1, 16) / norm.expand(4, 16)
    class _BadL2Expand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n = torch.linalg.vector_norm(x, ord=2.0, dim=-1, keepdim=True).clamp_min(1e-6)
            return x / n.expand(4, 16)

    try:
        velta.compile(_BadL2Expand().eval(), (torch.randn(1, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for L2-norm denominator broadcast beyond x_shp")
    except NotImplementedError:
        pass

    # 7c. Pattern A F.normalize sqrt(d) pre-scaling: d=128, ||x||_2 = 1e-3 -> < 2% relative error
    class _L2SmallNorm(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(x, p=2.0, dim=-1, eps=1e-6)

    torch.manual_seed(77)
    x_sm = torch.randn(2, 128)
    x_sm = x_sm / x_sm.norm(dim=-1, keepdim=True) * 1e-3
    l2m = _L2SmallNorm().eval()
    with torch.no_grad():
        y_l2_ref = l2m(x_sm)
    vm_l2 = velta.compile(l2m, (x_sm,), linear_fmt="bf16")
    y_l2 = vm_l2(x_sm)
    assert vm_l2.bank_proof.verified and vm_l2.last_result is not None and vm_l2.last_result.bank_conflicts == 0
    rel_err = float((y_l2 - y_l2_ref).norm() / y_l2_ref.norm())
    assert rel_err < 0.02, f"F.normalize d=128 ||x||=1e-3 rel_err={rel_err:.4f} >= 0.02"

    # 7d. aten.clamp_max keyword argument form
    class _ClampMaxKw(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp_max(x, max=0.5)

    cm_m = _ClampMaxKw().eval()
    x_cm = torch.linspace(-2.0, 2.0, 16).view(2, 8)
    with torch.no_grad():
        y_cm_ref = cm_m(x_cm)
    vm_cm2 = velta.compile(cm_m, (x_cm,), linear_fmt="bf16")
    y_cm2 = vm_cm2(x_cm)
    assert vm_cm2.bank_proof.verified and vm_cm2.last_result is not None and vm_cm2.last_result.bank_conflicts == 0
    assert torch.allclose(y_cm2, y_cm_ref, rtol=2e-2, atol=2e-2)


def test_torch_frontend_dynamic_gather_norms_and_core_ops() -> None:
    """Dynamic embedding/index_select via gather, tanh, pad, eval BatchNorm, GroupNorm, Gemma norms & eps 1..8."""
    if not _has_torch("test_torch_frontend_dynamic_gather_norms_and_core_ops"):
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from velta.isa import Op, ReduceOp, decode_program

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())

    # 1. Dynamic nn.Embedding (1D, 2D, 3D int64/int32 + padding_idx + runtime updates + negative/OOB rejection)
    torch.manual_seed(101)
    for idx_a, idx_b in (
        (torch.tensor([0, 5, 12, 3, 31, 7], dtype=torch.long), torch.tensor([9, 0, 18, 22, 4, 1], dtype=torch.int32)),
        (torch.randint(0, 32, (2, 8), dtype=torch.long), torch.randint(0, 32, (2, 8), dtype=torch.long)),
        (torch.randint(0, 32, (2, 2, 4), dtype=torch.long), torch.randint(0, 32, (2, 2, 4), dtype=torch.int32)),
    ):
        class _DynEmb(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 24, padding_idx=0)

            def forward(self, ids: torch.Tensor) -> torch.Tensor:
                return self.emb(ids)

        em = _DynEmb().eval()
        vm_e = velta.compile(em, (idx_a,), linear_fmt="bf16")
        assert vm_e.bank_proof.verified
        assert any(nd.op == "gather" for nd in vm_e.ir_graph.nodes), "Expected IRGraph.gather for dynamic embedding"
        for ids in (idx_a, idx_b):
            with torch.no_grad():
                yr = em(ids.to(torch.long))
            yv = vm_e(ids)
            assert vm_e.last_result is not None and vm_e.last_result.bank_conflicts == 0
            assert tuple(yv.shape) == tuple(yr.shape) and torch.allclose(yv, yr, rtol=2e-2, atol=2e-2)
        # Negative runtime index must raise ValueError, OOB must raise IndexError
        bad_neg = idx_a.clone()
        bad_neg.reshape(-1)[0] = -1
        try:
            vm_e(bad_neg)
            raise AssertionError("Expected ValueError for negative runtime embedding index")
        except ValueError:
            pass
        bad_oob = idx_a.clone()
        bad_oob.reshape(-1)[0] = 32
        try:
            vm_e(bad_oob)
            raise AssertionError("Expected IndexError for OOB runtime embedding index")
        except IndexError:
            pass

    # 1b. Constant negative embedding index normalization & scale_grad_by_freq/sparse rejection
    class _ConstNegEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.register_buffer("cidx", torch.tensor([15, 0, 3], dtype=torch.long))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.emb(self.cidx)

    cne = _ConstNegEmb().eval()
    xcne = torch.randn(3, 8)
    with torch.no_grad():
        yr_cne = cne(xcne)
    vm_cne = velta.compile(cne, (xcne,), linear_fmt="bf16")
    yv_cne = vm_cne(xcne)
    assert vm_cne.bank_proof.verified and vm_cne.last_result is not None and vm_cne.last_result.bank_conflicts == 0
    assert torch.allclose(yv_cne, yr_cne, rtol=2e-2, atol=2e-2)

    class _BadScaleGradEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(16, 8, scale_grad_by_freq=True)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.e(ids)

    try:
        velta.compile(_BadScaleGradEmb().eval(), (torch.tensor([1, 2], dtype=torch.long),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for scale_grad_by_freq=True")
    except NotImplementedError:
        pass

    # 1c. Dynamic nn.Embedding -> Transformer layer (Gemma RMSNorm + SDPA + SwiGLU + tied lm_head)
    class _EmbTransformer(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 32, nh: int = 4) -> None:
            super().__init__()
            self.nh, self.hd = nh, d // nh
            self.emb = nn.Embedding(vocab, d)
            self.nw1 = nn.Parameter(torch.randn(d) * 0.1)
            self.nw2 = nn.Parameter(torch.randn(d) * 0.1)
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.gate = nn.Linear(d, d * 2, bias=False)
            self.up = nn.Linear(d, d * 2, bias=False)
            self.down = nn.Linear(d * 2, d, bias=False)
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head.weight = self.emb.weight

        def _gemma_rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * (1.0 + w)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.emb(ids)
            b, s, d = h.shape
            xn = self._gemma_rms(h, self.nw1)
            q, k, v = self.qkv(xn).chunk(3, dim=-1)
            q = q.view(b, s, self.nh, self.hd).transpose(1, 2)
            k = k.view(b, s, self.nh, self.hd).transpose(1, 2)
            v = v.view(b, s, self.nh, self.hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + self.o_proj(a.transpose(1, 2).reshape(b, s, d))
            xn2 = self._gemma_rms(h, self.nw2)
            h = h + self.down(F.silu(self.gate(xn2)) * self.up(xn2))
            return self.lm_head(h)

    torch.manual_seed(102)
    et = _EmbTransformer().eval()
    ids1 = torch.randint(0, 64, (2, 6), dtype=torch.long)
    ids2 = torch.randint(0, 64, (2, 6), dtype=torch.long)
    vm_et = velta.compile(et, (ids1,), linear_fmt="mx8")
    assert vm_et.bank_proof.verified
    for ids in (ids1, ids2):
        with torch.no_grad():
            yr = et(ids)
        yv = vm_et(ids)
        assert vm_et.last_result is not None and vm_et.last_result.bank_conflicts == 0
        assert tuple(yv.shape) == tuple(yr.shape) and _cos(yv, yr) > 0.995, f"EmbTransformer cos={_cos(yv, yr):.6f}"

    # 2. Dynamic torch.index_select on static param & dynamic activation (dim=0, dim=1, dim=-1)
    class _IdxSelMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tab = nn.Parameter(torch.randn(12, 8))

        def forward(self, x: torch.Tensor, i0: torch.Tensor, i1: torch.Tensor, i2: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                torch.index_select(self.tab, 0, i0),
                torch.index_select(x, 0, i0),
                torch.index_select(x, 1, i1),
                torch.index_select(x, -1, i2),
            )

    torch.manual_seed(103)
    ism = _IdxSelMod().eval()
    x_is = torch.randn(12, 6, 8)
    ia0, ia1, ia2 = torch.tensor([2, 7, 0, 11]), torch.tensor([5, 1, 3]), torch.tensor([7, 0, 4, 2, 6])
    ib0, ib1, ib2 = torch.tensor([9, 3, 4, 1]), torch.tensor([0, 4, 2]), torch.tensor([1, 5, 3, 7, 0])
    vm_is = velta.compile(ism, (x_is, ia0, ia1, ia2), linear_fmt="bf16")
    assert vm_is.bank_proof.verified
    for args_is in ((x_is, ia0, ia1, ia2), (x_is * 0.5, ib0, ib1, ib2)):
        with torch.no_grad():
            refs = ism(*args_is)
        outs = vm_is(*args_is)
        assert vm_is.last_result is not None and vm_is.last_result.bank_conflicts == 0
        for o, r in zip(outs, refs):
            assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=2e-2, atol=2e-2)
    try:
        vm_is(x_is, torch.tensor([-1, 0, 1, 2]), ia1, ia2)
        raise AssertionError("Expected ValueError for negative index_select runtime index")
    except ValueError:
        pass

    # 3. torch.tanh across [-10, 10] & F.pad / aten.constant_pad_nd (positive, negative crop, mixed, mode reject)
    class _TanhPadMod(nn.Module):
        def forward(self, x_lin: torch.Tensor, x_p: torch.Tensor) -> tuple[torch.Tensor, ...]:
            t = torch.tanh(x_lin)
            p_pos = F.pad(x_p, (1, 2, 0, 0, 2, 1), mode="constant", value=-0.5)
            p_crop = F.pad(x_p, (-1, -1, 1, -1), mode="constant", value=0.25)
            p_cnd = torch.ops.aten.constant_pad_nd.default(x_p, [2, 0], 1.5)
            return t, p_pos, p_crop, p_cnd

    tpm = _TanhPadMod().eval()
    x_th = torch.linspace(-10.0, 10.0, 128).view(4, 32)
    x_th[0, 0], x_th[0, 1], x_th[0, 2] = -10.0, 0.0, 10.0
    x_pd = torch.randn(2, 4, 5)
    with torch.no_grad():
        r_th, r_pp, r_pc, r_cnd = tpm(x_th, x_pd)
    vm_tp = velta.compile(tpm, (x_th, x_pd), linear_fmt="bf16")
    v_th, v_pp, v_pc, v_cnd = vm_tp(x_th, x_pd)
    assert vm_tp.bank_proof.verified and vm_tp.last_result is not None and vm_tp.last_result.bank_conflicts == 0
    assert float((v_th - r_th).abs().max().item()) < 0.015, f"tanh max err={(v_th - r_th).abs().max().item():.5f}"
    assert float(v_th[0, 0]) == -1.0 and float(v_th[0, 1]) == 0.0 and float(v_th[0, 2]) == 1.0
    for o, r in ((v_pp, r_pp), (v_pc, r_pc), (v_cnd, r_cnd)):
        assert tuple(o.shape) == tuple(r.shape) and torch.allclose(o, r, rtol=2e-2, atol=2e-2)

    class _BadPadReflect(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.pad(x, (1, 1), mode="reflect")

    try:
        velta.compile(_BadPadReflect().eval(), (torch.randn(2, 4, 5),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for F.pad mode='reflect'")
    except NotImplementedError:
        pass

    # 4. Eval BatchNorm (2D/3D/4D, affine & non-affine, rejecting training=True) & GroupNorm (affine & non-affine)
    class _BNAndGN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn1_2d = nn.BatchNorm1d(16)
            self.bn1_3d = nn.BatchNorm1d(16, affine=False)
            self.bn2_aff = nn.BatchNorm2d(16)
            self.bn2_no = nn.BatchNorm2d(16, affine=False)
            self.gn_aff = nn.GroupNorm(4, 16)
            self.gn_no = nn.GroupNorm(4, 16, affine=False)
            for bn in (self.bn1_2d, self.bn1_3d, self.bn2_aff, self.bn2_no):
                bn.running_mean.copy_(torch.randn(16) * 0.5)
                bn.running_var.copy_(torch.rand(16) * 1.5 + 0.25)
                if bn.affine:
                    bn.weight.data.copy_(torch.randn(16) * 0.4 + 1.0)
                    bn.bias.data.copy_(torch.randn(16) * 0.2)
            self.gn_aff.weight.data.copy_(torch.randn(16) * 0.4 + 1.0)
            self.gn_aff.bias.data.copy_(torch.randn(16) * 0.2)

        def forward(self, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return (
                self.bn1_2d(x2),
                self.bn1_3d(x3),
                self.bn2_aff(x4),
                self.bn2_no(x4),
                self.gn_aff(x4),
                self.gn_no(x4),
            )

    torch.manual_seed(104)
    bg = _BNAndGN().eval()
    x2_bg, x3_bg, x4_bg = torch.randn(2, 16), torch.randn(2, 16, 6), torch.randn(2, 16, 4, 4)
    with torch.no_grad():
        refs_bg = bg(x2_bg, x3_bg, x4_bg)
    vm_bg = velta.compile(bg, (x2_bg, x3_bg, x4_bg), linear_fmt="bf16")
    outs_bg = vm_bg(x2_bg, x3_bg, x4_bg)
    assert vm_bg.bank_proof.verified and vm_bg.last_result is not None and vm_bg.last_result.bank_conflicts == 0
    for idx_o, (o, r) in enumerate(zip(outs_bg, refs_bg)):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) > 0.999, f"BN/GN out[{idx_o}] cos={_cos(o, r):.6f}"
        assert torch.allclose(o, r, rtol=3e-2, atol=3e-2)

    class _BadBNTrain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm2d(8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x)

    try:
        velta.compile(_BadBNTrain().train(), (torch.randn(2, 8, 4, 4),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for training-mode BatchNorm2d")
    except NotImplementedError:
        pass

    # 5. Gemma RMSNorm (x*(1+w), x/sqrt(var+eps), unweighted, bf16->fp32->bf16) & unified eps 1e-12 -> eps_pow=8
    class _GemmaNormSuite(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(d) * 0.2)
            self.w2 = nn.Parameter(torch.randn(d) * 0.2)
            self.rms12 = nn.RMSNorm(d, eps=1e-12)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            g1 = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)) * (1.0 + self.w1)
            g2 = (self.w2 + 1.0) * (x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
            g3 = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
            l2 = F.normalize(x, p=2.0, dim=-1)
            r12 = self.rms12(x)
            return g1, g2, g3, l2, r12

    torch.manual_seed(105)
    gns = _GemmaNormSuite().eval()
    x_gn = torch.randn(2, 4, 32)
    with torch.no_grad():
        refs_gn = gns(x_gn)
    vm_gn = velta.compile(gns, (x_gn,), linear_fmt="bf16")
    outs_gn = vm_gn(x_gn)
    assert vm_gn.bank_proof.verified and vm_gn.last_result is not None and vm_gn.last_result.bank_conflicts == 0
    # Verify Gemma 1+w was compile-time folded (zero IR 'add' nodes emitted) and all RMSNORM eps_pow in 1..8
    assert not any(nd.op == "add" for nd in vm_gn.ir_graph.nodes), "Expected compile-time folding of Gemma (1+w)"
    rms_insts = [ins for ins in decode_program(vm_gn.compiled.program) if ins.op == Op.VEC_REDUCE and ins.subop == ReduceOp.RMSNORM]
    assert len(rms_insts) == 5 and all(1 <= ins.dim2 <= 8 for ins in rms_insts), f"Invalid RMSNORM eps_pow: {[i.dim2 for i in rms_insts]}"
    assert sum(1 for ins in rms_insts if ins.dim2 == 8) == 2, f"Expected 2 eps_pow=8 insts (F.normalize + RMSNorm 1e-12), got {[i.dim2 for i in rms_insts]}"
    for idx_o, (o, r) in enumerate(zip(outs_gn, refs_gn)):
        assert tuple(o.shape) == tuple(r.shape) and _cos(o, r) > 0.999, f"GemmaNorm out[{idx_o}] cos={_cos(o, r):.6f}"
        assert torch.allclose(o, r, rtol=3e-2, atol=3e-2)

    # Non-power-of-10 eps still rejected cleanly on nn.RMSNorm / nn.GroupNorm
    for bad_eps_m, bad_in in (
        (nn.RMSNorm(16, eps=1.5e-5), (torch.randn(2, 16),)),
        (nn.GroupNorm(4, 16, eps=2e-5), (torch.randn(2, 16, 4, 4),)),
    ):
        try:
            velta.compile(bad_eps_m.eval(), bad_in, linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for non-power-of-10 eps on {type(bad_eps_m).__name__}")
        except NotImplementedError:
            pass

    # 6. Adversarial regression tests for Slice 1
    # 6a. Mismatched numerator/denominator in div+sqrt raises NotImplementedError (never IndexError)
    class _DivSqrtMismatch(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)

    try:
        velta.compile(_DivSqrtMismatch().eval(), (torch.randn(2, 16), torch.randn(2, 16)), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for mismatched div/sqrt norm")
    except NotImplementedError:
        pass

    # 6b. 1D unweighted RMSNorm squared (`u = x / sqrt(mean(x^2)+eps)`, returning `u * u`) falls through to Pass 2
    class _Rms1DSq(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            u = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            return u * u

    r1sq = _Rms1DSq().eval()
    x1sq = torch.randn(16)
    with torch.no_grad():
        yr_1sq = r1sq(x1sq)
    vm_1sq = velta.compile(r1sq, (x1sq,), linear_fmt="bf16")
    yv_1sq = vm_1sq(x1sq)
    assert vm_1sq.bank_proof.verified and vm_1sq.last_result is not None and vm_1sq.last_result.bank_conflicts == 0
    assert tuple(yv_1sq.shape) == tuple(yr_1sq.shape) and torch.allclose(yv_1sq, yr_1sq, rtol=3e-2, atol=3e-2)

    # 6c. Bool runtime input rejected on nn.Embedding(1, 8)
    class _Emb1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(1, 8)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.e(ids)

    vm_e1 = velta.compile(_Emb1().eval(), (torch.tensor([0], dtype=torch.long),), linear_fmt="bf16")
    try:
        vm_e1(torch.tensor([True]))
        raise AssertionError("Expected ValueError for bool input to nn.Embedding")
    except ValueError:
        pass

    # 6d. Transposed & sliced dynamic embedding indices catch OOB while allowing out-of-slice padding
    class _EmbTrans(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(8, 4)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.e(ids.transpose(0, 1))

    vm_et2 = velta.compile(_EmbTrans().eval(), (torch.tensor([[0, 1], [2, 3]], dtype=torch.long),), linear_fmt="bf16")
    try:
        vm_et2(torch.tensor([[0, 9], [2, 3]], dtype=torch.long))
        raise AssertionError("Expected IndexError for OOB transposed embedding index")
    except IndexError:
        pass

    class _EmbSlice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(8, 4)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.e(ids[:, :3])

    esl = _EmbSlice().eval()
    vm_esl = velta.compile(esl, (torch.tensor([[0, 1, 2, 0, 0], [3, 4, 5, 0, 0]], dtype=torch.long),), linear_fmt="bf16")
    pad_ids = torch.tensor([[0, 1, 2, 99, -1], [3, 4, 5, 99, -1]], dtype=torch.long)
    with torch.no_grad():
        yr_esl = esl(pad_ids)
    yv_esl = vm_esl(pad_ids)
    assert vm_esl.bank_proof.verified and vm_esl.last_result is not None and vm_esl.last_result.bank_conflicts == 0
    assert torch.allclose(yv_esl, yr_esl, rtol=2e-2, atol=2e-2)
    try:
        vm_esl(torch.tensor([[0, 8, 2, 0, 0], [3, 4, 5, 0, 0]], dtype=torch.long))
        raise AssertionError("Expected IndexError for OOB sliced embedding index")
    except IndexError:
        pass
    try:
        vm_esl(torch.tensor([[0, -1, 2, 0, 0], [3, 4, 5, 0, 0]], dtype=torch.long))
        raise AssertionError("Expected ValueError for negative sliced embedding index")
    except ValueError:
        pass

    # 6e. Constant OOB / negative embedding indices rejected with IndexError for both dynamic and static weights
    class _DynWConstIdx(nn.Module):
        def __init__(self, vals: list[int]) -> None:
            super().__init__()
            self.register_buffer("cidx", torch.tensor(vals, dtype=torch.long))

        def forward(self, w: torch.Tensor) -> torch.Tensor:
            return F.embedding(self.cidx, w)

    class _StatWConstNeg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e = nn.Embedding(8, 4)
            self.register_buffer("cidx", torch.tensor([-1, 0], dtype=torch.long))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.e(self.cidx)

    for bad_em, bad_ex in (
        (_DynWConstIdx([99, 0]), (torch.randn(8, 4),)),
        (_DynWConstIdx([-1, 0]), (torch.randn(8, 4),)),
        (_StatWConstNeg(), (torch.randn(2, 4),)),
    ):
        try:
            velta.compile(bad_em.eval(), bad_ex, linear_fmt="bf16")
            raise AssertionError(f"Expected IndexError for invalid constant embedding index in {type(bad_em).__name__}")
        except IndexError:
            pass


def test_torch_frontend_flash_sdpa_grouped_conv_and_nhwc() -> None:
    if not _has_torch("test_torch_frontend_flash_sdpa_grouped_conv_and_nhwc"):
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from velta.sim import RTL_EXACT_CFG

    # 1a. S=512 causal GQA prefill FlashAttention in 1 MB RTL_EXACT_CFG SRAM (zero O(S^2) SRAM)
    class _PrefillSDPA(nn.Module):
        def __init__(self, causal: bool) -> None:
            super().__init__()
            self.causal = causal

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, enable_gqa=True)

    torch.manual_seed(2602)
    q512 = torch.randn(1, 4, 512, 64) * 0.5
    k512 = torch.randn(1, 2, 512, 64) * 0.5
    v512 = torch.randn(1, 2, 512, 64) * 0.5
    m_c512 = _PrefillSDPA(causal=True).eval()
    with torch.no_grad():
        yr512 = m_c512(q512, k512, v512)
    vm512 = velta.compile(m_c512, (q512, k512, v512), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv512 = vm512(q512, k512, v512)
    assert any(n.op == "flash_attn" and n.attrs.get("prefill") for n in vm512.compiled.fused_graph.nodes)
    assert vm512.bank_proof.verified and vm512.last_result is not None and vm512.last_result.bank_conflicts == 0
    assert tuple(yv512.shape) == (1, 4, 512, 64)
    cos512 = float(F.cosine_similarity(yv512.float().reshape(1, -1), yr512.float().reshape(1, -1)).item())
    assert cos512 > 0.9999, f"S=512 causal FlashSDPA cos={cos512:.6f} <= 0.9999"

    # 1b. Non-causal S=128 GQA + B=2 batched S=64 causal + SRAM-resident QKV->FlashSDPA->O Transformer
    q128 = torch.randn(1, 4, 128, 64) * 0.5
    k128 = torch.randn(1, 2, 128, 64) * 0.5
    v128 = torch.randn(1, 2, 128, 64) * 0.5
    m_nc128 = _PrefillSDPA(causal=False).eval()
    with torch.no_grad():
        yr128 = m_nc128(q128, k128, v128)
    vm128 = velta.compile(m_nc128, (q128, k128, v128), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv128 = vm128(q128, k128, v128)
    assert any(n.op == "flash_attn" and n.attrs.get("prefill") for n in vm128.compiled.fused_graph.nodes)
    assert vm128.bank_proof.verified and vm128.last_result is not None and vm128.last_result.bank_conflicts == 0
    cos128 = float(F.cosine_similarity(yv128.float().reshape(1, -1), yr128.float().reshape(1, -1)).item())
    assert cos128 > 0.9999, f"S=128 non-causal FlashSDPA cos={cos128:.6f} <= 0.9999"

    qb2 = torch.randn(2, 2, 64, 64) * 0.5
    kb2 = torch.randn(2, 1, 64, 64) * 0.5
    vb2 = torch.randn(2, 1, 64, 64) * 0.5
    m_b2 = _PrefillSDPA(causal=True).eval()
    with torch.no_grad():
        yrb2 = m_b2(qb2, kb2, vb2)
    vmb2 = velta.compile(m_b2, (qb2, kb2, vb2), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yvb2 = vmb2(qb2, kb2, vb2)
    assert vm128.bank_proof.verified and vmb2.bank_proof.verified
    assert vmb2.last_result is not None and vmb2.last_result.bank_conflicts == 0
    cosb2 = float(F.cosine_similarity(yvb2.float().reshape(1, -1), yrb2.float().reshape(1, -1)).item())
    assert cosb2 > 0.9999, f"B=2 S=64 FlashSDPA cos={cosb2:.6f} <= 0.9999"

    class _PrefillAttnBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(64, 192, bias=False)
            self.o_proj = nn.Linear(64, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(b, s, 2, 32).transpose(1, 2)
            k = k.view(b, s, 2, 32).transpose(1, 2)
            v = v.view(b, s, 2, 32).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return x + self.o_proj(a.transpose(1, 2).reshape(b, s, d))

    m_blk = _PrefillAttnBlock().eval()
    x_blk = torch.randn(1, 64, 64) * 0.3
    with torch.no_grad():
        yr_blk = m_blk(x_blk)
    vm_blk = velta.compile(m_blk, (x_blk,), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_blk = vm_blk(x_blk)
    assert any(n.op == "flash_attn" and n.attrs.get("prefill") for n in vm_blk.compiled.fused_graph.nodes)
    assert vm_blk.bank_proof.verified and vm_blk.last_result is not None and vm_blk.last_result.bank_conflicts == 0
    cos_blk = float(F.cosine_similarity(yv_blk.float().reshape(1, -1), yr_blk.float().reshape(1, -1)).item())
    assert cos_blk > 0.999, f"SRAM QKV->FlashSDPA->O cos={cos_blk:.6f} <= 0.999"

    # 2a. MobileNet / ConvNeXt inverted residual block: ZERO interior NCHW<->NHWC permutes (<= 2 total)
    class _MobileNetBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.expand = nn.Conv2d(16, 32, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(32)
            self.dw = nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=32, bias=True)
            self.bn2 = nn.BatchNorm2d(32)
            self.project = nn.Conv2d(32, 16, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(16)
            self.gamma = nn.Parameter(torch.randn(1, 16, 1, 1) * 0.2 + 1.0)
            for bn in (self.bn1, self.bn2, self.bn3):
                c = bn.num_features
                bn.running_mean.copy_(torch.randn(c) * 0.3)
                bn.running_var.copy_(torch.rand(c) * 1.2 + 0.3)
                bn.weight.data.copy_(torch.randn(c) * 0.2 + 1.0)
                bn.bias.data.copy_(torch.randn(c) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.expand(x)))
            h = F.silu(self.bn2(self.dw(h)))
            h = self.bn3(self.project(h))
            return x + h * self.gamma

    m_mob = _MobileNetBlock().eval()
    x_mob = torch.randn(1, 16, 8, 8) * 0.5
    with torch.no_grad():
        yr_mob = m_mob(x_mob)
    vm_mob = velta.compile(m_mob, (x_mob,), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_mob = vm_mob(x_mob)
    n_trans = sum(1 for n in vm_mob.compiled.fused_graph.nodes if n.op == "copy" and n.attrs.get("mode") == "transpose")
    assert n_trans <= 2, f"Expected <= 2 transpose nodes (entry/exit only) in MobileNet block, got {n_trans}"
    assert vm_mob.bank_proof.verified and vm_mob.last_result is not None and vm_mob.last_result.bank_conflicts == 0
    cos_mob = float(F.cosine_similarity(yv_mob.float().reshape(1, -1), yr_mob.float().reshape(1, -1)).item())
    assert cos_mob > 0.9999, f"MobileNet block cos={cos_mob:.6f} <= 0.9999"

    # 2b. Stride=2 depthwise conv2d + spatial F.pad in NHWC + groups=4 grouped conv2d (B=2)
    class _GroupedStrideConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw_s2 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, groups=16, bias=True)
            self.grp = nn.Conv2d(16, 24, kernel_size=3, stride=1, padding=0, groups=4, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.dw_s2(x))
            h = F.pad(h, (1, 1, 1, 1), mode="constant", value=0.0)
            return self.grp(h)

    m_grp = _GroupedStrideConv().eval()
    x_grp = torch.randn(2, 16, 8, 8) * 0.5
    with torch.no_grad():
        yr_grp = m_grp(x_grp)
    vm_grp = velta.compile(m_grp, (x_grp,), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_grp = vm_grp(x_grp)
    n_trans_grp = sum(1 for n in vm_grp.compiled.fused_graph.nodes if n.op == "copy" and n.attrs.get("mode") == "transpose")
    assert n_trans_grp <= 2, f"Expected <= 2 transpose nodes in grouped/strided DW conv, got {n_trans_grp}"
    assert vm_grp.bank_proof.verified and vm_grp.last_result is not None and vm_grp.last_result.bank_conflicts == 0
    cos_grp = float(F.cosine_similarity(yv_grp.float().reshape(1, -1), yr_grp.float().reshape(1, -1)).item())
    assert cos_grp > 0.9999, f"Grouped+strided DW conv cos={cos_grp:.6f} <= 0.9999"

    # 3a. Stacked 2-layer S=1024 prefill SDPA (tests view alias DRAM sharing for dram_only_outputs in 1 MB SRAM)
    class _StackedSDPA1024(nn.Module):
        def forward(
            self, q: torch.Tensor, k1: torch.Tensor, v1: torch.Tensor, k2: torch.Tensor, v2: torch.Tensor
        ) -> torch.Tensor:
            h = F.scaled_dot_product_attention(q, k1, v1, is_causal=True, enable_gqa=True)
            return F.scaled_dot_product_attention(h, k2, v2, is_causal=True, enable_gqa=True)

    q1k = torch.randn(1, 2, 1024, 64) * 0.5
    k1k_a = torch.randn(1, 1, 1024, 64) * 0.5
    v1k_a = torch.randn(1, 1, 1024, 64) * 0.5
    k1k_b = torch.randn(1, 1, 1024, 64) * 0.5
    v1k_b = torch.randn(1, 1, 1024, 64) * 0.5
    m_st = _StackedSDPA1024().eval()
    with torch.no_grad():
        yr_st = m_st(q1k, k1k_a, v1k_a, k1k_b, v1k_b)
    vm_st = velta.compile(m_st, (q1k, k1k_a, v1k_a, k1k_b, v1k_b), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_st = vm_st(q1k, k1k_a, v1k_a, k1k_b, v1k_b)
    assert vm_st.bank_proof.verified and vm_st.last_result is not None and vm_st.last_result.bank_conflicts == 0
    cos_st = float(F.cosine_similarity(yv_st.float().reshape(1, -1), yr_st.float().reshape(1, -1)).item())
    assert cos_st > 0.9999, f"Stacked 2-layer S=1024 FlashSDPA cos={cos_st:.6f} <= 0.9999"

    # 3b. Causal mask leakage probe: huge future logits (+16000) must NOT leak into row 0
    q_lk = torch.zeros(1, 1, 64, 64)
    k_lk = torch.zeros(1, 1, 64, 64)
    v_lk = torch.zeros(1, 1, 64, 64)
    q_lk[0, 0, 0, 0] = 400.0
    k_lk[0, 0, 1:, 0] = 320.0
    v_lk[0, 0, 0, :] = 1.5
    v_lk[0, 0, 1:, :] = -9.0
    m_lk = _PrefillSDPA(causal=True).eval()
    with torch.no_grad():
        yr_lk = m_lk(q_lk, k_lk, v_lk)
    vm_lk = velta.compile(m_lk, (q_lk, k_lk, v_lk), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_lk = vm_lk(q_lk, k_lk, v_lk)
    assert vm_lk.bank_proof.verified and vm_lk.last_result is not None and vm_lk.last_result.bank_conflicts == 0
    assert torch.allclose(yv_lk[0, 0, 0], yr_lk[0, 0, 0], atol=1e-2), f"Causal leak on row 0: got {yv_lk[0, 0, 0, :4]}"

    # 3c. NHWC >4D static-scalar rank promotion followed by 5D cat
    class _NHWCRank5(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(8, 8, kernel_size=3, padding=1)
            self.register_buffer("sc5", torch.full((1, 1, 1, 1, 1), 2.0))

        def forward(self, x: torch.Tensor, other5: torch.Tensor) -> torch.Tensor:
            y5 = self.conv(x) * self.sc5
            return torch.cat([y5, other5], dim=0)

    m_r5 = _NHWCRank5().eval()
    x_r5 = torch.randn(1, 8, 4, 4) * 0.5
    o_r5 = torch.randn(1, 1, 8, 4, 4) * 0.5
    with torch.no_grad():
        yr_r5 = m_r5(x_r5, o_r5)
    vm_r5 = velta.compile(m_r5, (x_r5, o_r5), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    yv_r5 = vm_r5(x_r5, o_r5)
    assert tuple(yv_r5.shape) == (2, 1, 8, 4, 4)
    assert vm_r5.bank_proof.verified and vm_r5.last_result is not None and vm_r5.last_result.bank_conflicts == 0
    cos_r5 = float(F.cosine_similarity(yv_r5.float().reshape(1, -1), yr_r5.float().reshape(1, -1)).item())
    assert cos_r5 > 0.9999, f"NHWC 5D rank promotion cos={cos_r5:.6f} <= 0.9999"


def test_vel28_slice1_torch_regressions() -> None:
    """VEL-28 Slice 1: Shared-backend DRAM isolation, RNG const-fold guard, int64 output, SDPA batch-broadcast."""
    if not _has_torch("test_vel28_slice1_torch_regressions"):
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from velta.sim import RTL_EXACT_CFG

    torch.manual_seed(2801)

    # 1. Shared VeltaBackend across two VeltaModules (zero weight clobbering)
    shared_be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    m1 = nn.Sequential(nn.Linear(32, 32, bias=False), nn.ReLU()).eval()
    m2 = nn.Sequential(nn.Linear(32, 32, bias=False), nn.SiLU()).eval()
    x_sh = torch.randn(1, 32)
    vm1 = velta.compile(m1, (x_sh,), backend=shared_be, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    vm2 = velta.compile(m2, (x_sh,), backend=shared_be, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    with torch.no_grad():
        r1 = m1(x_sh)
        r2 = m2(x_sh)
    for _ in range(2):
        y1 = vm1(x_sh)
        y2 = vm2(x_sh)
        assert float(F.cosine_similarity(y1.float().reshape(1, -1), r1.float().reshape(1, -1)).item()) > 0.9999
        assert float(F.cosine_similarity(y2.float().reshape(1, -1), r2.float().reshape(1, -1)).item()) > 0.9999

    # 1b. Stateful VeltaModule re-uploads static weights on external DRAM write without overwriting state
    class _CounterAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)
            self.register_buffer("acc", torch.zeros(1, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.acc.add_(self.lin(x))
            return self.acc.clone()

    st_be = SimBackend(dram_mb=4, cfg=RTL_EXACT_CFG)
    m_st = _CounterAdd().eval()
    m_st_ref = _CounterAdd().eval()
    m_st_ref.load_state_dict(m_st.state_dict())
    x_st = torch.randn(1, 16) * 0.25
    vm_st = velta.compile(m_st, (x_st,), backend=st_be, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    with torch.no_grad():
        ref_s0 = m_st_ref(x_st)
        ref_s1 = m_st_ref(x_st)
    out_s0 = vm_st(x_st)
    assert float(F.cosine_similarity(out_s0.float().reshape(1, -1), ref_s0.float().reshape(1, -1)).item()) > 0.999
    # Clobber only static weight image in DRAM (not the state buffer!)
    for addr, blob in vm_st._static_dram_images:
        st_be.write_dram(addr, bytes(len(blob)))
    out_s1 = vm_st(x_st)
    assert float(F.cosine_similarity(out_s1.float().reshape(1, -1), ref_s1.float().reshape(1, -1)).item()) > 0.999

    # 1c. torch.compile with explicit graph_break on a shared VeltaBackend allocates disjoint arenas
    class _GraphBreakMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(32, 32, bias=False)
            self.fc2 = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.fc1(x))
            torch._dynamo.graph_break()
            return self.fc2(h)

    gb_be = SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG)
    m_gb = _GraphBreakMLP().eval()
    tb_gb = velta.torch_backend(backend=gb_be, cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    cm_gb = torch.compile(m_gb, backend=tb_gb)
    x_gb = torch.randn(1, 32)
    with torch.no_grad():
        y_gb_ref = m_gb(x_gb)
        y_gb_1 = cm_gb(x_gb)
        y_gb_2 = cm_gb(x_gb)
    assert len(tb_gb.compiled_modules) == 2
    a0_end = tb_gb.compiled_modules[0].compiled.dram_used
    a1_addrs = [addr for addr, _ in tb_gb.compiled_modules[1].compiled.dram_images]
    assert a1_addrs and min(a1_addrs) >= a0_end, f"Subgraph arenas overlapped: min={min(a1_addrs)} < {a0_end}"
    assert float(F.cosine_similarity(y_gb_1.float().reshape(1, -1), y_gb_ref.float().reshape(1, -1)).item()) > 0.9999
    assert float(F.cosine_similarity(y_gb_2.float().reshape(1, -1), y_gb_ref.float().reshape(1, -1)).item()) > 0.9999

    # 2. _const_fold rejects nondeterministic RNG ops (torch.randn)
    class _RandConstMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.randn(1, 16)

    try:
        velta.compile(_RandConstMod().eval(), (torch.randn(1, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for torch.randn in _const_fold")
    except NotImplementedError:
        pass

    # 3. VeltaModule preserves non-float (torch.int64) output dtype and enforces u32 upper bound
    class _IntEcho(nn.Module):
        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return torch.cat([idx, idx], dim=-1)

    idx_in = torch.tensor([[1, 5, 9, 42]], dtype=torch.int64)
    vm_int = velta.compile(_IntEcho().eval(), (idx_in,), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    y_int = vm_int(idx_in)
    assert y_int.dtype == torch.int64, f"Expected torch.int64 output, got {y_int.dtype}"
    assert torch.equal(y_int, torch.cat([idx_in, idx_in], dim=-1))
    try:
        vm_int(torch.tensor([[1, 5, 9, (1 << 33)]], dtype=torch.int64))
        raise AssertionError("Expected ValueError for u32 input > 0xFFFFFFFF")
    except ValueError:
        pass

    # 4. _lower_sdpa batch-broadcasted K/V (b_k=1, b_v=1, b_q=2) in both general and prefill paths
    class _SDPAMod(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    sdpa_m = _SDPAMod().eval()
    q_b = torch.randn(2, 2, 4, 16) * 0.5
    k_b = torch.randn(1, 2, 6, 16) * 0.5
    v_b = torch.randn(1, 2, 6, 16) * 0.5
    vm_sdpa = velta.compile(sdpa_m, (q_b, k_b, v_b), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    with torch.no_grad():
        y_sdpa_ref = sdpa_m(q_b, k_b, v_b)
    y_sdpa_v = vm_sdpa(q_b, k_b, v_b)
    assert tuple(y_sdpa_v.shape) == (2, 2, 4, 16)
    assert float(F.cosine_similarity(y_sdpa_v.float().reshape(1, -1), y_sdpa_ref.float().reshape(1, -1)).item()) > 0.999

    q_pf = torch.randn(2, 2, 32, 16) * 0.4
    k_pf = torch.randn(1, 2, 32, 16) * 0.4
    v_pf = torch.randn(1, 2, 32, 16) * 0.4
    vm_pf = velta.compile(sdpa_m, (q_pf, k_pf, v_pf), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    with torch.no_grad():
        y_pf_ref = sdpa_m(q_pf, k_pf, v_pf)
    y_pf_v = vm_pf(q_pf, k_pf, v_pf)
    assert tuple(y_pf_v.shape) == (2, 2, 32, 16)
    assert vm_pf.bank_proof.verified and vm_pf.last_result is not None and vm_pf.last_result.bank_conflicts == 0
    assert float(F.cosine_similarity(y_pf_v.float().reshape(1, -1), y_pf_ref.float().reshape(1, -1)).item()) > 0.999

    # 5. Partial-slice idx_bounds + echoed non-gather output enforces full-tensor u32 domain [0, 0xFFFFFFFF]
    class _PartialIdxAndEcho(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 16)

        def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return self.emb(ids[:, :2]), ids[:, 2:]

    vm_pe = velta.compile(_PartialIdxAndEcho().eval(), (torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),), cfg=RTL_EXACT_CFG, linear_fmt="bf16")
    emb_ok, tail_ok = vm_pe(torch.tensor([[1, 2, 3, 4]], dtype=torch.int64))
    assert tuple(emb_ok.shape) == (1, 2, 16)
    assert tail_ok.dtype == torch.int64 and torch.equal(tail_ok, torch.tensor([[3, 4]], dtype=torch.int64))
    for bad_unindexed in (torch.tensor([[1, 2, -5, 4]], dtype=torch.int64), torch.tensor([[1, 2, (1 << 33), 4]], dtype=torch.int64)):
        try:
            vm_pe(bad_unindexed)
            raise AssertionError(f"Expected ValueError for out-of-u32 echoed slice: {bad_unindexed}")
        except ValueError:
            pass
    try:
        vm_pe(torch.tensor([[1, 9, 3, 4]], dtype=torch.int64))
        raise AssertionError("Expected IndexError for OOB embedding index in _PartialIdxAndEcho")
    except IndexError:
        pass

    # 6. Additional impure ops (new_empty, normal_functional, poisson, dropout) rejected in _const_fold
    from velta.torch_frontend import _is_impure_op
    for imp_op in (
        torch.ops.aten.new_empty.default,
        torch.ops.aten.new_empty_strided.default,
        torch.ops.aten.poisson.default,
        torch.ops.aten.random.default,
        torch.ops.aten.native_dropout.default,
        torch.ops.aten.normal_functional.default,
        torch.ops.aten.uniform.default,
        torch.ops.aten.rrelu_with_noise.default,
    ):
        assert _is_impure_op(imp_op), f"Expected _is_impure_op({imp_op}) to be True"

    class _NewEmptyConst(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("seed", torch.zeros(1, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.seed.new_empty(1, 16)

    try:
        velta.compile(_NewEmptyConst().eval(), (torch.randn(1, 16),), linear_fmt="bf16")
        raise AssertionError("Expected NotImplementedError for new_empty in _const_fold")
    except NotImplementedError:
        pass



def test_torch_frontend_const_buf_mutation_multi_subgraph_and_fold() -> None:
    """Torch frontend: OpOverload/inplace buffer mutation detection, exact gather index bounds, multi-subgraph resident tracking, LeafSpec suppression, eval dropout const-fold & 3D conv/pool guards."""
    if not _has_torch("test_torch_frontend_const_buf_mutation_multi_subgraph_and_fold"):
        return
    import warnings
    import torch
    import torch.fx as fx
    import torch.nn as nn
    import torch.nn.functional as F
    from velta.sim import RTL_EXACT_CFG
    from velta.torch_frontend import _is_lifted_const_buf

    # 1. _is_lifted_const_buf detects mutable ATen OpOverloads, underscore-named functions, and inplace=True kwargs
    class _BufSource:
        class _Base:
            member = "_buffers"
        base = _Base()

    class _GraphArg:
        source = _BufSource()

    aten = torch.ops.aten
    for mut_fn, extra_args, kw in (
        (aten.add_.Tensor, (1.0,), {}),
        (aten.zero_.default, (), {}),
        (aten.fill_.Scalar, (0.0,), {}),
        (aten.index_put_.default, ([torch.tensor([0])], torch.tensor([1.0])), {}),
        (F.relu_, (), {}),
        (F.relu, (), {"inplace": True}),
    ):
        g_fx = fx.Graph()
        ph = g_fx.placeholder("buf")
        ph.meta["grapharg"] = _GraphArg()
        g_fx.call_function(mut_fn, args=(ph, *extra_args), kwargs=kw)
        assert not _is_lifted_const_buf(ph), f"Failed to detect mutable op {mut_fn} (kwargs={kw})"

    g_ro = fx.Graph()
    ph_ro = g_ro.placeholder("buf_ro")
    ph_ro.meta["grapharg"] = _GraphArg()
    g_ro.call_function(aten.add.Tensor, args=(ph_ro, 1.0))
    assert _is_lifted_const_buf(ph_ro)

    # 2. Exact tracked gather index bounds: slice + cat on the same u32 input rejects OOB & negative indices
    class _SliceAndCatEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 16)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.emb(idx[:2]).sum(-1).sum() + self.emb(torch.cat([idx, idx], dim=0)).sum(-1).sum()

    m_sc = _SliceAndCatEmb().eval()
    vm_sc = velta.compile(m_sc, (torch.tensor([0, 1, 2, 3], dtype=torch.long),), linear_fmt="bf16")
    y_sc = vm_sc(torch.tensor([0, 1, 2, 3], dtype=torch.long))
    assert torch.allclose(y_sc, m_sc(torch.tensor([0, 1, 2, 3], dtype=torch.long)), atol=0.1, rtol=0.05)
    for bad_oob in (torch.tensor([0, 1, 9, 10], dtype=torch.long), torch.tensor([0, 1, -5, 999], dtype=torch.long)):
        try:
            vm_sc(bad_oob)
            raise AssertionError(f"Expected IndexError for OOB slice+cat embedding input {bad_oob.tolist()}")
        except IndexError:
            pass
    try:
        vm_sc(torch.tensor([0, 1, -5, 2], dtype=torch.long))
        raise AssertionError("Expected ValueError for negative slice+cat embedding input")
    except ValueError:
        pass

    # 3. Multi-subgraph torch_backend zero static-weight re-upload + external write invalidation
    torch.manual_seed(2803)
    class _TwoSubgraph(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(32, 32)
            self.l2 = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.l1(x))
            torch._dynamo.graph_break()
            return self.l2(h)

    m_two = _TwoSubgraph().eval()
    be_two = SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG)
    tb = velta.torch_backend(backend=be_two, linear_fmt="mx8")
    c_two = torch.compile(m_two, backend=tb)
    x1 = torch.randn(1, 32)
    x2 = torch.randn(1, 32)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always", FutureWarning)
        y1 = c_two(x1)
    assert not any("LeafSpec" in str(w.message) for w in wrec), "LeafSpec FutureWarning was not suppressed!"
    assert len(tb.compiled_modules) == 2
    assert torch.allclose(y1, m_two(x1), atol=0.1, rtol=0.05)

    # Second forward on shared backend: 2 dynamic inputs -> exactly 2 write_dram calls (0 static re-uploads)
    seq_before = be_two._dram_write_seq
    y2 = c_two(x2)
    seq_delta = be_two._dram_write_seq - seq_before
    assert seq_delta == 2, f"Expected 2 DRAM writes (inputs only, 0 static re-uploads), got {seq_delta}"
    assert torch.allclose(y2, m_two(x2), atol=0.1, rtol=0.05)

    # External write clobbers static weights -> next forward detects seq change and reloads cleanly
    addr0, blob0 = tb.compiled_modules[0]._static_dram_images[0]
    be_two.write_dram(addr0, bytes(len(blob0)))
    seq_after_clobber = be_two._dram_write_seq
    y2_re = c_two(x2)
    assert be_two._dram_write_seq - seq_after_clobber > 2
    assert torch.allclose(y2_re, y2, atol=1e-4)

    # 4. _const_fold allows eval-mode dropout on a constant buffer
    class _ConstEvalDropout(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("c", torch.ones(1, 16) * 2.0)
            self.drop = nn.Dropout(p=0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.drop(self.c)

    md = _ConstEvalDropout().eval()
    vm_d = velta.compile(md, (torch.randn(1, 16),), linear_fmt="bf16")
    xd = torch.randn(1, 16)
    assert torch.allclose(vm_d(xd), md(xd), atol=0.05)

    # 5. 3D unbatched conv2d / avg_pool2d raise clean NotImplementedError
    class _Conv2d3D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = nn.Conv2d(4, 4, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.c(x)

    class _Pool2d3D(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.avg_pool2d(x, 2)

    for mod_3d in (_Conv2d3D().eval(), _Pool2d3D().eval()):
        try:
            velta.compile(mod_3d, (torch.randn(4, 8, 8),), linear_fmt="bf16")
            raise AssertionError(f"Expected NotImplementedError for 3D unbatched input on {type(mod_3d).__name__}")
        except NotImplementedError:
            pass

TESTS = (
    test_torch_frontend_compile_and_backend,
    test_torch_frontend_architectures_and_quant,
    test_torch_frontend_dynamic_gather_norms_and_core_ops,
    test_torch_frontend_flash_sdpa_grouped_conv_and_nhwc,
    test_vel28_slice1_torch_regressions,
    test_torch_frontend_const_buf_mutation_multi_subgraph_and_fold,
)
