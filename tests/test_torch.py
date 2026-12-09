"""Optional PyTorch frontend & CLI verification tests (5 real architectures + torch.compile)."""

from __future__ import annotations

import importlib.util
import numpy as np

import velta
from velta.__main__ import main as cli_main


def _has_torch() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ModuleNotFoundError:
        return False


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def test_cli_pure_numpy_and_mlp_smoke() -> None:
    assert cli_main(["--version"]) == 0
    assert cli_main(["verify", "--target", "mlp"]) == 0


def test_torch_5_real_architectures() -> None:
    if not _has_torch():
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # 1. Dense Transformer block (SmolLM-style RMSNorm + GQA SDPA + SwiGLU MLP, mx8 & mx4)
    torch.manual_seed(1)
    class SmolLMBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1, self.n2 = nn.RMSNorm(128), nn.RMSNorm(128)
            self.wq = nn.Linear(128, 128, bias=False)
            self.wk = nn.Linear(128, 64, bias=False)
            self.wv = nn.Linear(128, 64, bias=False)
            self.wo = nn.Linear(128, 128, bias=False)
            self.wg = nn.Linear(128, 256, bias=False)
            self.wu = nn.Linear(128, 256, bias=False)
            self.wd = nn.Linear(256, 128, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.n1(x)
            q = self.wq(h).view(1, 4, 4, 32).transpose(1, 2)
            k = self.wk(h).view(1, 4, 2, 32).transpose(1, 2).repeat_interleave(2, dim=1)
            v = self.wv(h).view(1, 4, 2, 32).transpose(1, 2).repeat_interleave(2, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, 4, 128)
            x = x + self.wo(a)
            h2 = self.n2(x)
            return x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))

    tx = torch.randn(1, 4, 128)
    tm = SmolLMBlock().eval()
    with torch.no_grad():
        tref = tm(tx).numpy()
    for fmt, min_c in (("mx8", 0.999), ("mx4", 0.99)):
        vm = velta.compile(tm, tx, linear_fmt=fmt)
        assert vm.bank_proof.verified
        got = vm(tx).numpy()
        assert vm.last_result is not None and vm.last_result.bank_conflicts == 0
        assert _cos(got, tref) > min_c, f"SmolLMBlock {fmt} cos too low"

    # 2. Hybrid Qwen3.5-style Gated DeltaNet recurrent step (3 steps + sync_states_to_module)
    torch.manual_seed(2)
    class GatedDeltaNetStep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(64, 192, bias=False)
            self.decay_proj = nn.Linear(64, 4, bias=True)
            self.beta_proj = nn.Linear(64, 4, bias=True)
            self.out_proj = nn.Linear(64, 64, bias=False)
            self.register_buffer("rec_state", torch.zeros(1, 4, 16, 16))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.qkv(x).view(1, 3, 4, 16).unbind(1)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-5)
            decay = torch.sigmoid(self.decay_proj(x)).view(1, 4, 1, 1)
            beta = torch.sigmoid(self.beta_proj(x)).view(1, 4, 1)
            pred = (self.rec_state @ k.unsqueeze(-1)).squeeze(-1)
            delta = beta * (v - pred)
            s_new = decay * self.rec_state + k.unsqueeze(-1) * delta.unsqueeze(-2)
            self.rec_state.copy_(s_new)
            y = (s_new @ q.unsqueeze(-1)).squeeze(-1).reshape(1, 64)
            return self.out_proj(y)

    dm_ref = GatedDeltaNetStep().eval()
    dm_vel = GatedDeltaNetStep().eval()
    dm_vel.load_state_dict(dm_ref.state_dict())
    xs = [torch.randn(1, 64) for _ in range(3)]
    vm_d = velta.compile(dm_vel, xs[0], linear_fmt="mx8")
    assert vm_d.bank_proof.verified
    for step_x in xs:
        with torch.no_grad():
            ref_y = dm_ref(step_x).numpy()
            got_y = vm_d(step_x).numpy()
        assert vm_d.last_result is not None and vm_d.last_result.bank_conflicts == 0
        assert _cos(got_y, ref_y) > 0.999
    vm_d.sync_states_to_module()
    assert _cos(dm_vel.rec_state.numpy(), dm_ref.rec_state.numpy()) > 0.999

    # 3. Vision SigLIP-style patch Conv2d + ViT block + mean pool
    torch.manual_seed(3)
    class SigLIPMini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch = nn.Conv2d(3, 64, kernel_size=4, stride=4)
            self.n1, self.n2 = nn.LayerNorm(64), nn.LayerNorm(64)
            self.qkv = nn.Linear(64, 192)
            self.proj = nn.Linear(64, 64)
            self.fc1 = nn.Linear(64, 128)
            self.fc2 = nn.Linear(128, 64)
        def forward(self, img: torch.Tensor) -> torch.Tensor:
            x = self.patch(img).flatten(2).transpose(1, 2)  # (1, 4, 64)
            h = self.n1(x)
            q, k, v = self.qkv(h).view(1, 4, 3, 2, 32).permute(2, 0, 3, 1, 4).unbind(0)
            x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 4, 64))
            x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
            return x.mean(dim=1)

    sm = SigLIPMini().eval()
    img = torch.randn(1, 3, 8, 8)
    vm_s = velta.compile(sm, img, linear_fmt="mx8")
    assert vm_s.bank_proof.verified
    with torch.no_grad():
        assert _cos(vm_s(img).numpy(), sm(img).numpy()) > 0.999
    assert vm_s.last_result is not None and vm_s.last_result.bank_conflicts == 0

    # 4. DiT AdaLN-Zero modulation block
    torch.manual_seed(4)
    class DiTBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(64, elementwise_affine=False), nn.LayerNorm(64, elementwise_affine=False)
            self.ada = nn.Linear(64, 6 * 64)
            self.qkv = nn.Linear(64, 192)
            self.proj = nn.Linear(64, 64)
            self.fc1, self.fc2 = nn.Linear(64, 128), nn.Linear(128, 64)
        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            s1, sc1, g1, s2, sc2, g2 = self.ada(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
            h = self.n1(x) * (1.0 + sc1) + s1
            q, k, v = self.qkv(h).view(1, 4, 3, 2, 32).permute(2, 0, 3, 1, 4).unbind(0)
            x = x + g1 * self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 4, 64))
            h2 = self.n2(x) * (1.0 + sc2) + s2
            return x + g2 * self.fc2(F.gelu(self.fc1(h2)))

    dit = DiTBlock().eval()
    dx, dc = torch.randn(1, 4, 64), torch.randn(1, 64)
    vm_dit = velta.compile(dit, (dx, dc), linear_fmt="mx8")
    assert vm_dit.bank_proof.verified
    with torch.no_grad():
        assert _cos(vm_dit(dx, dc).numpy(), dit(dx, dc).numpy()) > 0.999
    assert vm_dit.last_result is not None and vm_dit.last_result.bank_conflicts == 0

    # 5. MobileNet-style depthwise + pointwise Conv2d + GroupNorm + BatchNorm2d + MaxPool2d + nn.Embedding
    torch.manual_seed(5)
    class MobileNetMini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.dw = nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16)
            self.gn = nn.GroupNorm(4, 16)
            self.pw = nn.Conv2d(16, 32, 1)
            self.bn = nn.BatchNorm2d(32)
            self.head = nn.Linear(32, 16)
        def forward(self, img: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
            h = F.relu6(self.gn(self.dw(img)))
            h = F.max_pool2d(F.relu(self.bn(self.pw(h))), 2)
            pooled = h.mean(dim=(2, 3))
            return self.head(pooled) + self.emb(tok).mean(dim=1)

    mn = MobileNetMini().eval()
    m_img = torch.randn(1, 16, 8, 8)
    m_tok = torch.tensor([[1, 7, 15, 23]], dtype=torch.long)
    vm_mn = velta.compile(mn, (m_img, m_tok), linear_fmt="mx8")
    assert vm_mn.bank_proof.verified
    with torch.no_grad():
        assert _cos(vm_mn(m_img, m_tok).numpy(), mn(m_img, m_tok).numpy()) > 0.999
    assert vm_mn.last_result is not None and vm_mn.last_result.bank_conflicts == 0


def test_torch_compile_backend() -> None:
    if not _has_torch():
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(6)
    class TwoStage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 64)
            self.l2 = nn.Linear(64, 64)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.l1(x))
            torch._dynamo.graph_break()
            return self.l2(h)

    m = TwoStage().eval()
    x = torch.randn(2, 64)
    compiled = torch.compile(m, backend=velta.torch_backend(linear_fmt="mx8"))
    with torch.no_grad():
        ref = m(x).numpy()
        got1 = compiled(x).numpy()
        got2 = compiled(x).numpy()
    assert _cos(got1, ref) > 0.999 and _cos(got2, ref) > 0.999



def test_adversarial_torch_frontend_regressions() -> None:
    if not _has_torch():
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def expect_exc(exc_t, fn):
        try:
            fn()
        except exc_t:
            return
        raise AssertionError(f"Expected {exc_t.__name__}")

    torch.manual_seed(99)

    # [P1-9] SDPA: rectangular causal, positional scale, static bool mask, dropout_p>0 rejected, dynamic bool rejected
    class RectCausalSDPA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("bmask", torch.tensor([[[[True, True, False, False], [True, True, True, False]]]]))
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            y1 = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25)
            y2 = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bmask)
            return y1, y2

    qm, km, vm_t = torch.randn(1, 2, 2, 16), torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16)
    sm = RectCausalSDPA().eval()
    vsm = velta.compile(sm, (qm, km, vm_t), linear_fmt="mx8")
    with torch.no_grad():
        r1, r2 = sm(qm, km, vm_t)
        g1, g2 = vsm(qm, km, vm_t)
    assert _cos(g1.numpy(), r1.numpy()) > 0.999 and _cos(g2.numpy(), r2.numpy()) > 0.999

    class DropoutSDPA(nn.Module):
        def forward(self, q: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, q, q, dropout_p=0.1)
    expect_exc(NotImplementedError, lambda: velta.compile(DropoutSDPA().eval(), qm))

    class DynBoolMaskSDPA(nn.Module):
        def forward(self, q: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, q, q, attn_mask=m)
    expect_exc(NotImplementedError, lambda: velta.compile(DynBoolMaskSDPA().eval(), (qm, torch.ones(1, 1, 2, 2, dtype=torch.bool))))

    # [P1-10] Pool guards (ceil_mode, count_include_pad=False+pad>0, divisor_override, dilation!=1)
    img = torch.randn(1, 4, 5, 5)
    for mod in (
        nn.AvgPool2d(2, ceil_mode=True),
        nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False),
        nn.AvgPool2d(2, divisor_override=2),
        nn.MaxPool2d(2, dilation=2),
        nn.MaxPool2d(2, ceil_mode=True),
    ):
        expect_exc(NotImplementedError, lambda m=mod: velta.compile(m.eval(), img))

    # [P1-11] ConvTranspose2d rejected + grouped Conv1d works accurately
    expect_exc(NotImplementedError, lambda: velta.compile(nn.ConvTranspose2d(4, 4, 3).eval(), img))
    c1 = nn.Conv1d(8, 8, 3, padding=1, groups=2).eval()
    x1 = torch.randn(1, 8, 12)
    vc1 = velta.compile(c1, x1, linear_fmt="bf16")
    with torch.no_grad():
        assert _cos(vc1(x1).numpy(), c1(x1).numpy()) > 0.999

    # [P2-12] Dead aten.t(weight) permute pruned from addmm
    lin = nn.Linear(32, 32).eval()
    lx = torch.randn(2, 32)
    vlin = velta.compile(lin, lx, linear_fmt="mx8")
    assert all(nd.op != "permute" for nd in vlin.compiled.plan.qgraph.nodes)

    # [P2-13] type_as works + float->u32 cast rejected; [P3-15] empty dim=[] sum + strict shape check
    class TypeAsAndEmptyDim(nn.Module):
        def forward(self, x: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x.to(torch.bfloat16).type_as(ref), torch.sum(x, dim=[])
    tm = TypeAsAndEmptyDim().eval()
    tx, tref = torch.randn(4, 8), torch.randn(4, 8, dtype=torch.float32)
    vtm = velta.compile(tm, (tx, tref))
    with torch.no_grad():
        ga, gb = vtm(tx, tref)
        ra, rb = tm(tx, tref)
    assert _cos(ga.numpy(), ra.numpy()) > 0.999 and abs(float(gb.item()) - float(rb.item())) < 0.2
    # Strict shape rejection: (8, 4) must NOT silently reshape to (4, 8)!
    expect_exc(ValueError, lambda: vtm(torch.randn(8, 4), tref))

    class BadCast(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.to(torch.int64)
    expect_exc(NotImplementedError, lambda: velta.compile(BadCast().eval(), tx))

TESTS = [
    test_cli_pure_numpy_and_mlp_smoke,
    test_torch_5_real_architectures,
    test_torch_compile_backend,
    test_adversarial_torch_frontend_regressions,
]
