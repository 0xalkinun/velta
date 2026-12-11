"""PyTorch frontend: real architectures, torch.compile, and unsupported ops."""

from __future__ import annotations

import pytest

from helpers import cosine

TORCH_HINT = "PyTorch not installed; run: pip install -e '.[torch]'"
torch = pytest.importorskip("torch", reason=TORCH_HINT)

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import velta  # noqa: E402

pytestmark = pytest.mark.torch


def _assert_clean_run(vm) -> None:
    assert vm.last_result is not None
    assert vm.last_result.bank_conflicts == 0


# ---------------------------------------------------------------------------
# Small versions of real architectures
# ---------------------------------------------------------------------------


class SmolLMBlock(nn.Module):
    """RMSNorm, GQA causal attention, and a SwiGLU MLP."""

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
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(a.transpose(1, 2).reshape(1, 4, 128))
        h2 = self.n2(x)
        return x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))


@pytest.mark.parametrize(("fmt", "min_cos"), [("mx8", 0.999), ("mx4", 0.99)])
def test_dense_transformer_block(fmt: str, min_cos: float) -> None:
    torch.manual_seed(1)
    x = torch.randn(1, 4, 128)
    model = SmolLMBlock().eval()
    with torch.no_grad():
        ref = model(x).numpy()
    vm = velta.compile(model, x, linear_fmt=fmt)
    assert vm.bank_proof.verified
    got = vm(x).numpy()
    _assert_clean_run(vm)
    assert cosine(got, ref) > min_cos


class GatedDeltaNetStep(nn.Module):
    """One recurrent step of a Qwen3.5-style Gated DeltaNet, with state in a buffer."""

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


def test_gated_deltanet_state_tracks_pytorch_over_three_steps() -> None:
    torch.manual_seed(2)
    ref_model = GatedDeltaNetStep().eval()
    vel_model = GatedDeltaNetStep().eval()
    vel_model.load_state_dict(ref_model.state_dict())
    xs = [torch.randn(1, 64) for _ in range(3)]
    vm = velta.compile(vel_model, xs[0], linear_fmt="mx8")
    assert vm.bank_proof.verified
    for x in xs:
        with torch.no_grad():
            ref_y = ref_model(x).numpy()
            got_y = vm(x).numpy()
        _assert_clean_run(vm)
        assert cosine(got_y, ref_y) > 0.999
    vm.sync_states_to_module()
    assert cosine(vel_model.rec_state.numpy(), ref_model.rec_state.numpy()) > 0.999


class SigLIPMini(nn.Module):
    """Patch Conv2d, one ViT block, and mean pooling."""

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
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 4, 64)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x.mean(dim=1)


def test_siglip_style_vision_block() -> None:
    torch.manual_seed(3)
    model = SigLIPMini().eval()
    img = torch.randn(1, 3, 8, 8)
    vm = velta.compile(model, img, linear_fmt="mx8")
    assert vm.bank_proof.verified
    with torch.no_grad():
        assert cosine(vm(img).numpy(), model(img).numpy()) > 0.999
    _assert_clean_run(vm)


class DiTBlock(nn.Module):
    """A DiT block with AdaLN-Zero modulation."""

    def __init__(self) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(64, elementwise_affine=False)
        self.n2 = nn.LayerNorm(64, elementwise_affine=False)
        self.ada = nn.Linear(64, 6 * 64)
        self.qkv = nn.Linear(64, 192)
        self.proj = nn.Linear(64, 64)
        self.fc1, self.fc2 = nn.Linear(64, 128), nn.Linear(128, 64)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        h = self.n1(x) * (1.0 + sc1) + s1
        q, k, v = self.qkv(h).view(1, 4, 3, 2, 32).permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 4, 64)
        x = x + g1 * self.proj(attn)
        h2 = self.n2(x) * (1.0 + sc2) + s2
        return x + g2 * self.fc2(F.gelu(self.fc1(h2)))


def test_dit_adaln_block() -> None:
    torch.manual_seed(4)
    model = DiTBlock().eval()
    x, cond = torch.randn(1, 4, 64), torch.randn(1, 64)
    vm = velta.compile(model, (x, cond), linear_fmt="mx8")
    assert vm.bank_proof.verified
    with torch.no_grad():
        assert cosine(vm(x, cond).numpy(), model(x, cond).numpy()) > 0.999
    _assert_clean_run(vm)


class MobileNetMini(nn.Module):
    """Depthwise and pointwise Conv2d, GroupNorm, BatchNorm2d, MaxPool2d, and an Embedding."""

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


def test_mobilenet_style_conv_norm_pool_embedding() -> None:
    torch.manual_seed(5)
    model = MobileNetMini().eval()
    img = torch.randn(1, 16, 8, 8)
    tok = torch.tensor([[1, 7, 15, 23]], dtype=torch.long)
    vm = velta.compile(model, (img, tok), linear_fmt="mx8")
    assert vm.bank_proof.verified
    with torch.no_grad():
        assert cosine(vm(img, tok).numpy(), model(img, tok).numpy()) > 0.999
    _assert_clean_run(vm)


# ---------------------------------------------------------------------------
# torch.compile backend
# ---------------------------------------------------------------------------


class TwoStage(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(64, 64)
        self.l2 = nn.Linear(64, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.l1(x))
        torch._dynamo.graph_break()
        return self.l2(h)


def test_torch_compile_backend_across_graph_break() -> None:
    torch.manual_seed(6)
    model = TwoStage().eval()
    x = torch.randn(2, 64)
    compiled = torch.compile(model, backend=velta.torch_backend(linear_fmt="mx8"))
    with torch.no_grad():
        ref = model(x).numpy()
        first = compiled(x).numpy()
        second = compiled(x).numpy()
    assert cosine(first, ref) > 0.999
    assert cosine(second, ref) > 0.999


# ---------------------------------------------------------------------------
# Attention, pooling, convolution, and casts
# ---------------------------------------------------------------------------


class RectCausalSDPA(nn.Module):
    """Causal attention with fewer queries than keys and a scale, plus a constant bool mask."""

    def __init__(self) -> None:
        super().__init__()
        mask = torch.tensor([[[[True, True, False, False], [True, True, True, False]]]])
        self.register_buffer("bmask", mask)

    def forward(self, q, k, v) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25)
        y2 = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bmask)
        return y1, y2


def test_sdpa_rectangular_causal_scale_and_constant_bool_mask() -> None:
    torch.manual_seed(99)
    q, k, v = torch.randn(1, 2, 2, 16), torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16)
    model = RectCausalSDPA().eval()
    vm = velta.compile(model, (q, k, v), linear_fmt="mx8")
    with torch.no_grad():
        ref_causal, ref_masked = model(q, k, v)
        got_causal, got_masked = vm(q, k, v)
    assert cosine(got_causal.numpy(), ref_causal.numpy()) > 0.999
    assert cosine(got_masked.numpy(), ref_masked.numpy()) > 0.999


class DropoutSDPA(nn.Module):
    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, q, q, dropout_p=0.1)


class DynamicBoolMaskSDPA(nn.Module):
    def forward(self, q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, q, q, attn_mask=mask)


class FloatToInt(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.int64)


QUERY = (1, 2, 2, 16)
IMAGE = (1, 4, 5, 5)


@pytest.mark.parametrize(
    ("make_module", "make_inputs"),
    [
        pytest.param(DropoutSDPA, lambda: torch.randn(QUERY), id="sdpa-dropout"),
        pytest.param(
            DynamicBoolMaskSDPA,
            lambda: (torch.randn(QUERY), torch.ones(1, 1, 2, 2, dtype=torch.bool)),
            id="sdpa-input-bool-mask",
        ),
        pytest.param(
            lambda: nn.AvgPool2d(2, ceil_mode=True), lambda: torch.randn(IMAGE),
            id="avgpool-ceil-mode",
        ),
        pytest.param(
            lambda: nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False),
            lambda: torch.randn(IMAGE),
            id="avgpool-exclude-pad",
        ),
        pytest.param(
            lambda: nn.AvgPool2d(2, divisor_override=2), lambda: torch.randn(IMAGE),
            id="avgpool-divisor-override",
        ),
        pytest.param(
            lambda: nn.MaxPool2d(2, dilation=2), lambda: torch.randn(IMAGE),
            id="maxpool-dilation",
        ),
        pytest.param(
            lambda: nn.MaxPool2d(2, ceil_mode=True), lambda: torch.randn(IMAGE),
            id="maxpool-ceil-mode",
        ),
        pytest.param(
            lambda: nn.ConvTranspose2d(4, 4, 3), lambda: torch.randn(IMAGE),
            id="conv-transpose-2d",
        ),
        pytest.param(FloatToInt, lambda: torch.randn(4, 8), id="float-to-int64"),
    ],
)
def test_unsupported_op_raises_not_implemented(make_module, make_inputs) -> None:
    with pytest.raises(NotImplementedError):
        velta.compile(make_module().eval(), make_inputs())


def test_grouped_conv1d() -> None:
    torch.manual_seed(99)
    model = nn.Conv1d(8, 8, 3, padding=1, groups=2).eval()
    x = torch.randn(1, 8, 12)
    vm = velta.compile(model, x, linear_fmt="bf16")
    with torch.no_grad():
        assert cosine(vm(x).numpy(), model(x).numpy()) > 0.999


def test_linear_bias_does_not_leave_a_dead_transpose() -> None:
    # addmm comes with aten.t(weight); the frontend must prune it.
    torch.manual_seed(99)
    vm = velta.compile(nn.Linear(32, 32).eval(), torch.randn(2, 32), linear_fmt="mx8")
    assert all(node.op != "permute" for node in vm.compiled.plan.qgraph.nodes)


class TypeAsAndEmptyDimSum(nn.Module):
    def forward(self, x: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x.to(torch.bfloat16).type_as(ref), torch.sum(x, dim=[])


@pytest.fixture
def type_as_module():
    torch.manual_seed(99)
    model = TypeAsAndEmptyDimSum().eval()
    x, ref = torch.randn(4, 8), torch.randn(4, 8, dtype=torch.float32)
    return model, velta.compile(model, (x, ref)), x, ref


def test_type_as_and_sum_over_empty_dim_list(type_as_module) -> None:
    model, vm, x, ref = type_as_module
    with torch.no_grad():
        got_cast, got_sum = vm(x, ref)
        ref_cast, ref_sum = model(x, ref)
    assert cosine(got_cast.numpy(), ref_cast.numpy()) > 0.999
    assert abs(float(got_sum.item()) - float(ref_sum.item())) < 0.2


def test_compiled_module_rejects_transposed_input_shape(type_as_module) -> None:
    # (8, 4) must not be silently reshaped to the compiled (4, 8).
    _, vm, _, ref = type_as_module
    with pytest.raises(ValueError):
        vm(torch.randn(8, 4), ref)
