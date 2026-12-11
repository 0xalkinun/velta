"""Graph IR and compiler: helpers, tiling, spilling, state, gather, and the bank check."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from helpers import SMOLLM, align64, cosine, swiglu
from velta.compiler import compile_graph, verify_zero_bank_conflicts
from velta.ir import CANONICAL_OPS, IRGraph
from velta.isa import dma_load, halt, loop
from velta.runtime import SimBackend
from velta.sim import EDGE_LPDDR5X_CFG, KINTEX7_480T_CFG, RTL_EXACT_CFG, TileConfig
from velta.weights import SafetensorsStore, resolve_model_path

# 32 KB of SRAM (4 KB per bank) forces spills and DRAM-streamed tensors.
TIGHT_CFG = replace(
    EDGE_LPDDR5X_CFG, name="Velta-Tight-32KB", clock_ghz=0.25, dram_bw_gbs=4.0, sram_kb=32
)


def _backend(cfg: TileConfig = RTL_EXACT_CFG, dram_mb: int = 8) -> SimBackend:
    return SimBackend(dram_mb=dram_mb, cfg=cfg)


def _causal_mask(shape: tuple[int, ...]) -> np.ndarray:
    return np.triu(np.full(shape, -1e9, dtype=np.float32), k=1)


def _softmax(scores: np.ndarray) -> np.ndarray:
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return probs / probs.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# IR basics
# ---------------------------------------------------------------------------


def test_ir_has_ten_canonical_ops() -> None:
    expected = (
        "linear", "gemm", "alu", "sfu", "reduce", "gather", "view", "slice", "permute", "cat",
    )
    assert CANONICAL_OPS == expected
    assert len(CANONICAL_OPS) == 10


def test_one_weight_used_as_mx4_and_mx8() -> None:
    rng = np.random.default_rng(10)
    g = IRGraph("multi_fmt")
    x = g.input("x", (2, 64), "bf16")
    w = g.weight("w", rng.standard_normal((64, 64)).astype(np.float32) * 0.1, fmt="mx4")
    y4 = g.linear(x, w, fmt="mx4", name="y4")
    y8 = g.linear(x, w, fmt="mx8", name="y8")
    z = g.alu("add", y4, y8)
    g.mark_output(y4, y8, z)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    assert cg.bank_proof.conflicts == 0
    xin = rng.standard_normal((2, 64)).astype(np.float32)
    outs, res = cg.execute(_backend(), {"x": xin})
    assert res.bank_conflicts == 0
    ref = xin @ g.weights["w"].T
    assert cosine(outs[y4], ref) > 0.985
    assert cosine(outs[y8], ref) > 0.9995
    assert cosine(outs[z], 2.0 * ref) > 0.995


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda g, x, w: g.view(x, (3, 64)), id="view-wrong-size"),
        pytest.param(lambda g, x, w: g.permute(x, (0, 0)), id="permute-repeated-axis"),
        pytest.param(lambda g, x, w: g.gather(w, x), id="gather-bf16-indices"),
    ],
)
def test_ir_rejects_invalid_shape_ops(build) -> None:
    g = IRGraph("invalid")
    x = g.input("x", (2, 64), "bf16")
    w = g.weight("w", np.zeros((64, 64), np.float32), fmt="mx4")
    with pytest.raises(ValueError):
        build(g, x, w)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda g, q: g.alu("neg", q, out_dtype="u32"), id="alu-to-u32"),
        pytest.param(lambda g, q: g.permute(q, (0, 1, 5)), id="permute-axis-out-of-range"),
        pytest.param(
            lambda g, q: g.conv2d(
                g.input("img", (1, 2, 4, 4)), np.zeros((2, 2, 3, 3), np.float32), stride=(0, 1)
            ),
            id="conv2d-zero-stride",
        ),
    ],
)
def test_ir_rejects_bad_dtype_axis_and_stride(build) -> None:
    g = IRGraph("guards")
    q = g.input("q", (2, 2, 16), "bf16")
    with pytest.raises(ValueError):
        build(g, q)


# ---------------------------------------------------------------------------
# Layer helpers built from the 10 ops
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def helper_run() -> dict:
    """Compile one graph with every helper as an output and run it once."""
    rng = np.random.default_rng(11)
    g = IRGraph("helpers")
    x = g.input("x", (2, 32), "fp32")
    w_norm = g.const("wn", rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32), "fp32")
    b_norm = g.const("bn", rng.uniform(-0.2, 0.2, size=(32,)).astype(np.float32), "fp32")
    angles = np.linspace(0, 1, 16, dtype=np.float32).reshape(1, 16)
    cos_c = g.const("rc", np.cos(angles), "fp32")
    sin_c = g.const("rs", np.sin(angles), "fp32")
    # Causal GQA attention: 4 query heads, 2 KV heads, 4 positions, head dim 16.
    q = g.input("q", (1, 4, 4, 16), "bf16")
    k = g.input("k", (1, 2, 4, 16), "bf16")
    v = g.input("v", (1, 2, 4, 16), "bf16")
    nodes = {
        "exp": g.exp(x, out_dtype="fp32"),
        "sigmoid": g.sigmoid(x, out_dtype="fp32"),
        "silu": g.silu(x, out_dtype="fp32"),
        "tanh": g.tanh(x, out_dtype="fp32"),
        "gelu": g.gelu(x, out_dtype="fp32"),
        "rmsnorm": g.rmsnorm(x, w_norm, eps=1e-5, out_dtype="fp32"),
        "layernorm": g.layernorm(x, w_norm, b_norm, eps=1e-5, out_dtype="fp32"),
        "softmax": g.softmax(x, axis=-1, out_dtype="fp32"),
        "rope": g.rope(x, cos_c, sin_c, out_dtype="fp32"),
        "sdpa": g.sdpa(q, k, v, is_causal=True, out_dtype="fp32"),
        "reduce_axis0": g.reduce("sum", x, axis=0, keepdim=False, out_dtype="fp32"),
    }
    g.mark_output(*nodes.values())
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    inputs = {
        "x": rng.standard_normal((2, 32)).astype(np.float32) * 0.8,
        "q": rng.standard_normal((1, 4, 4, 16)).astype(np.float32) * 0.5,
        "k": rng.standard_normal((1, 2, 4, 16)).astype(np.float32) * 0.5,
        "v": rng.standard_normal((1, 2, 4, 16)).astype(np.float32) * 0.5,
    }
    outs, res = cg.execute(_backend(), inputs)
    return {
        "graph": g,
        "compiled": cg,
        "result": res,
        "inputs": inputs,
        "outputs": {name: outs[node] for name, node in nodes.items()},
    }


def test_helpers_lower_to_canonical_ops_without_conflicts(helper_run: dict) -> None:
    assert all(node.op in CANONICAL_OPS for node in helper_run["graph"].nodes)
    assert helper_run["compiled"].bank_proof.verified
    assert helper_run["result"].bank_conflicts == 0


def _helper_reference(name: str, g: IRGraph, inputs: dict) -> np.ndarray:
    x = inputs["x"]
    wn, bn = g.consts["wn"], g.consts["bn"]
    if name == "exp":
        return np.exp(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "silu":
        return x / (1.0 + np.exp(-x))
    if name == "tanh":
        return np.tanh(x)
    if name == "gelu":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    if name == "rmsnorm":
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * wn
    if name == "layernorm":
        xc = x - np.mean(x, axis=-1, keepdims=True)
        return xc / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + 1e-5) * wn + bn
    if name == "softmax":
        return _softmax(x)
    if name == "rope":
        c0, s0 = g.consts["rc"], g.consts["rs"]
        lo, hi = x[:, :16], x[:, 16:]
        return np.concatenate([lo * c0 - hi * s0, hi * c0 + lo * s0], axis=-1)
    if name == "sdpa":
        k_rep = np.repeat(inputs["k"], 2, axis=1)
        v_rep = np.repeat(inputs["v"], 2, axis=1)
        scores = (inputs["q"] @ np.swapaxes(k_rep, -1, -2)) / math.sqrt(16)
        scores += _causal_mask((1, 1, 4, 4))
        return _softmax(scores) @ v_rep
    if name == "reduce_axis0":
        return x.sum(axis=0)
    raise KeyError(name)


@pytest.mark.parametrize(
    ("name", "min_cos"),
    [
        ("exp", 0.99999),
        ("sigmoid", 0.99999),
        ("silu", 0.99999),
        ("tanh", 0.99999),
        ("gelu", 0.99999),
        ("rmsnorm", 0.99999),
        ("layernorm", 0.99999),
        ("softmax", 0.99999),
        ("rope", 0.99999),
        ("sdpa", 0.999),
        ("reduce_axis0", 0.99999),
    ],
)
def test_helper_matches_numpy(helper_run: dict, name: str, min_cos: float) -> None:
    ref = _helper_reference(name, helper_run["graph"], helper_run["inputs"])
    assert cosine(helper_run["outputs"][name], ref) > min_cos


def _numpy_conv2d(x, w, b, stride, padding, groups):
    batch, _, height, width = x.shape
    c_out, c_group, k_h, k_w = w.shape
    s_h, s_w = stride
    p_h, p_w = padding
    xp = np.pad(x, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)))
    h_out = (height + 2 * p_h - k_h) // s_h + 1
    w_out = (width + 2 * p_w - k_w) // s_w + 1
    out = np.zeros((batch, c_out, h_out, w_out), dtype=np.float32)
    out_per_group = c_out // groups
    for grp in range(groups):
        in_lo = grp * c_group
        for oc in range(out_per_group):
            channel = grp * out_per_group + oc
            for oy in range(h_out):
                for ox in range(w_out):
                    patch = xp[:, in_lo : in_lo + c_group,
                               oy * s_h : oy * s_h + k_h, ox * s_w : ox * s_w + k_w]
                    out[:, channel, oy, ox] = np.sum(patch * w[channel], axis=(1, 2, 3))
    return out + b.reshape(1, c_out, 1, 1)


@pytest.mark.parametrize(
    ("c_in", "c_out", "stride", "padding", "groups"),
    [
        pytest.param(4, 8, (2, 2), (1, 1), 1, id="strided-padded"),
        pytest.param(8, 8, (2, 1), (1, 1), 8, id="depthwise"),
        pytest.param(8, 12, (1, 1), (1, 1), 4, id="grouped"),
    ],
)
def test_conv2d_matches_numpy(c_in, c_out, stride, padding, groups) -> None:
    rng = np.random.default_rng(12)
    xin = rng.standard_normal((1, c_in, 6, 6)).astype(np.float32)
    w = rng.standard_normal((c_out, c_in // groups, 3, 3)).astype(np.float32) * 0.2
    b = rng.standard_normal((c_out,)).astype(np.float32) * 0.1
    g = IRGraph("conv2d")
    x = g.input("x", xin.shape, "bf16")
    bias = g.const("b", b, "fp32")
    y = g.conv2d(
        x, w, bias, stride=stride, padding=padding, groups=groups, fmt="bf16", out_dtype="fp32"
    )
    g.mark_output(y)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    outs, res = cg.execute(_backend(), {"x": xin})
    assert res.bank_conflicts == 0
    ref = _numpy_conv2d(xin, w, b, stride, padding, groups)
    assert cosine(outs[y], ref) > 0.999


def test_3d_causal_sdpa_matches_numpy() -> None:
    rng = np.random.default_rng(42)
    g = IRGraph("sdpa_3d")
    q = g.input("q", (2, 2, 16), "bf16")
    k = g.input("k", (2, 4, 16), "bf16")
    v = g.input("v", (2, 4, 16), "bf16")
    out = g.sdpa(q, k, v, is_causal=True, out_dtype="fp32")
    g.mark_output(out)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    q_in = rng.standard_normal((2, 2, 16)).astype(np.float32)
    k_in = rng.standard_normal((2, 4, 16)).astype(np.float32)
    v_in = rng.standard_normal((2, 4, 16)).astype(np.float32)
    outs, res = cg.execute(_backend(), {"q": q_in, "k": k_in, "v": v_in})
    assert res.bank_conflicts == 0
    scores = (q_in @ np.swapaxes(k_in, -1, -2)) / math.sqrt(16) + _causal_mask((1, 2, 4))
    assert cosine(outs[out], _softmax(scores) @ v_in) > 0.999


# ---------------------------------------------------------------------------
# SRAM allocation, spilling, and tiling
# ---------------------------------------------------------------------------


def test_belady_spills_and_reloads_under_tight_sram() -> None:
    rng = np.random.default_rng(13)
    g = IRGraph("belady_diamond")
    x = g.input("x", (4, 256), "fp32")  # 4 KB
    # Six 4 KB branches live at once do not fit in 20 KB of activation SRAM.
    branches = []
    for i in range(6):
        c = g.const(f"c{i}", rng.uniform(0.5, 1.5, size=(1, 256)).astype(np.float32), "fp32")
        branches.append(g.alu("mul", x, c, out_dtype="fp32"))
    acc = branches[0]
    for branch in branches[1:]:
        acc = g.alu("add", acc, branch, out_dtype="fp32")
    g.mark_output(acc)
    cg = compile_graph(g, cfg=TIGHT_CFG)
    assert cg.bank_proof.verified
    assert cg.stats()["spills"] > 0
    assert cg.stats()["reloads"] > 0
    xin = rng.standard_normal((4, 256)).astype(np.float32)
    outs, res = cg.execute(_backend(TIGHT_CFG), {"x": xin})
    assert res.bank_conflicts == 0
    ref = sum(xin * g.consts[f"c{i}"] for i in range(6))
    assert cosine(outs[acc], ref) > 0.99999


def test_linear_with_k_over_4095_tiles_and_overlaps_weights() -> None:
    rng = np.random.default_rng(13)
    g = IRGraph("large_kn_linear")
    x = g.input("x", (2, 4224), "bf16")
    w = g.weight("w", rng.standard_normal((256, 4224)).astype(np.float32) * 0.05, fmt="mx8")
    y = g.linear(x, w, fmt="mx8", out_dtype="fp32")
    g.mark_output(y)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    assert cg.bank_proof.overlap_pairs > 0
    xin = rng.standard_normal((2, 4224)).astype(np.float32)
    outs, res = cg.execute(_backend(dram_mb=16), {"x": xin})
    assert res.bank_conflicts == 0
    assert res.overlap_cycles > 0
    assert cosine(outs[y], xin @ g.weights["w"].T) > 0.999


def test_dram_streamed_alu_and_reduce_under_tight_sram() -> None:
    # Mixed BF16 and FP32 sizes in a wide ALU, a swapped-operand SUB, and a reduce.
    rng = np.random.default_rng(42)
    g = IRGraph("tight_alu_reduce")
    a = g.input("a", (16, 512), "bf16")  # 16 KB, too big to stay resident
    b = g.input("b", (1, 512), "bf16")
    y_add = g.alu("add", a, b, out_dtype="fp32")
    y_sub = g.alu("sub", g.scalar(2.0, "bf16"), a, out_dtype="fp32")
    y_sum = g.reduce("sum", a, axis=-1, keepdim=False, out_dtype="fp32")
    g.mark_output(y_add, y_sub, y_sum)
    cg = compile_graph(g, cfg=TIGHT_CFG)
    assert cg.bank_proof.verified
    a_in = rng.standard_normal((16, 512)).astype(np.float32)
    b_in = rng.standard_normal((1, 512)).astype(np.float32)
    outs, res = cg.execute(_backend(TIGHT_CFG, dram_mb=16), {"a": a_in, "b": b_in})
    assert res.bank_conflicts == 0
    assert cosine(outs[y_add], a_in + b_in) > 0.9999
    assert cosine(outs[y_sub], 2.0 - a_in) > 0.9999
    assert cosine(outs[y_sum], a_in.sum(axis=-1)) > 0.9999


def test_fp32_inputs_tile_under_tight_sram() -> None:
    # An FP32-input linear, and a K=1, N=512 GEMM with an FP32 B operand.
    rng = np.random.default_rng(42)
    g = IRGraph("tight_fp32")
    x = g.input("x", (2, 512), "fp32")
    w = g.weight("w", rng.standard_normal((64, 512)).astype(np.float32) * 0.1, fmt="mx8")
    y_lin = g.linear(x, w, fmt="mx8", out_dtype="fp32")
    ga = g.input("ga", (2, 1), "bf16")
    gb = g.input("gb", (1, 512), "fp32")
    y_gemm = g.gemm(ga, gb, transpose_b=False, out_dtype="fp32")
    g.mark_output(y_lin, y_gemm)
    cg = compile_graph(g, cfg=TIGHT_CFG)
    assert cg.bank_proof.verified
    x_in = rng.standard_normal((2, 512)).astype(np.float32)
    ga_in = rng.standard_normal((2, 1)).astype(np.float32)
    gb_in = rng.standard_normal((1, 512)).astype(np.float32)
    inputs = {"x": x_in, "ga": ga_in, "gb": gb_in}
    outs, res = cg.execute(_backend(TIGHT_CFG, dram_mb=16), inputs)
    assert res.bank_conflicts == 0
    assert cosine(outs[y_lin], x_in @ g.weights["w"].T) > 0.999
    assert cosine(outs[y_gemm], ga_in @ gb_in) > 0.999


def test_32bit_values_copy_bit_exactly_through_shape_ops() -> None:
    # u32 and fp32 bit patterns, including 0x3F807F81 and 32641..32703, through
    # DRAM/SRAM copies, slice, permute, and cat.
    g = IRGraph("bitexact_32b")
    u = g.input("u", (2, 4), "u32")
    u_cat = g.cat([g.slice(g.permute(u, (1, 0)), 0, 1, 3)] * 2, axis=1)
    f = g.input("f", (16, 256), "fp32")  # DRAM-streamed under TIGHT_CFG
    f_slice = g.slice(f, 1, 10, 20)
    g.mark_output(u_cat, f_slice)
    cg = compile_graph(g, cfg=TIGHT_CFG)
    assert cg.bank_proof.verified
    u_vals = np.array(
        [[0x3F807F81, 32641, 32655, 32703], [0x7F800001, 0, 123456789, 0xFFFFFFFF]],
        dtype=np.uint32,
    )
    f_bits = np.full(16 * 256, 0x3F807F81, dtype=np.uint32)
    f_vals = f_bits.view(np.float32).reshape(16, 256)
    outs, res = cg.execute(_backend(TIGHT_CFG, dram_mb=16), {"u": u_vals, "f": f_vals})
    assert res.bank_conflicts == 0
    u_ref = np.concatenate([u_vals.T[1:3], u_vals.T[1:3]], axis=1)
    assert np.array_equal(outs[u_cat], u_ref)
    assert np.array_equal(outs[f_slice].view(np.uint32), f_vals[:, 10:20].view(np.uint32))


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def test_state_swap_through_dram_has_no_war_hazard() -> None:
    g = IRGraph("state_swap")
    s0_init = np.arange(4096, dtype=np.float32).reshape(16, 256)
    s1_init = (np.arange(4096, dtype=np.float32) + 10000.0).reshape(16, 256)
    s0 = g.state("s0", s0_init, "fp32")
    s1 = g.state("s1", s1_init, "fp32")
    g.update_state(s0, s1)
    g.update_state(s1, s0)
    g.mark_output(s0, s1)
    cg = compile_graph(g, cfg=TIGHT_CFG)  # states too big for SRAM, so they live in DRAM
    assert cg.bank_proof.verified
    backend = _backend(TIGHT_CFG, dram_mb=16)
    outs, res = cg.execute(backend, {})
    assert res.bank_conflicts == 0
    assert np.array_equal(outs[s0], s0_init)
    assert np.array_equal(outs[s1], s1_init)
    states = cg.read_states(backend)
    assert np.array_equal(states["s0"], s1_init)
    assert np.array_equal(states["s1"], s0_init)


@pytest.fixture
def accumulator_graph():
    g = IRGraph("state_preserve")
    x = g.input("x", (1, 8), "fp32")
    state = g.state("s", np.zeros((1, 8), dtype=np.float32), "fp32")
    nxt = g.alu("add", state, x, out_dtype="fp32")
    g.update_state(state, nxt)
    g.mark_output(nxt)
    return compile_graph(g, cfg=RTL_EXACT_CFG)


def test_invalid_input_does_not_clobber_state(accumulator_graph) -> None:
    backend = _backend()
    accumulator_graph.execute(backend, {"x": np.ones((1, 8), dtype=np.float32)})
    with pytest.raises(ValueError):
        accumulator_graph.execute(backend, {"x": np.ones((2, 4), dtype=np.float32)})
    assert np.allclose(accumulator_graph.read_states(backend)["s"], 1.0)


def test_write_states_rejects_unknown_name(accumulator_graph) -> None:
    with pytest.raises(KeyError):
        accumulator_graph.write_states(_backend(), {"nope": np.zeros((1, 8))})


# ---------------------------------------------------------------------------
# Gather, stateful accumulation, and resident programs
# ---------------------------------------------------------------------------


@pytest.fixture
def gather_state_graph():
    """emb[idx] added into a running state; outputs the old state and the new one."""
    rng = np.random.default_rng(14)
    g = IRGraph("gather_state")
    table = g.weight("emb", rng.standard_normal((32, 16)).astype(np.float32), fmt="bf16",
                     dtype="bf16")
    idx = g.input("idx", (4,), "u32")
    state = g.state("acc", np.zeros((4, 16), dtype=np.float32), dtype="fp32")
    old_view = g.view(state, (4, 16))
    nxt = g.alu("add", state, g.gather(table, idx), out_dtype="fp32")
    g.update_state(state, nxt)
    g.mark_output(old_view, nxt)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG, dram_base=0)
    assert cg.bank_proof.verified
    return g, cg, old_view, nxt


@pytest.mark.parametrize(
    "bad_idx", [[0, 1, 32, 3], [-1, 1, 2, 3]], ids=["past-table-end", "negative"]
)
def test_gather_index_checked_before_execution(gather_state_graph, bad_idx) -> None:
    g, cg, old_view, nxt = gather_state_graph
    backend = _backend()
    with pytest.raises(IndexError):
        cg.execute(backend, {"idx": np.array(bad_idx, dtype=np.int64)})
    # The rejected call must not have touched the state.
    i0 = np.array([1, 5, 9, 13], dtype=np.uint32)
    o0, _ = cg.execute(backend, {"idx": i0})
    assert np.allclose(o0[old_view], 0.0, atol=1e-6)
    assert cosine(o0[nxt], g.weights["emb"][i0]) > 0.9999


def test_stateful_gather_accumulates_and_keeps_old_view(gather_state_graph) -> None:
    g, cg, old_view, nxt = gather_state_graph
    backend = _backend()
    i0 = np.array([1, 5, 9, 13], dtype=np.uint32)
    i1 = np.array([2, 6, 10, 14], dtype=np.uint32)
    emb = g.weights["emb"]
    o0, r0 = cg.execute(backend, {"idx": i0})
    assert r0.bank_conflicts == 0
    assert np.allclose(o0[old_view], 0.0, atol=1e-6)
    assert cosine(o0[nxt], emb[i0]) > 0.9999
    o1, r1 = cg.execute(backend, {"idx": i1})
    assert r1.bank_conflicts == 0
    # The view of the old state must not see the state update.
    assert cosine(o1[old_view], emb[i0]) > 0.9999
    assert cosine(o1[nxt], emb[i0] + emb[i1]) > 0.9999


def test_programs_at_disjoint_dram_stay_resident(gather_state_graph) -> None:
    _, cg, _, _ = gather_state_graph
    backend = _backend()
    cg.load_into(backend)
    g2 = IRGraph("peer")
    px = g2.input("x", (1, 16), "bf16")
    g2.mark_output(g2.alu("neg", px))
    cg2 = compile_graph(g2, cfg=RTL_EXACT_CFG, dram_base=align64(cg.dram_used))
    assert cg2.load_into(backend) is True
    assert cg.load_into(backend) is False  # still resident
    assert cg2.load_into(backend) is False
    # Any outside write to DRAM invalidates the cache.
    backend.write_dram(cg2.dram_used, b"\x00" * 64)
    assert cg2.load_into(backend) is True


def test_gather_from_computed_table_with_sliced_indices() -> None:
    # Table and indices are both computed in SRAM and must stay live for the gather.
    rng = np.random.default_rng(42)
    g = IRGraph("dirty_gather")
    t = g.input("t", (8, 16), "fp32")
    idx = g.input("idx", (6,), "u32")
    table = g.alu("add", t, g.scalar(1.5, "fp32"), out_dtype="fp32")
    out = g.gather(table, g.slice(idx, 0, 1, 5))
    g.mark_output(out)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    assert cg.bank_proof.verified
    t_in = rng.standard_normal((8, 16)).astype(np.float32)
    i_in = np.array([7, 2, 5, 0, 3, 6], dtype=np.uint32)
    outs, res = cg.execute(_backend(dram_mb=16), {"t": t_in, "idx": i_in})
    assert res.bank_conflicts == 0
    assert np.allclose(outs[out], (t_in + 1.5)[i_in[1:5]], atol=1e-5)


def test_gather_const_index_checked_through_view() -> None:
    g = IRGraph("const_view")
    table = g.weight("t", np.zeros((4, 8), dtype=np.float32), fmt="bf16")
    idx = g.const("ci", np.array([[0, 4]], dtype=np.uint32), "u32")
    g.mark_output(g.gather(table, g.view(idx, (2,))))
    with pytest.raises(IndexError):
        compile_graph(g, cfg=RTL_EXACT_CFG)


def test_gather_input_index_checked_through_view_and_slice() -> None:
    g = IRGraph("input_view")
    table = g.weight("t", np.ones((4, 8), dtype=np.float32), fmt="bf16")
    idx = g.input("idx", (2, 2), "u32")
    g.mark_output(g.gather(table, g.slice(g.view(idx, (4,)), 0, 0, 2)))
    cg = compile_graph(g, cfg=RTL_EXACT_CFG)
    with pytest.raises(IndexError):
        cg.execute(_backend(dram_mb=16), {"idx": np.array([[0, 1], [2, 9]], dtype=np.uint32)})


# ---------------------------------------------------------------------------
# Static bank-conflict check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prog",
    [
        pytest.param([], id="empty"),
        pytest.param([dma_load(0, 0, 64, slot=0)], id="missing-halt"),
        pytest.param([loop(1, 2), halt()], id="forward-loop"),
        pytest.param([dma_load(0, 0, 0, slot=0), *[loop(0, 2)] * 5, halt()], id="five-nested"),
    ],
)
def test_bank_check_rejects_malformed_program(prog) -> None:
    assert not verify_zero_bank_conflicts(prog, RTL_EXACT_CFG).verified


# ---------------------------------------------------------------------------
# Compiled config versus backend config
# ---------------------------------------------------------------------------

NEG_INPUT = {"x": np.ones((1, 8), np.float32)}


def _neg_graph() -> IRGraph:
    g = IRGraph("neg")
    g.mark_output(g.alu("neg", g.input("x", (1, 8), "bf16")))
    return g


@pytest.mark.parametrize(
    ("compiled", "backend", "field"),
    [
        (RTL_EXACT_CFG, EDGE_LPDDR5X_CFG, "sram_kb"),
        (EDGE_LPDDR5X_CFG, RTL_EXACT_CFG, "sram_kb"),
        (RTL_EXACT_CFG, KINTEX7_480T_CFG, "vec_lanes"),
        (RTL_EXACT_CFG, replace(RTL_EXACT_CFG, timing="ideal"), "timing"),
    ],
    ids=["rtl-on-edge", "edge-on-rtl", "rtl-on-kintex7", "timing-only"],
)
def test_execute_rejects_backend_with_other_cfg(compiled, backend, field: str) -> None:
    cg = compile_graph(_neg_graph(), cfg=compiled)
    with pytest.raises(ValueError) as info:
        cg.execute(_backend(backend), NEG_INPUT)
    msg = str(info.value)
    assert f"Backend config {backend.name!r}" in msg
    assert f"compiled config {compiled.name!r}" in msg
    assert field in msg


def test_execute_ignores_cfg_name() -> None:
    cg = compile_graph(_neg_graph(), cfg=RTL_EXACT_CFG)
    outs, _ = cg.execute(_backend(replace(RTL_EXACT_CFG, name="my-rtl")), NEG_INPUT)
    assert np.array_equal(next(iter(outs.values())), -NEG_INPUT["x"])


# ---------------------------------------------------------------------------
# A real SmolLM-135M layer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smollm_layer0() -> dict:
    """Layer 0 weights of SmolLM-135M and an FP32 NumPy reference output."""
    store = SafetensorsStore.open(resolve_model_path(SMOLLM))
    p = "model.layers.0."
    w = {
        "n1": store.load(p + "input_layernorm.weight"),
        "n2": store.load(p + "post_attention_layernorm.weight"),
    }
    for name in ("q", "k", "v", "o"):
        w[f"w{name}"] = store.load(p + f"self_attn.{name}_proj.weight")
    for name, short in (("gate", "g"), ("up", "u"), ("down", "d")):
        w[f"w{short}"] = store.load(p + f"mlp.{name}_proj.weight")
    tokens = [1, 504, 198, 281]
    x = store.load("model.embed_tokens.weight")[tokens][None, :, :].astype(np.float32)

    hidden, n_q, n_kv, head_dim, seq = 576, 9, 3, 64, 4

    def rms(a, weight):
        return a / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-5) * weight

    def heads(a, n):
        return a.reshape(1, seq, n, head_dim).transpose(0, 2, 1, 3)

    h1 = rms(x, w["n1"])
    q = heads(h1 @ w["wq"].T, n_q)
    k = np.repeat(heads(h1 @ w["wk"].T, n_kv), n_q // n_kv, axis=1)
    v = np.repeat(heads(h1 @ w["wv"].T, n_kv), n_q // n_kv, axis=1)
    scores = (q @ np.swapaxes(k, -1, -2)) / math.sqrt(head_dim) + _causal_mask((1, 1, 4, 4))
    attn = (_softmax(scores) @ v).transpose(0, 2, 1, 3).reshape(1, seq, hidden) @ w["wo"].T
    res1 = x + attn
    h2 = rms(res1, w["n2"])
    ref = res1 + swiglu(h2, w["wg"], w["wu"], w["wd"])
    return {"w": w, "x": x, "ref": ref, "dims": (hidden, n_q, n_kv, head_dim, seq)}


@pytest.mark.hf(SMOLLM)
@pytest.mark.parametrize(
    ("fmt", "overrides", "min_cos"),
    [
        pytest.param("mx8", None, 0.999, id="mx8"),
        pytest.param("mx4", {"wo": "mx8", "wd": "mx8"}, 0.99, id="mx4-with-mx8-wo-wd"),
        pytest.param("mx4", None, 0.985, id="mx4"),
    ],
)
def test_smollm_layer0_matches_numpy(smollm_layer0: dict, fmt, overrides, min_cos) -> None:
    w, xin = smollm_layer0["w"], smollm_layer0["x"]
    hidden, n_q, n_kv, head_dim, seq = smollm_layer0["dims"]
    g = IRGraph(f"smollm_layer0_{fmt}")
    x = g.input("x", xin.shape, "bf16")
    x1 = g.rmsnorm(x, g.const("n1", w["n1"], "fp32"), eps=1e-5, out_dtype="bf16")

    def heads(name: str, n: int):
        proj = g.linear(x1, g.weight(name, w[name], fmt))
        return g.permute(g.view(proj, (1, seq, n, head_dim)), (0, 2, 1, 3))

    q, k, v = heads("wq", n_q), heads("wk", n_kv), heads("wv", n_kv)
    attn = g.sdpa(q, k, v, is_causal=True, out_dtype="bf16")
    attn = g.view(g.permute(attn, (0, 2, 1, 3)), (1, seq, hidden))
    r1 = g.alu("add", x, g.linear(attn, g.weight("wo", w["wo"], fmt)), out_dtype="bf16")
    x2 = g.rmsnorm(r1, g.const("n2", w["n2"], "fp32"), eps=1e-5, out_dtype="bf16")
    mlp_weights = [g.weight(name, w[name], fmt) for name in ("wg", "wu", "wd")]
    mlp = g.swiglu(x2, *mlp_weights, fmt=fmt)
    out = g.alu("add", r1, mlp, out_dtype="fp32")
    g.mark_output(out)
    cg = compile_graph(g, cfg=RTL_EXACT_CFG, fmt_overrides=overrides)
    assert cg.bank_proof.verified
    assert cg.bank_proof.conflicts == 0
    outs, res = cg.execute(_backend(dram_mb=32), {"x": xin})
    assert res.bank_conflicts == 0
    assert res.overlap_cycles > 0
    assert cosine(outs[out], smollm_layer0["ref"]) > min_cos
