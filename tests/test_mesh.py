"""Tensor-parallel compiler (compile_mesh) and the multi-tile simulator backend."""

from __future__ import annotations

import numpy as np
import pytest

from helpers import SMOLLM, cosine, swiglu
from velta import (
    EDGE_LPDDR5X_CFG,
    KINTEX7_480T_CFG,
    RTL_EXACT_CFG,
    IRGraph,
    SimBackend,
    SimMeshBackend,
    TileConfig,
    VerilatorMeshBackend,
    compile_mesh,
)
from velta.weights import SafetensorsStore, resolve_model_path

HIDDEN = 576


def _random_block_weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(135)

    def normal(shape):
        return (rng.standard_normal(shape) * 0.04).astype(np.float32)

    return {
        "in_norm": np.ones((HIDDEN,), np.float32),
        "post_norm": np.ones((HIDDEN,), np.float32),
        "wq": normal((512, HIDDEN)),
        "wk": normal((256, HIDDEN)),
        "wv": normal((256, HIDDEN)),
        "wo": normal((HIDDEN, 512)),
        "wg": normal((1536, HIDDEN)),
        "wu": normal((1536, HIDDEN)),
        "wd": normal((HIDDEN, 1536)),
    }


def _smollm_block_weights() -> dict[str, np.ndarray]:
    """SmolLM-135M layer 0, cut to 8 query heads and 4 KV heads so every split divides."""
    store = SafetensorsStore.open(resolve_model_path(SMOLLM))
    l0, l1 = "model.layers.0.", "model.layers.1."
    wk = [store.load(l0 + "self_attn.k_proj.weight"), store.load(l1 + "self_attn.k_proj.weight")]
    wv = [store.load(l0 + "self_attn.v_proj.weight"), store.load(l1 + "self_attn.v_proj.weight")]
    return {
        "in_norm": store.load(l0 + "input_layernorm.weight"),
        "post_norm": store.load(l0 + "post_attention_layernorm.weight"),
        "wq": store.load(l0 + "self_attn.q_proj.weight")[:512, :],
        "wk": np.concatenate([wk[0], wk[1][:64, :]], axis=0),
        "wv": np.concatenate([wv[0], wv[1][:64, :]], axis=0),
        "wo": store.load(l0 + "self_attn.o_proj.weight")[:, :512],
        "wg": store.load(l0 + "mlp.gate_proj.weight"),
        "wu": store.load(l0 + "mlp.up_proj.weight"),
        "wd": store.load(l0 + "mlp.down_proj.weight"),
    }


@pytest.fixture(
    scope="module",
    params=["random", pytest.param("smollm", marks=pytest.mark.hf(SMOLLM))],
)
def block_weights(request) -> dict[str, np.ndarray]:
    if request.param == "smollm":
        return _smollm_block_weights()
    return _random_block_weights()


def _rope_tables(seq: int, head_dim: int, theta: float = 10000.0):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    angles = np.arange(seq, dtype=np.float32)[:, None] * inv[None, :]
    cos = np.cos(angles).reshape(1, seq, head_dim // 2).astype(np.float32)
    sin = np.sin(angles).reshape(1, seq, head_dim // 2).astype(np.float32)
    return cos, sin


def build_swiglu_graph(w: dict[str, np.ndarray], fmt: str):
    g = IRGraph(f"smollm_swiglu_{fmt}")
    x = g.input("x", (1, HIDDEN), "bf16")
    wg = g.weight("wg", w["wg"], fmt)
    wu = g.weight("wu", w["wu"], fmt)
    wd = g.weight("wd", w["wd"], fmt)
    y = g.swiglu(x, wg, wu, wd, fmt=fmt, out_dtype="bf16")
    g.mark_output(y)
    return g, y, {"wg": "col", "wu": "col", "wd": "row"}


def build_transformer_block(w: dict[str, np.ndarray], seq: int, fmt: str):
    n_heads, n_kv, head_dim = 8, 4, 64
    g = IRGraph(f"smollm_block_{fmt}_s{seq}")
    x = g.input("x", (seq, HIDDEN), "bf16")
    cos_t, sin_t = _rope_tables(seq, head_dim)
    cos = g.const("rope_cos", cos_t, "fp32")
    sin = g.const("rope_sin", sin_t, "fp32")
    h1 = g.rmsnorm(x, g.const("in_norm", w["in_norm"], "fp32"), eps=1e-5, out_dtype="bf16")

    def heads(name: str, n: int):
        proj = g.linear(h1, g.weight(name, w[name], fmt), fmt=fmt, out_dtype="bf16")
        return g.permute(g.view(proj, (seq, n, head_dim)), (1, 0, 2))

    q = g.rope(heads("wq", n_heads), cos, sin, out_dtype="bf16")
    k = g.rope(heads("wk", n_kv), cos, sin, out_dtype="bf16")
    v = heads("wv", n_kv)
    attn = g.sdpa(q, k, v, is_causal=True, out_dtype="bf16")
    attn = g.view(g.permute(attn, (1, 0, 2)), (seq, n_heads * head_dim))
    wo = g.weight("wo", w["wo"], fmt)
    x1 = g.alu("add", x, g.linear(attn, wo, fmt=fmt, out_dtype="bf16"), out_dtype="bf16")
    h2 = g.rmsnorm(x1, g.const("post_norm", w["post_norm"], "fp32"), eps=1e-5, out_dtype="bf16")
    mlp_weights = [g.weight(name, w[name], fmt) for name in ("wg", "wu", "wd")]
    mlp = g.swiglu(h2, *mlp_weights, fmt=fmt, out_dtype="bf16")
    y = g.alu("add", x1, mlp, out_dtype="bf16")
    g.mark_output(y)
    shard = {
        "wq": "col", "wk": "col", "wv": "col", "wo": "row",
        "wg": "col", "wu": "col", "wd": "row",
    }
    return g, y, shard


# ---------------------------------------------------------------------------
# SwiGLU MLP on 1, 2, and 4 tiles
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def swiglu_input() -> np.ndarray:
    return (np.random.default_rng(7).standard_normal((1, HIDDEN)) * 0.5).astype(np.float32)


@pytest.mark.parametrize("fmt", ["mx8", "mx4"])
def test_swiglu_one_tile_mesh_matches_single_backend(block_weights, swiglu_input, fmt) -> None:
    g, y, shard = build_swiglu_graph(block_weights, fmt)
    cm = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    assert cm.bank_proof_verified
    assert cm.num_allreduces == 0
    single, single_res = cm.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": swiglu_input})
    mesh_be = SimMeshBackend(1, dram_mb=16, cfg=RTL_EXACT_CFG)
    mesh, mesh_res = cm.execute(mesh_be, {"x": swiglu_input})
    assert np.array_equal(single[y].view(np.uint32), mesh[y].view(np.uint32))
    assert single_res.bank_conflicts == 0
    assert mesh_res.bank_conflicts == 0


@pytest.mark.parametrize("n_tiles", [2, 4])
@pytest.mark.parametrize(
    ("fmt", "min_fp32_cos"), [("mx8", 0.999), ("mx4", 0.97)], ids=["mx8", "mx4"]
)
def test_swiglu_tensor_parallel(block_weights, swiglu_input, fmt, min_fp32_cos, n_tiles) -> None:
    w, x_in = block_weights, swiglu_input
    y_fp32 = swiglu(x_in, w["wg"], w["wu"], w["wd"])
    g, y, shard = build_swiglu_graph(w, fmt)
    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    o1, r1 = one.execute(SimBackend(dram_mb=16, cfg=RTL_EXACT_CFG), {"x": x_in})

    cm = compile_mesh(g, n_tiles, shard, cfg=RTL_EXACT_CFG)
    assert cm.bank_proof_verified
    assert cm.num_allreduces == 1
    assert cm.n_tiles == n_tiles
    om, rm = cm.execute(SimMeshBackend(n_tiles, dram_mb=16, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert rm.tag == f"[sim-mesh-{n_tiles}x]"
    assert rm.bank_conflicts == 0
    assert rm.noc_cycles == HIDDEN * (4 * n_tiles - 1) + 1
    assert rm.cycles < r1.cycles
    assert cosine(o1[y], om[y]) > 0.9999
    assert cosine(y_fp32, om[y]) > min_fp32_cos


# ---------------------------------------------------------------------------
# Transformer block on 2 and 4 tiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tiles", [2, 4])
def test_transformer_block_tensor_parallel(block_weights, n_tiles) -> None:
    seq = 4
    x_in = (np.random.default_rng(19).standard_normal((seq, HIDDEN)) * 0.4).astype(np.float32)
    g, y, shard = build_transformer_block(block_weights, seq=seq, fmt="mx4")
    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    assert one.bank_proof_verified
    assert one.num_allreduces == 0
    o1, r1 = one.execute(SimBackend(dram_mb=32, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert r1.bank_conflicts == 0

    cm = compile_mesh(g, n_tiles, shard, cfg=RTL_EXACT_CFG)
    assert cm.bank_proof_verified
    assert cm.num_allreduces == 2
    assert len(cm.stages) == 3
    om, rm = cm.execute(SimMeshBackend(n_tiles, dram_mb=32, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert rm.tag == f"[sim-mesh-{n_tiles}x]"
    assert rm.bank_conflicts == 0
    assert rm.noc_cycles == 2 * (seq * HIDDEN * (4 * n_tiles - 1) + 1)
    assert rm.cycles < r1.cycles
    assert cosine(o1[y], om[y]) > 0.9995


# ---------------------------------------------------------------------------
# Bias, format overrides, and gather
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_tiles", [2, 4])
def test_row_sharded_bias_with_fmt_override(n_tiles: int) -> None:
    rng = np.random.default_rng(31)
    w1_a = (rng.standard_normal((128, 64)) * 0.2).astype(np.float32)
    b1_a = (rng.standard_normal((128,)) * 0.3).astype(np.float32)
    w2_a = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    b2_a = (rng.standard_normal((64,)) * 0.5).astype(np.float32)
    x_in = (rng.standard_normal((2, 64)) * 0.5).astype(np.float32)

    g = IRGraph("mlp_bias")
    x = g.input("x", (2, 64), "bf16")
    w1, b1 = g.weight("w1", w1_a, "mx8"), g.const("b1", b1_a, "fp32")
    w2, b2 = g.weight("w2", w2_a, "mx8"), g.const("b2", b2_a, "fp32")
    h = g.silu(g.linear(x, w1, bias=b1, fmt="mx8", out_dtype="bf16"), out_dtype="bf16")
    y = g.linear(h, w2, bias=b2, fmt="mx8", out_dtype="bf16")
    g.mark_output(y)
    shard = {"w1": "col", "w2": "row"}
    overrides = {"w2": "bf16"}

    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG, fmt_overrides=overrides)
    o1, _ = one.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    cm = compile_mesh(g, n_tiles, shard, cfg=RTL_EXACT_CFG, fmt_overrides=overrides)
    assert cm.bank_proof_verified
    assert cm.num_allreduces == 1
    # Only tile 0 adds the bias of a row-sharded linear.
    assert len(cm.stages[0].insts[0]) > len(cm.stages[0].insts[1])
    om, rm = cm.execute(SimMeshBackend(n_tiles, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert rm.bank_conflicts == 0
    assert cosine(o1[y], om[y]) > 0.9999
    assert float(np.max(np.abs(o1[y] - om[y]))) < 0.05


@pytest.fixture(scope="module")
def two_layer_weights():
    rng = np.random.default_rng(2026)
    w1 = (rng.standard_normal((128, 64)) * 0.2).astype(np.float32)
    w2 = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal((64,)) * 0.4).astype(np.float32)
    return w1, w2, b2


def test_fused_bias_fmt_overrides_match_across_tiles(two_layer_weights) -> None:
    # An override keyed on the bias output must not change tile 1's weight format.
    # An override keyed on the linear output wins over one keyed on the weight, on
    # every tile.
    w1_a, w2_a, b2_a = two_layer_weights
    g = IRGraph("bias_ovr")
    x = g.input("x", (2, 64), "bf16")
    h = g.linear(x, g.weight("w1", w1_a, "mx8"), fmt="mx8", out_dtype="bf16")
    w2 = g.weight("w2", w2_a, "mx8")
    lin = g.linear(h, w2, fmt="mx8", out_dtype="bf16", name="lin_w2")
    y = g.alu("add", lin, g.const("b2", b2_a, "fp32"), out_dtype="bf16", name="bias_out")
    g.mark_output(y)
    overrides = {"lin_w2": "mx4", "w2": "bf16", "bias_out": "bf16"}
    shard = {"w1": "col", "w2": "row"}
    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG, fmt_overrides=overrides)
    two = compile_mesh(g, 2, shard, cfg=RTL_EXACT_CFG, fmt_overrides=overrides)

    bf16_size = 64 * 64 * 2
    mx4_size = 64 * 2 * 17

    def w2_blob_sizes(tile: int) -> list[int]:
        sizes = [len(blob) for _, blob in two.static_writes[tile]]
        return [size for size in sizes if size in (bf16_size, mx4_size)]

    assert w2_blob_sizes(0) == [mx4_size]
    assert w2_blob_sizes(1) == [mx4_size]
    x_in = (np.random.default_rng(1).standard_normal((2, 64)) * 0.5).astype(np.float32)
    o1, _ = one.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    o2, _ = two.execute(SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert cosine(o1[y], o2[y]) > 0.9999


def test_1d_input_with_2d_bias_on_two_tiles(two_layer_weights) -> None:
    # Input (64,) with a (1, 64) bias broadcasts to (1, 64); the bias must not be
    # fused into every tile.
    w1_a, w2_a, b2_a = two_layer_weights
    g = IRGraph("bias_1d_bcast")
    x = g.input("x", (64,), "bf16")
    h = g.linear(x, g.weight("w1", w1_a, "bf16"), fmt="bf16", out_dtype="bf16")
    bias = g.const("b2_2d", b2_a.reshape(1, 64), "fp32")
    y = g.linear(h, g.weight("w2", w2_a, "bf16"), bias=bias, fmt="bf16", out_dtype="bf16")
    g.mark_output(y)
    shard = {"w1": "col", "w2": "row"}
    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    two = compile_mesh(g, 2, shard, cfg=RTL_EXACT_CFG)
    x_in = (np.random.default_rng(2).standard_normal((64,)) * 0.5).astype(np.float32)
    o1, _ = one.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    o2, _ = two.execute(SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG), {"x": x_in})
    assert o2[y].shape == (1, 64)
    assert cosine(o1[y], o2[y]) > 0.9999


@pytest.fixture(scope="module")
def gather_mesh(two_layer_weights):
    """Embedding gather through a viewed u32 input, then a col/row split MLP."""
    w1_a, w2_a, _ = two_layer_weights
    table = (np.random.default_rng(3).standard_normal((16, 64)) * 0.3).astype(np.float32)
    g = IRGraph("mesh_gather")
    idx = g.input("idx", (1, 2), "u32")
    emb = g.gather(g.weight("emb", table, "bf16"), g.view(idx, (2,)))
    h = g.linear(emb, g.weight("w1", w1_a, "bf16"), fmt="bf16")
    y = g.linear(h, g.weight("w2", w2_a, "bf16"), fmt="bf16")
    g.mark_output(y)
    shard = {"w1": "col", "w2": "row"}
    one = compile_mesh(g, 1, shard, cfg=RTL_EXACT_CFG)
    two = compile_mesh(g, 2, shard, cfg=RTL_EXACT_CFG)
    return one, two, y


@pytest.mark.parametrize(
    ("idx", "exc"),
    [
        pytest.param(np.array([[0, 16]], np.int64), IndexError, id="past-table-end"),
        pytest.param(np.array([[-1, 2]], np.int64), IndexError, id="negative"),
        pytest.param(np.array([[0.0, 1.0]], np.float32), TypeError, id="float"),
        pytest.param(np.array([[True, False]], np.bool_), TypeError, id="bool"),
    ],
)
def test_mesh_gather_checks_indices(gather_mesh, idx, exc) -> None:
    one, two, y = gather_mesh
    mesh_be = SimMeshBackend(2, dram_mb=8, cfg=RTL_EXACT_CFG)
    with pytest.raises(exc):
        two.execute(mesh_be, {"idx": idx})
    # The rejected call must leave the backend usable: a valid run on it still
    # matches the one-tile result.
    good = np.array([[3, 11]], np.int64)
    o1, _ = one.execute(SimBackend(dram_mb=8, cfg=RTL_EXACT_CFG), {"idx": good})
    o2, _ = two.execute(mesh_be, {"idx": good})
    assert cosine(o1[y], o2[y]) > 0.9999


# ---------------------------------------------------------------------------
# Config checks
# ---------------------------------------------------------------------------

FOUR_BANK_CFG = TileConfig(sram_kb=RTL_EXACT_CFG.sram_kb, sram_banks=4)


@pytest.fixture(scope="module")
def two_linear_graph(two_layer_weights) -> IRGraph:
    w1_a, w2_a, _ = two_layer_weights
    g = IRGraph("cfg_chk")
    x = g.input("x", (1, 64), "bf16")
    h = g.linear(x, g.weight("w1", w1_a, "mx8"), fmt="mx8")
    g.mark_output(g.linear(h, g.weight("w2", w2_a, "mx8"), fmt="mx8"))
    return g


@pytest.mark.parametrize(
    ("n_tiles", "make_backend"),
    [
        pytest.param(
            2, lambda: SimMeshBackend(2, dram_mb=8, cfg=EDGE_LPDDR5X_CFG), id="2x-sram-size"
        ),
        pytest.param(
            2, lambda: SimMeshBackend(2, dram_mb=8, cfg=FOUR_BANK_CFG), id="2x-bank-count"
        ),
        pytest.param(1, lambda: SimBackend(dram_mb=8, cfg=EDGE_LPDDR5X_CFG), id="1x-sram-size"),
        pytest.param(
            2, lambda: SimMeshBackend(2, dram_mb=8, cfg=KINTEX7_480T_CFG), id="2x-timing"
        ),
        pytest.param(1, lambda: SimBackend(dram_mb=8, cfg=KINTEX7_480T_CFG), id="1x-timing"),
    ],
)
def test_execute_rejects_backend_with_other_cfg(two_linear_graph, n_tiles, make_backend):
    shard = {"w1": "col", "w2": "row"} if n_tiles > 1 else {}
    cm = compile_mesh(two_linear_graph, n_tiles, shard, cfg=RTL_EXACT_CFG)
    with pytest.raises(ValueError):
        cm.execute(make_backend(), {"x": np.zeros((1, 64), np.float32)})


@pytest.mark.parametrize("cfg", [EDGE_LPDDR5X_CFG, FOUR_BANK_CFG], ids=["sram-size", "bank-count"])
def test_verilator_mesh_requires_rtl_sram_layout(cfg) -> None:
    with pytest.raises(ValueError):
        VerilatorMeshBackend("/bin/sh", n_tiles=2, cfg=cfg)


@pytest.mark.parametrize("bad", [True, False, 2.0, "2"], ids=repr)
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda g, n: compile_mesh(g, n, {}), id="compile_mesh"),
        pytest.param(lambda g, n: SimMeshBackend(n_tiles=n), id="SimMeshBackend"),
        pytest.param(
            lambda g, n: VerilatorMeshBackend("/bin/sh", n_tiles=n), id="VerilatorMeshBackend"
        ),
    ],
)
def test_n_tiles_must_be_an_int(two_linear_graph, make, bad) -> None:
    with pytest.raises(ValueError):
        make(two_linear_graph, bad)


@pytest.mark.parametrize("bad", [True, False, 8.0], ids=repr)
def test_dram_mb_must_be_an_int(bad) -> None:
    with pytest.raises(ValueError):
        SimMeshBackend(n_tiles=2, dram_mb=bad)


# ---------------------------------------------------------------------------
# Graphs that cannot be split
# ---------------------------------------------------------------------------

W_OK = (np.random.default_rng(5).standard_normal((64, 64)) * 0.1).astype(np.float32)


def _single_linear(name: str = "single", w: np.ndarray = W_OK, rows: int = 1):
    g = IRGraph(name)
    x = g.input("x", (rows, 64), "bf16")
    return g, g.linear(x, g.weight("w", w, "bf16"), fmt="bf16")


def _single_linear_graph(**kwargs) -> IRGraph:
    g, y = _single_linear(**kwargs)
    g.mark_output(y)
    return g


def _two_linears_graph(fmt: str = "bf16", w: np.ndarray = W_OK, out_dtype=None) -> IRGraph:
    g = IRGraph("two_linears")
    x = g.input("x", (1, 64), "bf16")
    h = g.linear(x, g.weight("w1", w, fmt), fmt=fmt)
    kwargs = {"out_dtype": out_dtype} if out_dtype else {}
    g.mark_output(g.linear(h, g.weight("w2", w, fmt), fmt=fmt, **kwargs))
    return g


def _reduce_after_linear() -> IRGraph:
    g, y = _single_linear()
    g.mark_output(g.rmsnorm(y))
    return g


def _slice_after_linear() -> IRGraph:
    g, y = _single_linear()
    g.mark_output(g.slice(y, 1, 0, 32))
    return g


def _cat_after_linear() -> IRGraph:
    g, y = _single_linear()
    g.mark_output(g.cat([y, y], axis=1))
    return g


def _view_merging_rows() -> IRGraph:
    g, y = _single_linear(rows=2)
    g.mark_output(g.view(y, (1, 128)))
    return g


def _stateful() -> IRGraph:
    g = IRGraph("state")
    x = g.input("x", (1, 64), "bf16")
    state = g.state("s", np.zeros((1, 64), np.float32), "bf16")
    y = g.alu("add", x, state, out_dtype="bf16")
    g.update_state(state, y)
    g.mark_output(y)
    return g


ZEROS_62 = np.zeros((62, 64), np.float32)
ZEROS_64 = np.zeros((64, 64), np.float32)


@pytest.mark.parametrize(
    ("build", "n_tiles", "shard", "match"),
    [
        pytest.param(
            _single_linear_graph, 3, {"w": "col"}, r"n_tiles=3, outputs=1, states=0",
            id="three-tiles",
        ),
        pytest.param(
            _single_linear_graph, 2, {"missing": "col"}, r"shard spec \('missing'",
            id="unknown-weight",
        ),
        pytest.param(
            _single_linear_graph, 2, {"w": "diag"}, r"shard spec \('w': 'diag'\)",
            id="unknown-mode",
        ),
        pytest.param(
            lambda: _single_linear_graph(w=ZEROS_62), 4, {"w": "col"},
            r"shape \(62, 64\) invalid for 'col' shard on 4 tiles",
            id="62-rows-on-4-tiles",
        ),
        pytest.param(
            lambda: _two_linears_graph(fmt="mx4", w=ZEROS_64), 4, {"w1": "col", "w2": "row"},
            r"row-sharded linear 'w2' \(sx=1, fmt=mx4, K_shard=16\)",
            id="mx4-row-shard-k-16",
        ),
        pytest.param(
            _reduce_after_linear, 2, {"w": "col"}, r"Cannot reduce\('sum'\) across sharded axis",
            id="reduce-over-sharded-axis",
        ),
        pytest.param(
            _slice_after_linear, 2, {"w": "col"}, r"Cannot slice along sharded axis",
            id="slice-over-sharded-axis",
        ),
        pytest.param(
            _cat_after_linear, 2, {"w": "col"}, r"Invalid cat along axis 1",
            id="cat-over-sharded-axis",
        ),
        pytest.param(
            _view_merging_rows, 2, {"w": "col"}, r"breaks sharding on axis 1",
            id="view-merges-sharded-axis",
        ),
        pytest.param(
            _single_linear_graph, 2, {"w": "row"}, r"row-sharded linear 'w' \(sx=None",
            id="row-shard-unsharded-input",
        ),
        pytest.param(
            lambda: _two_linears_graph(out_dtype="fp32"), 2, {"w1": "col", "w2": "row"},
            r"AllReduce tensor .* incompatible with BF16 Ring NoC",
            id="row-shard-fp32-output",
        ),
        pytest.param(
            _two_linears_graph, 2, {"w1": "col", "w2": "col"}, r"requires replicated input",
            id="col-after-col",
        ),
        pytest.param(
            _stateful, 2, {}, r"n_tiles=2, outputs=1, states=1", id="stateful-graph",
        ),
    ],
)
def test_compile_mesh_rejects_unsplittable_graph(build, n_tiles, shard, match) -> None:
    graph = build()
    with pytest.raises(ValueError, match=match):
        compile_mesh(graph, n_tiles, shard)
