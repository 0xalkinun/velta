"""MX4, MX8, and BF16 quantization: sizes, rounding, packing, and edge values."""

from __future__ import annotations

import numpy as np
import pytest

from helpers import SMOLLM, cosine
from velta.quant import (
    BITS_PER_ELEM, BLOCK_BYTES, FORMATS, FP4_E2M1_LUT, GROUP_SIZE, bf16_bytes_to_f32, bf16_round, bf16_u16_to_f32,
    dequantize, f32_to_bf16_bytes, f32_to_bf16_u16, gptq_mx4, pack_blocks, quantize, row_bytes, tensor_nbytes,
    unpack_blocks,
)
from velta.weights import SafetensorsStore, resolve_model_path


def test_format_constants() -> None:
    assert FORMATS == ("mx4", "mx8", "bf16")
    assert BITS_PER_ELEM == {"mx4": 4.25, "mx8": 8.25, "bf16": 16.0}
    assert BLOCK_BYTES == {"mx4": 17, "mx8": 33, "bf16": 64}


def test_row_and_tensor_byte_sizes() -> None:
    assert row_bytes(64, "mx4") == 34
    assert row_bytes(64, "mx8") == 66
    assert row_bytes(64, "bf16") == 128
    assert tensor_nbytes((8, 64), "mx4") == 8 * 34
    assert tensor_nbytes((8, 64), "mx8") == 8 * 66
    assert tensor_nbytes((8, 63), "bf16") == 8 * 126


@pytest.mark.parametrize("fmt", ["int4", "int8", "fp8", "q4_0"])
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda fmt: quantize(np.zeros((4, 32), np.float32), fmt), id="quantize"),
        pytest.param(lambda fmt: row_bytes(32, fmt), id="row_bytes"),
        pytest.param(lambda fmt: tensor_nbytes((4, 32), fmt), id="tensor_nbytes"),
        pytest.param(lambda fmt: unpack_blocks(b"\x00" * 128, fmt, (4, 32)), id="unpack_blocks"),
    ],
)
def test_unsupported_formats_rejected(call, fmt: str) -> None:
    with pytest.raises(ValueError):
        call(fmt)


def test_bf16_rounds_ties_to_even_and_keeps_special_values() -> None:
    tie_u32 = np.array([0x3F808000, 0x3F818000, 0x80000000, 0x7F800000, 0x7FC00001], dtype=np.uint32)
    bits = f32_to_bf16_u16(tie_u32.view(np.float32))
    assert bits.tolist() == [0x3F80, 0x3F82, 0x8000, 0x7F80, 0x7FC0]
    assert np.array_equal(bf16_u16_to_f32(bits[:4]), bf16_round(tie_u32[:4].view(np.float32)))


def test_bf16_bytes_round_trip_ignores_trailing_bytes() -> None:
    raw = f32_to_bf16_bytes(np.array([1.5, -2.25, 0.0, 3.0], dtype=np.float32))
    assert np.allclose(bf16_bytes_to_f32(raw + b"\xFF" * 10, (4,)), [1.5, -2.25, 0.0, 3.0])


def test_mx4_represents_the_fp4_grid_exactly() -> None:
    grid = np.tile(FP4_E2M1_LUT, 2).reshape(1, GROUP_SIZE)
    assert np.allclose(dequantize(quantize(grid, "mx4")), grid, atol=0.0)


@pytest.mark.parametrize(("fmt", "min_cos"), [("mx4", 0.98), ("mx8", 0.9999), ("bf16", 0.99999)])
def test_pack_unpack_round_trip(fmt: str, min_cos: float) -> None:
    w = np.random.default_rng(7).standard_normal((16, 128)).astype(np.float32) * 0.1
    qt = quantize(w, fmt)
    assert qt.nbytes == tensor_nbytes(w.shape, fmt)
    assert 8 * qt.nbytes == BITS_PER_ELEM[fmt] * w.size
    packed = pack_blocks(qt)
    assert len(packed) == qt.nbytes
    # Padding after the packed tensor must be ignored.
    dq = dequantize(unpack_blocks(packed + b"\xAA" * 64, fmt, w.shape))
    assert np.array_equal(dq, dequantize(qt))
    assert cosine(w, dq) > min_cos
    with pytest.raises(ValueError):
        unpack_blocks(packed[:-1], fmt, w.shape)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("value", [0.0, 1e-44, -1e-44, 1e38, 3.3e38])
def test_extreme_values_stay_finite_without_warnings(value: float, fmt: str) -> None:
    x = np.full((2, 32), value, dtype=np.float32)
    assert np.all(np.isfinite(dequantize(quantize(x, fmt))))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("fmt", ["mx4", "mx8"])
def test_largest_float32_stays_finite_in_mx_formats(fmt: str) -> None:
    x = np.full((2, 32), 3.4e38, dtype=np.float32)
    assert np.all(np.isfinite(dequantize(quantize(x, fmt))))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("value", "fmt"), [(np.nan, "mx4"), (np.inf, "mx8")])
def test_non_finite_values_rejected(value: float, fmt: str) -> None:
    with pytest.raises(ValueError):
        quantize(np.array([value] * 32, dtype=np.float32), fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_empty_tensor_packs_to_no_bytes(fmt: str) -> None:
    raw = pack_blocks(quantize(np.zeros((0, 32), dtype=np.float32), fmt))
    assert raw == b""
    assert unpack_blocks(raw, fmt, (0, 32)).shape == (0, 32)


@pytest.mark.parametrize("fmt", FORMATS)
def test_scalar_input_rejected(fmt: str) -> None:
    with pytest.raises(ValueError):
        quantize(np.array(1.0, dtype=np.float32), fmt)


@pytest.mark.hf(SMOLLM)
@pytest.mark.parametrize(("fmt", "min_cos"), [("mx4", 0.985), ("mx8", 0.9999)])
def test_real_smollm_weights_quantize_accurately(fmt: str, min_cos: float) -> None:
    store = SafetensorsStore.open(resolve_model_path(SMOLLM))
    real_w = store.load("model.layers.0.mlp.gate_proj.weight")[:64, :256]
    x = np.random.default_rng(7).standard_normal((4, 256)).astype(np.float32)
    ref = bf16_round(x) @ real_w.T
    dq = dequantize(quantize(real_w, fmt))
    assert cosine(real_w, dq) > min_cos
    assert cosine(ref, bf16_round(x) @ dq.T) > min_cos


def test_gptq_mx4_beats_round_to_nearest_on_the_mx4_grid() -> None:
    rng = np.random.default_rng(7)
    w = rng.standard_normal((16, 64)).astype(np.float32)
    x = rng.standard_normal((256, 64)) @ rng.standard_normal((64, 64))  # correlated inputs
    h = x.T @ x / len(x)
    q, rtn = gptq_mx4(w, h), dequantize(quantize(w, "mx4"))
    err = [float(np.sum(((w - v) @ x.T) ** 2)) for v in (q, rtn)]
    assert err[0] <= 0.8 * err[1]
    assert np.array_equal(dequantize(quantize(q, "mx4")), q)
    assert np.array_equal(gptq_mx4(w, np.eye(64)), rtn)  # uncorrelated inputs: GPTQ is round-to-nearest
