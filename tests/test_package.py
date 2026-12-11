"""Package metadata, public exports, and docs that must match the code."""

from __future__ import annotations

from inspect import signature
from pathlib import Path

import pytest

import velta

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_version() -> None:
    assert velta.__version__ == "0.2.0"
    assert velta.ISA_VERSION == "v0.2"


@pytest.mark.parametrize("name", ["isa", "quant", "sim", "weights", "runtime", "native"])
def test_submodule_is_exported(name: str) -> None:
    assert hasattr(velta, name)


def test_kernel_is_the_decorator() -> None:
    # The module that defines it has another name, so the two cannot shadow each other.
    assert velta.kernel is velta.dsl.kernel
    assert velta.dsl.KernelBuilder is velta.KernelBuilder


def test_pyproject_matches_package() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{velta.__version__}"' in pyproject
    assert "[project.scripts]" in pyproject
    assert 'velta = "velta.__main__:main"' in pyproject


def test_isa_doc_names_current_version() -> None:
    isa_doc = (REPO_ROOT / "docs" / "isa.md").read_text(encoding="utf-8")
    assert f'ISA_VERSION = "{velta.ISA_VERSION}"' in isa_doc


def test_tile_config_defaults_are_rtl_exact_cfg() -> None:
    assert velta.TileConfig() == velta.RTL_EXACT_CFG


CFG_ENTRY_POINTS = [
    velta.TileSim, velta.SimBackend, velta.NativeBackend, velta.VerilatorAXIBackend,
    velta.FPGAMmioBackend, velta.SimMeshBackend, velta.VerilatorMeshBackend,
    velta.compile_graph, velta.compile_mesh, velta.KernelBuilder, velta.kernel,
    velta.verify_zero_bank_conflicts,
]


@pytest.mark.parametrize("entry", CFG_ENTRY_POINTS, ids=lambda f: f.__name__)
def test_entry_point_defaults_to_rtl_exact_cfg(entry) -> None:
    assert signature(entry).parameters["cfg"].default is velta.RTL_EXACT_CFG


WEIGHT_FMT_DEFAULTS = [
    (velta.IRGraph.weight, "fmt"), (velta.IRGraph.conv2d, "fmt"),
    (velta.KernelBuilder.gemm, "fmt"), (velta.isa.gemm, "fmt"), (velta.load_model, "fmt"),
]


def _qualname(v: object) -> str:
    return getattr(v, "__qualname__", str(v))


@pytest.mark.parametrize("entry, param", WEIGHT_FMT_DEFAULTS, ids=_qualname)
def test_weight_format_defaults_to_mx8(entry, param: str) -> None:
    assert signature(entry).parameters[param].default in ("mx8", velta.GemmFmt.MX8)


@pytest.mark.torch
@pytest.mark.parametrize("name", ["compile", "torch_backend"])
def test_torch_entry_point_defaults_to_rtl_exact_cfg(name: str) -> None:
    from velta import torch_frontend

    entry = getattr(torch_frontend, name)
    assert signature(entry).parameters["cfg"].default is velta.RTL_EXACT_CFG
