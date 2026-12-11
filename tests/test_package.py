"""Package metadata, public exports, and docs that must match the code."""

from __future__ import annotations

from inspect import Parameter, signature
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


def _qualname(v: object) -> str:
    return getattr(v, "__qualname__", str(v))


@pytest.mark.parametrize("entry", [velta.IRGraph.weight, velta.load_model], ids=_qualname)
def test_weight_format_defaults_to_mx8(entry) -> None:
    assert signature(entry).parameters["fmt"].default == "mx8"


# These describe bytes that are already packed, so a default could only be wrong.
@pytest.mark.parametrize("entry", [velta.KernelBuilder.gemm, velta.isa.gemm], ids=_qualname)
def test_gemm_needs_the_packed_format(entry) -> None:
    assert signature(entry).parameters["fmt"].default is Parameter.empty


@pytest.mark.torch
@pytest.mark.parametrize("name", ["compile", "torch_backend"])
def test_torch_entry_point_defaults_to_rtl_exact_cfg(name: str) -> None:
    from velta import torch_frontend

    entry = getattr(torch_frontend, name)
    assert signature(entry).parameters["cfg"].default is velta.RTL_EXACT_CFG
