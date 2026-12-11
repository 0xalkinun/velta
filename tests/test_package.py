"""Package metadata, public exports, and docs that must match the code."""

from __future__ import annotations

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


def test_pyproject_matches_package() -> None:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{velta.__version__}"' in pyproject
    assert "[project.scripts]" in pyproject
    assert 'velta = "velta.__main__:main"' in pyproject


def test_isa_doc_names_current_version() -> None:
    isa_doc = (REPO_ROOT / "docs" / "isa.md").read_text(encoding="utf-8")
    assert f'ISA_VERSION = "{velta.ISA_VERSION}"' in isa_doc
