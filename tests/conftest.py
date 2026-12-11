"""Shared pytest setup.

Tests that need an optional piece carry a marker. When the piece is missing, the
test is skipped with a reason, and `pytest -ra` lists it in the summary:

- `torch`: needs PyTorch.
- `hf(repo_id, ...)`: needs those models in the Hugging Face cache.
- `native`: needs a C++17 compiler to build libvelta.
- `slow`: takes more than about 5 seconds. Never skipped; deselect with -m "not slow".
"""

from __future__ import annotations

import functools
import importlib.util
import os
import shutil

# Never touch the network, and keep Hugging Face progress bars and advisories out of
# test output. This must run before anything imports huggingface_hub or transformers.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import pytest

from helpers import TORCH_HINT
from velta.weights import resolve_model_path

NATIVE_HINT = "no C++17 compiler found; install g++ or clang++, or set CXX"


@functools.cache
def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


@functools.cache
def _is_cached(repo_id: str) -> bool:
    return resolve_model_path(repo_id, missing_ok=True) is not None


@functools.cache
def _has_cxx() -> bool:
    # Same lookup order as velta.native when it builds libvelta.
    if os.environ.get("CXX"):
        return True
    return shutil.which("g++") is not None or shutil.which("clang++") is not None


def _download_hint(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    download = f'hf download {repo_id} --include "*.json" --include "*.safetensors"'
    return f"{name} not in the Hugging Face cache; run: {download}"


def _missing_requirement(item: pytest.Item) -> str | None:
    if item.get_closest_marker("torch") and not _has_torch():
        return TORCH_HINT
    for marker in item.iter_markers("hf"):
        if not marker.args:
            raise pytest.UsageError(f"{item.nodeid}: @pytest.mark.hf needs repo ids")
        for repo_id in marker.args:
            if not _is_cached(repo_id):
                return _download_hint(repo_id)
    if item.get_closest_marker("native") and not _has_cxx():
        return NATIVE_HINT
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        reason = _missing_requirement(item)
        if reason is None:
            continue
        # All doc snippets share one test function, so name the snippet in the reason.
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "snippet" in callspec.params:
            reason = f"{callspec.params['snippet'].id}: {reason}"
        item.add_marker(pytest.mark.skip(reason=reason))
