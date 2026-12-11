"""Run every ```python block in README.md and docs/guide.md.

What a snippet needs is read from its code: `import torch` adds the torch marker,
`import ... transformers` needs transformers, `load_model("<repo>")` adds
hf(<repo>), and `NativeBackend` adds the native marker. When a ```text block
follows a snippet, the snippet's stdout must match it exactly.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import runpy
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "docs/guide.md"]

# Snippets that take more than about 5 seconds, by id. Each id must still exist.
SLOW = {"guide.md#check-accuracy-against-transformers"}

FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.DOTALL | re.MULTILINE)
HEADING = re.compile(r"^#+ (.+)$", re.MULTILINE)


@dataclass
class Snippet:
    id: str
    code: str
    expected_output: str | None


def _anchor(heading: str) -> str:
    """GitHub's anchor for a heading."""
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


def _snippets(doc: str) -> list[Snippet]:
    text = (REPO_ROOT / doc).read_text(encoding="utf-8")
    fences = list(FENCE.finditer(text))

    def in_fence(pos: int) -> bool:
        return any(f.start() <= pos < f.end() for f in fences)

    headings = [
        (m.start(), _anchor(m.group(1)))
        for m in HEADING.finditer(text)
        if not in_fence(m.start())
    ]
    snippets: list[Snippet] = []
    seen: dict[str, int] = {}
    for i, fence in enumerate(fences):
        if fence.group(1) != "python":
            continue
        section = next((a for pos, a in reversed(headings) if pos < fence.start()), "top")
        base = f"{Path(doc).name}#{section}"
        seen[base] = seen.get(base, 0) + 1
        snippet_id = base if seen[base] == 1 else f"{base}-{seen[base]}"
        expected = None
        nxt = fences[i + 1] if i + 1 < len(fences) else None
        if nxt and nxt.group(1) == "text" and not text[fence.end() : nxt.start()].strip():
            expected = nxt.group(2)
        snippets.append(Snippet(snippet_id, fence.group(2), expected))
    return snippets


def _marks(code: str) -> list[pytest.MarkDecorator]:
    marks = []
    if re.search(r"^\s*(import|from) torch\b", code, re.MULTILINE):
        marks.append(pytest.mark.torch)
    repos = re.findall(r'load_model\(\s*"([^"]+)"', code)
    if repos:
        marks.append(pytest.mark.hf(*sorted(set(repos))))
    if "NativeBackend" in code:
        marks.append(pytest.mark.native)
    return marks


ALL_SNIPPETS = [s for doc in DOCS for s in _snippets(doc)]


def _params() -> list:
    params = []
    for snippet in ALL_SNIPPETS:
        marks = _marks(snippet.code)
        if snippet.id in SLOW:
            marks.append(pytest.mark.slow)
        params.append(pytest.param(snippet, id=snippet.id, marks=marks))
    return params


def test_slow_ids_exist() -> None:
    assert SLOW <= {s.id for s in ALL_SNIPPETS}


def test_every_fence_is_parsed() -> None:
    """No fenced block escapes FENCE, for example an indented fence or ```py."""
    for doc in DOCS:
        text = (REPO_ROOT / doc).read_text(encoding="utf-8")
        fences = FENCE.findall(text)
        assert len(re.findall(r"^\s*```", text, re.MULTILINE)) == 2 * len(fences), doc
        assert {lang for lang, _ in fences} <= {"python", "text", "bash"}, doc


@pytest.mark.parametrize("snippet", _params())
def test_doc_snippet_runs(snippet: Snippet, tmp_path: Path, monkeypatch) -> None:
    if re.search(r"^\s*(import|from) transformers\b", snippet.code, re.MULTILINE):
        if importlib.util.find_spec("transformers") is None:
            pytest.skip(f"{snippet.id}: transformers not installed; run: pip install -e '.[hf]'")
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "snippet.py"
    script.write_text(snippet.code, encoding="utf-8")
    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            runpy.run_path(str(script), run_name="__main__")
    finally:
        if "torch.compile(" in snippet.code:
            # Drop the snippet's compiled frames so later torch tests start clean.
            import torch

            torch._dynamo.reset()
    if snippet.expected_output is not None:
        assert stdout.getvalue() == snippet.expected_output
