"""Fast end-to-end regression suite runner for Velta (pure-NumPy + optional PyTorch)."""

from __future__ import annotations

import sys

from tests import test_compiler, test_core, test_mesh, test_runner, test_torch


def main() -> None:
    selected = set(sys.argv[1:])
    all_tests = test_core.TESTS + test_compiler.TESTS + test_torch.TESTS + test_runner.TESTS + test_mesh.TESTS
    tests = [fn for fn in all_tests if not selected or fn.__name__ in selected]
    if not tests:
        raise SystemExit(f"No matching tests for {sorted(selected)}")
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} VELTA TESTS PASSED")


if __name__ == "__main__":
    main()
