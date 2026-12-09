"""Fast end-to-end regression suite runner for Velta v0.2 (pure-NumPy + optional PyTorch)."""

from __future__ import annotations

import sys

from tests import test_v02_compiler, test_v02_core, test_v02_mesh, test_v02_runner, test_v02_torch


def main() -> None:
    selected = set(sys.argv[1:])
    all_tests = test_v02_core.TESTS + test_v02_compiler.TESTS + test_v02_torch.TESTS + test_v02_runner.TESTS + test_v02_mesh.TESTS
    tests = [fn for fn in all_tests if not selected or fn.__name__ in selected]
    if not tests:
        raise SystemExit(f"No matching tests for {sorted(selected)}")
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} VELTA v0.2 TESTS PASSED")


if __name__ == "__main__":
    main()
