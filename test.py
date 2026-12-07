"""Fast end-to-end pure-NumPy regression suite runner for Velta v0.2."""

from __future__ import annotations

import sys

from tests import test_v02_core


def main() -> None:
    selected = set(sys.argv[1:])
    tests = [fn for fn in test_v02_core.TESTS if not selected or fn.__name__ in selected]
    if not tests:
        raise SystemExit(f"No matching tests for {sorted(selected)}")
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} VELTA v0.2 TESTS PASSED")


if __name__ == "__main__":
    main()
