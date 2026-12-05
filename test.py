"""Fast end-to-end regression suite for Velta."""

from pathlib import Path
import velta


ROOT = Path(__file__).resolve().parent


def test_package_metadata() -> None:
    assert velta.__version__ == "0.1.0"


def test_isa_spec_present() -> None:
    isa = (ROOT / "docs" / "isa.md").read_text(encoding="utf-8")
    required_ops = [
        "DMA_LOAD",
        "DMA_LOAD_2D",
        "DMA_GATHER",
        "DMA_STORE",
        "MATMUL_MX4",
        "MATMUL_MX8",
        "MATMUL_BF16",
        "VEC_ELEMWISE",
        "VEC_REDUCE",
        "ROPE",
        "CONV_STEP",
        "SSM_STEP",
        "RESIZE_POOL",
        "WAIT_DMA",
        "WAIT_COMP",
        "LOOP",
        "HALT",
    ]
    for op in required_ops:
        assert f"`{op}`" in isa, f"Missing {op} in docs/isa.md"


def main() -> None:
    tests = [test_package_metadata, test_isa_spec_present]
    for fn in tests:
        fn()
    print(f"OK ({len(tests)} tests passed)")


if __name__ == "__main__":
    main()
