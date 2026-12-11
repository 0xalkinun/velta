"""Print the line count of each module in velta/, largest first, then the total."""

from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "velta"

counts = {}
for path in PKG.glob("*.py"):
    counts[f"velta/{path.name}"] = len(path.read_text(encoding="utf-8").splitlines())

for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
    print(f"{n:6d}  {name}")
print(f"{sum(counts.values()):6d}  total")
