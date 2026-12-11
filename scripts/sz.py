"""Print the line count of each module in velta/, largest first, then the total.

With MAX_LINE_COUNT set, as CI does, exit with an error if the total is over it.
"""

import os
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "velta"

counts = {f"velta/{p.name}": len(p.read_text(encoding="utf-8").splitlines()) for p in PKG.glob("*.py")}
for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
    print(f"{n:6d}  {name}")
total = sum(counts.values())
print(f"{total:6d}  total")
limit = int(os.environ.get("MAX_LINE_COUNT", "0"))
if limit and total > limit:
    sys.exit(f"velta/ has {total} lines, over the ceiling of {limit}. Cut lines, or raise the ceiling on purpose.")
