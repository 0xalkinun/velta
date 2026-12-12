"""Tokenize an accuracy text with a model's tokenizer, and print the token id file for `velta accuracy`.

python scripts/accuracy_ids.py tests/accuracy_text.txt Qwen/Qwen3.5-0.8B > tests/accuracy_text_qwen.json

The model's tokenizer.json must be in the Hugging Face cache. Needs `tokenizers` and an installed velta.
"""

import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

from velta.weights import resolve_model_path

if len(sys.argv) != 3:
    sys.exit("usage: python scripts/accuracy_ids.py TEXT MODEL > OUT_JSON")
src, model = sys.argv[1:]
text = Path(src).read_text(encoding="utf-8")
tokenizer = Tokenizer.from_file(str(resolve_model_path(model) / "tokenizer.json"))
ids = tokenizer.encode(text, add_special_tokens=False).ids
about = f"{Path(src).name} as {model.split('/')[-1]} token ids, for velta accuracy"
sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
head = json.dumps({"about": about, "tokenizer": model, "text_sha256": sha256}, indent=2)
rows = [", ".join(str(i) for i in ids[start : start + 16]) for start in range(0, len(ids), 16)]
body = ",\n".join("    " + row for row in rows)
# head ends in "\n}"; drop it and append the ids, 16 per row.
print(head[:-2] + ',\n  "ids": [\n' + body + "\n  ]\n}")
