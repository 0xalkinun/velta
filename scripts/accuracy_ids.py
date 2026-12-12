"""Tokenize the text of an accuracy file with another model's tokenizer, and print the new file.

python scripts/accuracy_ids.py tests/accuracy_text.json Qwen/Qwen3.5-0.8B > tests/accuracy_text_qwen.json

The model's tokenizer.json must be in the Hugging Face cache. Needs `tokenizers` and an installed velta.
"""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

from velta.weights import resolve_model_path

if len(sys.argv) != 3:
    sys.exit("usage: python scripts/accuracy_ids.py TEXT_JSON MODEL > OUT_JSON")
src, model = sys.argv[1:]
text = json.loads(Path(src).read_text(encoding="utf-8"))["text"]
tokenizer = Tokenizer.from_file(str(resolve_model_path(model) / "tokenizer.json"))
ids = tokenizer.encode(text, add_special_tokens=False).ids
about = f"English text written for Velta's accuracy check (velta accuracy), as {model.split('/')[-1]} token ids"
head = json.dumps({"about": about, "tokenizer": model, "text": text}, indent=2, ensure_ascii=False)
rows = [", ".join(str(i) for i in ids[start : start + 16]) for start in range(0, len(ids), 16)]
body = ",\n".join("    " + row for row in rows)
# head ends in "\n}"; drop it and append the ids, 16 per row.
print(head[:-2] + ',\n  "ids": [\n' + body + "\n  ]\n}")
