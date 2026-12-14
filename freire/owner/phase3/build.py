"""Place in freire/owner/phase3/ with selected.json. Send stdout to train.jsonl."""

import hashlib
import json
import sys
from pathlib import Path

from hard6 import FAMILIES, label, solve

rows = []
for x in json.loads(Path(__file__).with_name("selected.json").read_text()):
    q = x["question"]
    a = solve(x["family"], q)
    stem = q.rsplit("\n", 1)[0] if x["family"] == FAMILIES[2] else q.split("\n")[0]
    prompt = (
        f"{stem}\nResolva e entregue exatamente duas linhas. "
        f"Na primeira escreva TESTEMUNHA: [{a.labels}]. "
        "Na segunda escreva a resposta numérica em \\boxed{...}."
    )
    rows.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": label(vars(a))}]})
raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
if hashlib.sha256(raw).hexdigest() != "3e7f9244ca27cf4fdd28ead141ad940a234ced1f326033687f50482a5bb16305":
    raise ValueError("B file digest mismatch")
sys.stdout.buffer.write(raw)
