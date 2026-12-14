"""Recorded vLLM generation entrypoint for frozen task files."""

import hashlib
import json
import sys
import time
from pathlib import Path

import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

IM_END, END_OF_TEXT = 248046, 248044
NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    job = json.loads(Path(sys.argv[1]).read_text())
    out = Path(job["out"])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    with Path(job["tasks"]).open() as stream:
        rows = [json.loads(line) for line in stream]
    rows = rows[: job["limit"]] if job["limit"] else rows
    tok = AutoTokenizer.from_pretrained(job["base"], revision=job["revision"])
    if (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) != (IM_END, END_OF_TEXT):
        raise SystemExit("Qwen3.5 EOS ids differ from 248046/248044")
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    if not all(p.endswith(NON_THINKING_PREFIX) for p in prompts):
        raise SystemExit("generation prompt is not the non-thinking prefix")
    is_base = job["model"] == job["base"]
    llm = LLM(
        model=job["model"],
        revision=job["revision"] if is_base else None,
        tokenizer=job["base"],
        tokenizer_revision=job["revision"],
        dtype="bfloat16",
        seed=job["seed"],
        max_model_len=2048 + job["max_tokens"],
        gpu_memory_utilization=0.85,
        generation_config="vllm",
        # the Hub checkpoint is multimodal; a text_only_model export is not and takes no mm limit
        **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if is_base else {}),
    )
    params = SamplingParams(
        n=job["n"],
        temperature=job["temperature"],
        top_p=1.0,
        max_tokens=job["max_tokens"],
        seed=job["seed"],
        stop_token_ids=[IM_END, END_OF_TEXT],
        skip_special_tokens=True,
    )
    tick = time.monotonic()
    outputs = llm.generate(prompts, params)
    seconds = time.monotonic() - tick
    out.parent.mkdir(parents=True, exist_ok=True)
    tokens = 0
    with out.open("w") as f:
        for r, o in zip(rows, outputs, strict=True):
            samples = [
                {"text": c.text, "tokens": len(c.token_ids), "finish_reason": c.finish_reason} for c in o.outputs
            ]
            tokens += sum(s["tokens"] for s in samples)
            f.write(json.dumps({**r, "samples": samples}, ensure_ascii=False) + "\n")
    meta = {
        **job,
        "tasks_sha256": _sha(Path(job["tasks"])),
        "out_sha256": _sha(out),
        "rows": len(rows),
        "completion_tokens": tokens,
        "generate_seconds": round(seconds, 1),
        "vllm": vllm.__version__,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    sys.stdout.write(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
