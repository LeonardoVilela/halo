"""Generate, independently verify, and budget the Inkling FREIRE pilot data."""

from collections import Counter, defaultdict, deque
import gc
import json
from pathlib import Path
import re

from hard6 import label, signature, verified


MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
ROOT = Path("/mnt/halo/phase3/inkling-20261213")


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def balanced(tasks):
    buckets = defaultdict(deque)
    for task in tasks:
        buckets[task["family"]].append(task)
    while any(buckets.values()):
        for group in buckets.values():
            if group:
                yield group.popleft()


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="eager",
        trust_remote_code=False,
    ).eval()
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
    return tokenizer, model


def chat_final(tokenizer, output_ids):
    marker = tokenizer.convert_tokens_to_ids("<|content_text|>")
    end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    if marker not in output_ids:
        return ""
    tokens = output_ids[output_ids.index(marker) + 1:]
    if end in tokens:
        tokens = tokens[:tokens.index(end)]
    return tokenizer.decode(tokens, skip_special_tokens=True)


def repair_prompt(task, prior):
    text = re.sub(r"<\|[^>]{1,80}\|>", "", prior["output"][:1000])
    return (
        f'{task["prompt"]}\n\nRevise a sua tentativa anterior.\n{text}\n'
        f'O verificador encontrou {prior["verdict"]}. '
        f'A testemunha correta calculada de forma independente é {task["witness"]}. '
        f'Use este procedimento para derivar o resultado final: {task["method"]}\n'
        'Devolva as duas linhas solicitadas, sem citações da tentativa anterior.'
    )


def generate(model, tokenizer, tasks, log, seed, repairs=None, direct=False, cap=256):
    import torch
    from transformers import GenerationConfig

    config = GenerationConfig(max_new_tokens=cap, do_sample=True, temperature=0.55, top_p=0.9, top_k=0,
                              use_cache=True, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    attempts = {}
    for offset in range(0, len(tasks), 8):
        batch = tasks[offset:offset + 8]
        texts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": t["prompt"] if repairs is None else repair_prompt(t, repairs[t["id"]])}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="none" if direct else "minimal",
        ) for t in batch]
        if direct:
            texts = [text + "<|message_model|><|content_text|>" for text in texts]
        encoded = tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda:0")
        torch.manual_seed(seed + offset)
        with torch.inference_mode():
            tokens = model.generate(**encoded, generation_config=config)[:, encoded.input_ids.shape[1]:].tolist()
        for task, output in zip(batch, tokens, strict=True):
            if direct:
                boundary = tokenizer.convert_tokens_to_ids("<|end_message|>")
                visible = output[:output.index(boundary)] if boundary in output else output
                final = tokenizer.decode(visible, skip_special_tokens=True)
            else:
                final = chat_final(tokenizer, output)
            passed, verdict = verified(task, final)
            item = {
                "id": task["id"], "family": task["family"], "output": final, "passed": passed,
                "verdict": verdict, "seed": seed + offset, "repair": repairs is not None, "direct_final": direct,
                "hit_token_limit": len(output) == cap and tokenizer.eos_token_id not in output, "generation_cap": cap,
            }
            log.write(json.dumps(item, ensure_ascii=False) + "\n")
            attempts[task["id"]] = item
        print(f"{'repair' if repairs is not None else 'initial'} {min(offset + len(batch), len(tasks))}/{len(tasks)}", flush=True)
    return attempts


def row(task):
    return {"messages": [{"role": "user", "content": task["prompt"]}, {"role": "assistant", "content": label(task)}]}


def make_counter(tokenizer):
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM

    collator = DataCollatorForCompletionOnlyLM("<|message_model|>", tokenizer=tokenizer)

    def count(task):
        rendered = tokenizer.apply_chat_template(row(task)["messages"], tokenize=False)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        labels = collator([{"input_ids": ids}])["labels"]
        return {"supervised": int(labels.ne(-100).sum().item()), "attended": len(ids)}

    return count


def token_totals(tasks, count):
    totals = Counter()
    for task in tasks:
        totals.update(count(task))
    return dict(totals)


def distance(anchor, candidate, count):
    a, b = count(anchor), count(candidate)
    return (candidate["family"] != anchor["family"], 3*abs(a["supervised"] - b["supervised"]) + abs(a["attended"] - b["attended"]), candidate["id"])


def match_control(base, pool, count):
    remaining = list(pool)
    out = []
    for anchor in base:
        selected = min(remaining, key=lambda candidate: distance(anchor, candidate, count))
        remaining.remove(selected)
        out.append(selected)
    return out


def build_initial_arms(pool, tasks, attempts, repaired, count, allow_repeat=False):
    positives = [task for task in tasks if attempts[task["id"]]["passed"]]
    repairs = [task for task in tasks if repaired.get(task["id"],{}).get("passed") and not attempts[task["id"]]["passed"]]
    n = min(24, len(positives)) // 4 * 4
    repetitions = 2 if allow_repeat and n == 4 else 1
    if n * repetitions < 8:
        raise ValueError(f"Only {len(positives)} initially verified trajectories")
    if len(repairs) < 2:
        raise ValueError(f"Only {len(repairs)} repairs verified. Insufficient to form a separate arm C.")
    base = list(balanced(positives))[:n]
    a_pool = pool["control"] + [t for t in tasks if t not in base]
    conventional = match_control(base, a_pool, count)
    base = base * repetitions
    conventional = conventional * repetitions
    n = len(base)
    selected = list(base)
    remaining = set(range(n))
    for repair in list(balanced(repairs))[:max(2, n//3)]:
        position = min(remaining,key=lambda idx: distance(base[idx], repair,count))
        remaining.remove(position)
        selected[position] = repair
    arms = {"A": conventional, "B": base, "C": sorted(selected,key=lambda t:t["id"])}
    totals = {arm: token_totals(arm_tasks,count) for arm, arm_tasks in arms.items()}
    differences = {arm: {metric: abs(value - totals["B"][metric]) / totals["B"][metric] for metric,value in cost.items()} for arm,cost in totals.items()}
    return arms, totals, differences, len(repairs)


def save_arms(volume, pool, seen, attempts, repaired, tokenizer, allow_repeat=False):
    count = make_counter(tokenizer)
    arms, totals, differences, repairs_count = build_initial_arms(pool,seen,attempts,repaired,count,allow_repeat)
    plan = {
        "steps": len(arms["B"]) // 2, "train_examples": len(arms["B"]), "totals": totals, "relative_delta_from_B": differences,
        "positives": sum(x["passed"] for x in attempts.values()), "initial_count": len(seen),
        "repairs_verified": repairs_count, "repair_attempts": len(repaired),
        "ids": {mode: [t["id"] for t in data] for mode,data in arms.items()},
        "unique_examples": {mode: len({t["id"] for t in data}) for mode,data in arms.items()},
        "dataset_format": "Witness and boxed value verified independently. The supervised target retains those checked fields in a canonical two-line serialization.",
    }
    write(ROOT / "arms.json",arms)
    write(ROOT / "training-budget.json",plan)
    for mode, tasks in arms.items():
        write_rows(ROOT / f"arm-{mode}.jsonl", [row(task) for task in tasks])
    volume.commit()
    return plan


def prior_attempts(paths):
    attempts, repaired = {}, {}
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            attempt = json.loads(line)
            target = repaired if attempt["repair"] else attempts
            previous = target.get(attempt["id"], {})
            if attempt["passed"] or not previous.get("output"):
                target[attempt["id"]] = attempt
    return attempts,repaired


def prepare(volume, recover=False, extended=False):
    pool = json.loads((ROOT / "frozen-pool.json").read_text())
    tokenizer, model = load_model()
    seen = list(balanced(pool["initial"]))
    path = ROOT / "trajectory-ledger.jsonl"
    if not recover:
        with path.open("x", encoding="utf-8",buffering=1) as log:
            attempts = generate(model,tokenizer,seen,log,37)
            wrong = [t for t in seen if not attempts[t["id"]]["passed"]][:24]
            repaired = generate(model,tokenizer,wrong,log,137,repairs=attempts)
    else:
        retry_path = ROOT / "trajectory-recovery.jsonl"
        attempts,repaired = prior_attempts([path, retry_path])
        dest = ROOT / "trajectory-extended.jsonl" if extended else retry_path
        with dest.open("x",encoding="utf-8",buffering=1) as log:
            wrong = [t for t in seen if not attempts[t["id"]]["passed"]]
            if extended:
                wrong = wrong[:32]
            retried = generate(model,tokenizer,wrong,log,637 if extended else 437,direct=not extended,cap=896 if extended else 256)
            for key,attempt in retried.items():
                if attempt["passed"] or not attempts[key]["output"]:
                    attempts[key] = attempt
            wrong = [t for t in seen if not attempts[t["id"]]["passed"] and not repaired.get(t["id"],{}).get("passed")]
            should_repair = sum(r["passed"] and not attempts[key]["passed"] for key,r in repaired.items()) < 4
            if not extended or should_repair:
                repaired.update(generate(model,tokenizer,wrong[:12 if extended else 24],log,737 if extended else 537,
                                         repairs=attempts,direct=not extended,cap=576 if extended else 256))
    volume.commit()
    return save_arms(volume,pool,seen,attempts,repaired,tokenizer)


def assemble_logged(volume):
    from transformers import AutoTokenizer

    pool = json.loads((ROOT / "frozen-pool.json").read_text())
    logs = [ROOT / name for name in ("trajectory-ledger.jsonl", "trajectory-recovery.jsonl", "trajectory-extended.jsonl")]
    attempts,repaired = prior_attempts(logs)
    tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    return save_arms(volume,pool,list(balanced(pool["initial"])),attempts,repaired,tokenizer,allow_repeat=True)
