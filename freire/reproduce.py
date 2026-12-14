"""Audit recorded data, train the three-stage chain or evaluate one frozen model."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from ledger import accuracy_reward, offline_rows
from public_assets import inputs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = json.loads((HERE / "receipt.json").read_text())
PAIRS = (("rollouts_1024x8.jsonl", "arm_correct.jsonl"), ("rollouts_rl2.jsonl", "arm_rl2.jsonl"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def replay(source):
    groups, stats = offline_rows(rows(source), "correct", accuracy_reward, 1024, 0.0, drop_truncated=True)
    return b"".join((json.dumps(g, ensure_ascii=False) + "\n").encode() for g in groups), stats


def grade(items, answers):
    n = 0
    for item, s in zip(items, answers, strict=True):
        require(item["task_id"] == s["task_id"], "evaluation order mismatch")
        text = s["text"]
        ok = bool(
            s["finish_reason"] == "stop"
            and s["tokens"] <= 2048
            and "<think>" not in text
            and "</think>" not in text
            and accuracy_reward([text], [item["answer"]])[0]
        )
        require(s.get("ok", ok) == ok, "archived verdict mismatch")
        n += int(ok)
    return n


def audit(a):
    for name, h in SPEC["files"].items():
        require(digest(a / name) == h, f"changed input {name}")
    seen = set()
    for raw, arm in PAIRS:
        data, stats = replay(a / raw)
        require(data == (a / arm).read_bytes(), f"reward replay mismatch {arm}")
        prompts = {x["prompt"][-1]["content"].strip() for x in rows(a / arm)}
        require(not seen.intersection(prompts), "unreported overlap between ledger sources")
        seen.update(prompts)
        sys.stdout.write(json.dumps({arm: stats}) + "\n")
    items = list(rows(a / "gsm8k_test.jsonl"))
    require(len({x["task_id"] for x in items}) == len(items) == SPEC["total"], "invalid test split")
    require(not seen.intersection(x["prompt"][-1]["content"].strip() for x in items), "training overlap")
    for side, expected in SPEC["counts"].items():
        require(grade(items, rows(a / (side + "-test.jsonl"))) == expected, "evaluation drift")
    validate_training(a)
    sys.stdout.write(json.dumps(SPEC["counts"]) + "\n")


def validate_training(a):
    prev = None
    for s in SPEC["stages"]:
        require(digest(HERE / s["recipe"]) == s["recipe_sha256"] and s["parent_sha256"] == prev, "broken lineage")
        cfg = yaml.safe_load((HERE / s["recipe"]).read_text())
        require(digest(a / cfg["dataset"][0]) == s["dataset_sha256"], "wrong stage data")
        prev = s["weight_sha256"]


def train(a, out, preview):
    validate_training(a)
    prev = None
    for s in SPEC["stages"]:
        cfg = yaml.safe_load((HERE / s["recipe"]).read_text())
        data = a / cfg["dataset"][0]
        require(digest(data) == s["dataset_sha256"], "wrong stage data")
        if prev:
            require(out / cfg["model_name_or_path"] == prev, "wrong stage parent")
            cfg["model_name_or_path"] = str(prev)
        cfg.update(dataset=[str(data)], output_dir=str(out / s["run_id"]))
        recipe = out / s["recipe"]
        cmd = [
            sys.executable,
            "-u",
            "scripts/training/grpo/offline.py",
            str(recipe),
            f"--max_steps={s['max_steps']}",
            "--save_strategy=steps",
            f"--save_steps={s['save_steps']}",
        ]
        sys.stdout.write(json.dumps(cmd) + "\n")
        prev = out / s["export"]
        if preview:
            continue
        recipe.write_text(yaml.safe_dump(cfg, sort_keys=False))
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)
        require(
            json.loads((prev / "trainer_state.json").read_text())["global_step"] == s["max_steps"], "step mismatch"
        )
        h = digest(prev / "model.safetensors")
        (out / (s["run_id"] + ".result.json")).write_text(
            json.dumps({"actual": h, "historical": s["weight_sha256"], "bitwise_equal": h == s["weight_sha256"]})
        )


def evaluate(a, out, model, seed):
    tasks = a / "gsm8k_test.jsonl"
    require(digest(tasks) == SPEC["files"][tasks.name], "changed evaluation")
    answers = out / "answers.jsonl"
    job = {
        "base": SPEC["model"],
        "revision": SPEC["revision"],
        "model": model,
        "seed": seed,
        "tasks": str(tasks),
        "out": str(answers),
        "max_tokens": 2048,
        "n": 1,
        "temperature": 0.0,
        "limit": 0,
    }
    (out / "job.json").write_text(json.dumps(job))
    subprocess.run([sys.executable, str(HERE / "generate.py"), str(out / "job.json")], check=True)
    n = grade(rows(tasks), ({"task_id": x["task_id"], **x["samples"][0]} for x in rows(answers)))
    sys.stdout.write(json.dumps({"correct": n, "total": SPEC["total"], "seed": seed}) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "preview", "train", "eval", "rebuild"])
    p.add_argument("assets", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--model", default=SPEC["model"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    required = {
        "eval": ["gsm8k_test.jsonl"],
        "audit": list(SPEC["files"]),
        "rebuild": [raw for raw, _ in PAIRS],
    }
    assets = inputs(args.assets, required.get(args.action, [arm for _, arm in PAIRS]))
    if args.action == "audit":
        audit(assets)
    else:
        require(args.output is not None, "provide --output")
        output = args.output.resolve()
        require(not output.is_relative_to(ROOT) and not output.exists(), "fresh external output required")
        if args.action != "preview":
            output.mkdir(parents=True)
        if args.action == "rebuild":
            for raw, arm in PAIRS:
                require(digest(assets / raw) == SPEC["files"][raw], "rollout mismatch")
                (output / arm).write_bytes(replay(assets / raw)[0])
                require(digest(output / arm) == SPEC["files"][arm], "rebuild differs")
        elif args.action == "eval":
            evaluate(assets, output, args.model, args.seed)
        else:
            train(assets, output, args.action == "preview")
