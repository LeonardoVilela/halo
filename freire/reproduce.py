"""Run from the repository root. Keep private inputs and generated checkpoints outside Git."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml
from public_assets import adapter_path, inputs

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "receipt.json").read_text())
CONFIG = ROOT / "recipe.yaml"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, digest):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"digest mismatch {path.name}")


def check_checkpoint(directory):
    from safetensors import safe_open  # noqa: PLC0415

    state = json.loads((directory / "trainer_state.json").read_text())
    require(state["global_step"] == SPEC["steps"], "wrong step")
    with safe_open(directory / "adapter_model.safetensors", framework="numpy") as adapter:
        keys = adapter.keys()
        require(any("lora_B" in key for key in keys), "missing LoRA weights")


def evaluate(assets, model, output):
    require(not output.exists(), "supply a fresh answers file")
    files = ("adapter_config.json", "adapter_model.safetensors")
    adapter = adapter_path(model, files)
    if adapter != "original":
        for name in files:
            verify(adapter / name, SPEC["files"][name])
    scoring = subprocess.run(
        [sys.executable, str(ROOT / "owner/phase3/portable_eval.py"), "--suite", "dev", "--adapter", str(adapter),
         "--prompts", str(assets / "phase2/dev-prompts.jsonl"), "--gold", str(assets / "phase2/dev-gold.jsonl"),
         "--requests", str(assets / "phase2/dev-chat-requests.jsonl"), "--registration",
         str(assets / "phase2/registration.json"), "--answers", str(output)],
        capture_output=True, text=True,
    )
    if scoring.returncode:
        sys.stderr.write(scoring.stderr)
        scoring.check_returncode()
    result = json.loads(scoring.stdout)
    require(result["seeds"] == SPEC["seeds"], "unexpected evaluation repetitions")
    result["model"] = "original" if model == "original" else "frozen-b"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "train", "preview", "eval", "eval-pair"])
    p.add_argument("assets", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--adapter", help="original, release, or a local frozen adapter directory")
    a = p.parse_args()
    frozen = {name: digest for name, digest in SPEC["files"].items() if name.startswith("phase2/")}
    names = SPEC["files"] if a.action == "audit" else frozen if a.action in {"eval", "eval-pair"} else ["train.jsonl"]
    assets = inputs(a.assets, names)
    verify(CONFIG, SPEC["recipe_sha256"])
    cfg = yaml.safe_load(CONFIG.read_text())
    if a.action in {"eval", "eval-pair"}:
        require(a.output is not None and not a.output.exists(), "supply a fresh output path")
        require(a.adapter is not None, "select original, release, or a local frozen adapter")
        for name, digest in frozen.items():
            verify(assets / name, digest)
        if a.action == "eval":
            print(json.dumps(evaluate(assets, a.adapter, a.output), indent=2))
        else:
            require(a.adapter != "original", "paired evaluation needs the frozen candidate")
            a.output.mkdir()
            for side, model in (("base", "original"), ("candidate", a.adapter)):
                result = evaluate(assets, model, a.output / f"{side}-answers.jsonl")
                (a.output / f"{side}.json").write_text(json.dumps(result, indent=2) + "\n")
                scores = result["summary"]
                print(json.dumps({"side": side, "seeds": result["seeds"], "all": scores["all"],
                                  "primary": scores["primary"]}), flush=True)
        return
    if a.action == "audit":
        for name, digest in SPEC["files"].items():
            verify(assets / name, digest)
        check_checkpoint(assets)
        with (assets / "train.jsonl").open() as rows:
            require(sum(1 for _ in rows) == SPEC["train_rows"], "unexpected training row count")
        state = json.loads((assets / "trainer_state.json").read_text())
        require(state["epoch"] == SPEC["epoch"], "training epoch mismatch")
        prompts = [json.loads(line) for line in (assets / "phase2/dev-prompts.jsonl").read_text().splitlines()]
        grid = {(row["id"], seed) for row in prompts for seed in SPEC["seeds"]}
        requests = [json.loads(line) for line in (assets / "phase2/dev-chat-requests.jsonl").read_text().splitlines()]
        require(
            len(grid) == len(requests) == 120 and {(r["item_id"], r["seed"]) for r in requests} == grid, "request grid"
        )
        domains = {row["id"]: row["domain"] for row in prompts}
        for side in ("base", "candidate"):
            scored = json.loads((assets / f"{side}.json").read_text())
            items = scored["items"]
            for field, filename in (("prompts", "dev-prompts.jsonl"), ("gold", "dev-gold.jsonl")):
                require(scored[field + "_sha256"] == frozen["phase2/" + filename], "score source mismatch")
            require(len(items) == 120 and {(r["item_id"], r["seed"]) for r in items} == grid, "unpaired records")
            primary = [r for r in items if domains[r["item_id"]] in ("math", "composition")]
            require(
                len(primary) == 48 and sum(r["correct"] for r in primary) == SPEC["primary"][side], "primary mismatch"
            )
            require(all(r["parseable"] == r["correct"] for r in primary), "unexpected semantic error")
            require(sum(r["correct"] for r in items) == SPEC[side], "score drift")
        sys.stdout.write(json.dumps(SPEC, sort_keys=True) + "\n")
        return
    verify(assets / "train.jsonl", SPEC["files"]["train.jsonl"])
    require(a.output is not None, "supply --output outside the repository")
    out = a.output.resolve()
    require(not out.is_relative_to(ROOT.parent) and not out.exists(), "fresh external output required")
    cfg.update(dataset=[str(assets / "train.jsonl")], output_dir=str(out / "checkpoints"))
    cmd = ["halo", "launch", "sft", str(out / "effective.yaml"), "-n", "1"]
    sys.stdout.write(json.dumps(cmd) + "\n")
    if a.action == "preview":
        return
    out.mkdir(parents=True)
    (out / "effective.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ)
    env["CPATH"] = os.pathsep.join(filter(None, ["/usr/local/cuda/include", env.get("CPATH")]))
    subprocess.run(cmd, check=True, cwd=str(ROOT.parent), env=env)
    check_checkpoint(out / "checkpoints" / f"checkpoint-{SPEC['steps']}")


if __name__ == "__main__":
    main()
